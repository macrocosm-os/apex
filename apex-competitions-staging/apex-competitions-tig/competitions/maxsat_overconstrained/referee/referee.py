"""maxsat_overconstrained gym_v1 REFEREE (the scorer sandbox, run by convention at /app/referee.py).

Holds everything the submission must not see: formula generation, the reference solver and
the scoring rule. Drives the player over the per-job network and writes /data/result.json
plus one record per task.

The task: given a random 3-CNF formula well past the satisfiability threshold
(clause-to-variable ratio 5.20), assign every variable true or false so that as many
clauses as possible are satisfied. At this ratio no assignment satisfies every clause with
high probability, so this is Max-SAT proper: not a search for a solution that exists, but
an optimisation over the last few percent of clauses, where every improvement has to be
paid for by giving something else up.

Scores are reported above the random-assignment floor of 7m/8. A uniformly random
assignment satisfies 7/8 of a 3-CNF formula in expectation, so without the shift every
solver reports a number between 0.875m and m and the entire competitive range compresses
into about one percent. The shift is affine: it reorders nothing.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from gym_v1.client import PlayerClient, PlayerError
from gym_v1.referee import GameResult, Referee, RefereeContext

HISTORY_DIR = Path("/data/history")
RECORD_FORMAT = "maxsat_overconstrained/1"

#: Per-task wall clock the player gets to answer. A boundary, not a quantity: it decides
#: whether a response counted at all, never how much it was worth. Nothing in raw_score is
#: measured in wall-clock time, so a throttled host changes nothing about the result.
DEADLINE_MS = 2000

#: Ratio clamp on the per-task score, so no single task can carry the mean.
RATIO_CLAMP = 5.0


def _task_rng(seed: int, index: int, label: str) -> np.random.Generator:
    """Deterministic per-task, per-structure randomness.

    Everything derives from the platform's injected SEED and the task index, so the same
    round regenerates identically in the referee no matter where it runs. Separate labels
    keep the clause variables stable when the polarity sampling changes.
    """
    payload = f"apex-maxsat-overconstrained-v1|{seed}|{index}|{label}".encode()
    digest = hashlib.blake2b(payload, digest_size=32).digest()
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(int.from_bytes(digest, "little"))))


def build_instance(seed: int, index: int, conditions: dict[str, Any]) -> dict[str, Any]:
    """Build one uniform random 3-CNF formula from the round seed and the task conditions."""
    num_vars = int(conditions["num_vars"])
    ratio = float(conditions["clause_ratio"])
    num_clauses = int(round(ratio * num_vars))

    v_rng = _task_rng(seed, index, "clause_vars")
    s_rng = _task_rng(seed, index, "clause_signs")

    # Each clause draws three *distinct* variables, the standard uniform random 3-CNF
    # model. Rejection sampling rather than a per-row permutation: an argsort over every
    # variable for every clause costs orders of magnitude more and buys nothing, since
    # collisions are rare and redrawing a colliding row is still uniform over triples.
    clause_vars = v_rng.integers(0, num_vars, size=(num_clauses, 3), dtype=np.int64)
    for _ in range(64):
        bad = (
            (clause_vars[:, 0] == clause_vars[:, 1])
            | (clause_vars[:, 0] == clause_vars[:, 2])
            | (clause_vars[:, 1] == clause_vars[:, 2])
        )
        if not bad.any():
            break
        clause_vars[bad] = v_rng.integers(0, num_vars, size=(int(bad.sum()), 3), dtype=np.int64)
    clause_vars = np.sort(clause_vars, axis=1)
    clause_signs = s_rng.random((num_clauses, 3)) < 0.5

    return {
        "clause_vars": clause_vars,
        "clause_signs": clause_signs,
        "num_vars": num_vars,
        "num_clauses": num_clauses,
    }


def normalise_assignment(instance: dict[str, Any], action: Any) -> np.ndarray | str:
    """Turn a player response into a boolean assignment, or return a rejection reason.

    Every response is attacker-controlled input. Anything malformed resolves to a reason
    string the caller turns into a deliberate zero — never an exception, never a default
    that carries credit.
    """
    num_vars = instance["num_vars"]
    if action is None:
        return "no action returned"
    if isinstance(action, (str, bytes, bytearray, int, float, bool, complex)):
        return f"action must be a sequence of {num_vars} truth values, got {type(action).__name__}"
    if isinstance(action, dict):
        return "action must be a sequence of truth values, got dict"

    try:
        array = np.asarray(action)
    except Exception:  # noqa: BLE001 - ragged or exotic input raises from numpy itself
        return "action could not be read as an array"

    if array.dtype == object:
        return "action has object dtype; expected numeric or boolean truth values"
    # dtype.kind, not issubdtype(..., np.number): timedelta64 subclasses signedinteger,
    # passes that test, then raises on the integrality check below.
    if array.dtype.kind not in "biuf":
        return f"action must be numeric or boolean, got dtype {array.dtype}"
    if array.ndim != 1:
        return f"action must be 1-D, got shape {array.shape}"
    if array.size != num_vars:
        return f"action must cover all {num_vars} variables, got {array.size}"
    if array.dtype.kind == "f" and not np.all(np.isfinite(array)):
        return "action contains NaN or infinity"
    if array.dtype.kind != "b":
        # Range-check before any cast: a uint64 near its maximum wraps silently.
        if not np.all(np.isin(array, (0, 1))):
            return "action entries must be 0/1 or boolean"
    return array.astype(bool)


def satisfied_clauses(instance: dict[str, Any], assignment: np.ndarray) -> int:
    """Number of clauses the assignment satisfies."""
    hit = assignment[instance["clause_vars"]] == instance["clause_signs"]
    return int(hit.any(axis=1).sum())


def random_floor(instance: dict[str, Any]) -> float:
    """Expected satisfied clauses under a uniformly random assignment."""
    return 7.0 * instance["num_clauses"] / 8.0


def objective(instance: dict[str, Any], assignment: np.ndarray) -> float:
    """Satisfied clauses measured above the random floor. Higher is better."""
    return float(satisfied_clauses(instance, assignment)) - random_floor(instance)


def reference_assignment(instance: dict[str, Any]) -> np.ndarray:
    """Jeroslow-Wang greedy: the textbook approximation, not a straw man.

    Clauses are weighted 2^-len, the best-scoring literal over the *remaining* clauses is
    fixed true, satisfied clauses are dropped and the opposite literal is struck from the
    clauses that survive. That shrinking step is what separates this from counting literals
    once: short clauses become urgent as the assignment fills in, exactly as in a DPLL
    branching heuristic.

    This is the yardstick every task is scored against, not a bar to clear. It is a real
    algorithm: one that assigned variables by a single static literal count would be beaten
    by anyone who noticed the formula shrinks, and the leaderboard would top out in a day.
    What it cannot do is revisit a decision, which is where the headroom is.
    """
    num_vars = instance["num_vars"]
    clause_vars = instance["clause_vars"]
    clause_signs = instance["clause_signs"]
    num_clauses = instance["num_clauses"]

    active = np.ones(num_clauses, dtype=bool)
    live = np.ones(clause_vars.shape, dtype=bool)
    assignment = np.zeros(num_vars, dtype=bool)
    assigned = np.zeros(num_vars, dtype=bool)

    flat_vars = clause_vars.reshape(-1)
    flat_signs = clause_signs.reshape(-1)
    # Literal index: 2*var for a negative literal, 2*var + 1 for a positive one.
    flat_literals = flat_vars * 2 + flat_signs.astype(np.int64)

    for _ in range(num_vars):
        remaining = live.sum(axis=1)
        usable = active & (remaining > 0)
        if not usable.any():
            break
        weights = np.where(usable, np.exp2(-remaining.astype(np.float64)), 0.0)
        flat_weights = np.repeat(weights, 3) * live.reshape(-1)
        scores = np.bincount(flat_literals, weights=flat_weights, minlength=2 * num_vars)
        scores[np.repeat(assigned, 2)] = 0.0
        best = int(np.argmax(scores))
        if scores[best] <= 0.0:
            break

        var, value = best // 2, bool(best % 2)
        assignment[var] = value
        assigned[var] = True

        occurs = clause_vars == var
        satisfies = occurs & (clause_signs == value)
        active &= ~satisfies.any(axis=1)
        live &= ~(occurs & ~satisfies)

    return assignment


def observation_for(instance: dict[str, Any]) -> dict[str, Any]:
    """What the player is given. The formula, and nothing else about the round."""
    return {
        "num_vars": instance["num_vars"],
        "clause_vars": instance["clause_vars"].tolist(),
        "clause_signs": instance["clause_signs"].tolist(),
    }


def write_record(index: int, record: dict[str, Any]) -> None:
    """Persist one task's record. Best-effort: a failed write never changes a score."""
    try:
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        (HISTORY_DIR / f"task-{index:04d}.json").write_text(json.dumps(record, indent=2))
    except Exception as exc:  # noqa: BLE001
        print(f"record write failed for task {index}: {exc}", file=sys.stderr)


class MaxSatOverconstrainedReferee(Referee):
    def play_game(self, ctx: RefereeContext, players: list[PlayerClient]) -> GameResult:
        started = time.monotonic()
        config = ctx.config or {}
        tasks = config.get("tasks", [])
        player = players[0]

        ratios: list[float] = []
        summary: list[dict[str, Any]] = []
        solved = 0

        for index, task in enumerate(tasks):
            conditions = {k: task[k] for k in ("num_vars", "clause_ratio")}
            instance = build_instance(ctx.seed, index, conditions)
            reference = objective(instance, reference_assignment(instance))

            try:
                action = player.act(observation=observation_for(instance), deadline_ms=DEADLINE_MS)
                fault = ""
            except PlayerError as exc:
                action, fault = None, f"player fault: {exc}"
            except Exception as exc:  # noqa: BLE001
                # Anything the transport can raise — a malformed body, a reset connection,
                # a decode failure — resolves to a scored zero for this task. An exception
                # escaping here would be a referee failure charged to the competition
                # rather than to the submission, which would make crashing the scorer pay
                # better than answering badly.
                action, fault = None, f"player fault: {type(exc).__name__}"

            outcome = normalise_assignment(instance, action) if not fault else fault
            if isinstance(outcome, str):
                reason, value, ratio = (fault or outcome), 0.0, 0.0
            else:
                reason = "scored"
                value = objective(instance, outcome)
                # Ratio to the reference, clamped above so one task cannot carry the mean
                # and floored at zero so an assignment worse than random cannot go
                # negative and drag the mean below what a non-answer would score. Every
                # task is required: a rejected task contributes 0.0 rather than dropping
                # out of the denominator.
                ratio = max(0.0, min(RATIO_CLAMP, value / reference)) if reference > 0 else 0.0
                solved += 1

            ratios.append(ratio)
            row = {
                "format": RECORD_FORMAT,
                "task": task.get("task_name", f"task-{index}"),
                "conditions": conditions,
                "terminal_reason": reason,
                "num_clauses": instance["num_clauses"],
                "random_floor": random_floor(instance),
                "reference_value": reference,
                "submitted_value": value,
                "ratio": ratio,
            }
            summary.append(row)
            write_record(index, row)

        raw = sum(ratios) / len(ratios) if ratios else 0.0
        return GameResult(
            raw_scores=[raw],
            winner=0 if solved else -1,
            terminal_reason="scored",
            steps=len(tasks),
            metadata={
                "format": RECORD_FORMAT,
                "tasks": len(tasks),
                "scored": solved,
                "mean_ratio_to_reference": raw,
                "per_task": summary,
                "eval_time_in_seconds": time.monotonic() - started,
            },
        )


if __name__ == "__main__":
    MaxSatOverconstrainedReferee().run()
