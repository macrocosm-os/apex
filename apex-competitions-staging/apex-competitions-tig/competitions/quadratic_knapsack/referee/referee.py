"""quadratic_knapsack gym_v1 REFEREE (the scorer sandbox, run by convention at /app/referee.py).

Holds everything the submission must not see: instance generation, the interaction matrix,
feasibility checking and scoring. Drives the player over the per-job network and writes
/data/result.json plus one record per task.

The task: choose a subset of items maximising total value under a weight budget, where value
is not additive — selecting two items together pays an interaction bonus on top of their
individual values. That quadratic term is what makes it hard. Greedy value-density, which is
near-optimal on the linear knapsack, leaves a lot on the table because it cannot see the
bonuses it forgoes.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from gym_v1.client import PlayerClient, PlayerError
from gym_v1.referee import GameResult, Referee, RefereeContext

HISTORY_DIR = Path("/data/history")
RECORD_FORMAT = "quadratic_knapsack/1"

#: Per-task wall clock the player gets to answer. A boundary, not a quantity: it decides
#: whether a response counted at all, never how much it was worth. Nothing in raw_score is
#: measured in wall-clock time, so a throttled host changes nothing about the result.
DEADLINE_MS = 2000


def _task_rng(seed: int, index: int, label: str) -> np.random.Generator:
    """Deterministic per-task, per-structure randomness.

    Everything derives from the platform's injected SEED and the task index, so the same
    round regenerates identically in the referee no matter where it runs. Separate labels
    keep the weights stable when the interaction sampling changes.
    """
    payload = f"apex-qkp-v1|{seed}|{index}|{label}".encode()
    digest = hashlib.blake2b(payload, digest_size=32).digest()
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(int.from_bytes(digest, "little"))))


def build_instance(seed: int, index: int, conditions: dict[str, Any]) -> dict[str, Any]:
    """Build one instance from the round seed and the task's conditions."""
    n = int(conditions["n"])
    density = float(conditions["density"])
    capacity_ratio = float(conditions["capacity_ratio"])

    weights = _task_rng(seed, index, "weights").integers(1, 101, size=n, dtype=np.int64)
    values = _task_rng(seed, index, "values").integers(1, 101, size=n, dtype=np.int64)

    irng = _task_rng(seed, index, "interactions")
    upper = irng.integers(1, 101, size=(n, n), dtype=np.int64)
    mask = irng.random((n, n)) < density
    upper = np.triu(upper * mask, k=1)
    interactions = upper + upper.T

    return {
        "weights": weights,
        "values": values,
        "interactions": interactions,
        "capacity": int(capacity_ratio * weights.sum()),
        "n": n,
    }


def normalise_selection(instance: dict[str, Any], action: Any) -> np.ndarray | str:
    """Turn a player response into sorted unique indices, or return a rejection reason.

    Every response is attacker-controlled input. Anything malformed resolves to a reason
    string the caller turns into a deliberate zero — never an exception, never a default
    that carries credit.
    """
    n = instance["n"]
    if action is None:
        return "no action returned"
    if isinstance(action, (str, bytes, int, float, bool)):
        return f"action must be a sequence, got {type(action).__name__}"
    try:
        array = np.asarray(action)
    except Exception:
        return "action could not be read as an array"

    # dtype.kind, not issubdtype(..., np.number): timedelta64 subclasses signedinteger,
    # passes that test, then raises on np.floor below.
    if array.dtype.kind not in "biuf":
        return f"action must be numeric, got dtype {array.dtype}"
    if array.ndim != 1:
        return f"action must be 1-D, got shape {array.shape}"
    if array.size == 0:
        return np.array([], dtype=np.int64)
    if array.dtype.kind == "f" and not np.all(np.isfinite(array)):
        return "action contains NaN or infinity"

    unique = np.unique(array)
    if array.size == n and np.all(np.isin(unique, (0, 1))):
        return np.flatnonzero(array.astype(np.int64)).astype(np.int64)

    if not np.all(array == np.floor(array)):
        return "index list must contain whole numbers"
    # Range-check before astype: a uint64 near its maximum wraps silently into a valid index.
    if array.min() < 0 or array.max() >= n:
        return f"index outside [0, {n})"
    indices = array.astype(np.int64)
    if indices.size != np.unique(indices).size:
        return "index list contains duplicates"
    return np.sort(indices)


def objective(instance: dict[str, Any], selection: np.ndarray) -> int:
    """Total value of a selection: linear terms plus each selected pair's bonus."""
    if selection.size == 0:
        return 0
    linear = int(instance["values"][selection].sum())
    sub = instance["interactions"][np.ix_(selection, selection)]
    # Halved: the symmetric matrix counts each unordered pair twice.
    return linear + int(sub.sum()) // 2


def reference_selection(instance: dict[str, Any]) -> np.ndarray:
    """Greedy by value density, including a one-pass estimate of interaction value.

    This is the yardstick every task is scored against, not a bar to clear. It is a real
    algorithm rather than a straw man: one that ignored the quadratic term entirely would be
    beaten by anyone who noticed it existed, and the leaderboard would top out in a day.
    """
    n = instance["n"]
    potential = instance["values"].astype(np.float64) + instance["interactions"].sum(axis=1) / max(1, n - 1)
    order = np.argsort(-(potential / instance["weights"]))

    chosen: list[int] = []
    remaining = instance["capacity"]
    for idx in order:
        w = int(instance["weights"][idx])
        if w <= remaining:
            chosen.append(int(idx))
            remaining -= w
    return np.array(sorted(chosen), dtype=np.int64)


def observation_for(instance: dict[str, Any]) -> dict[str, Any]:
    """What the player is given. The instance, and nothing else about the round."""
    return {
        "weights": instance["weights"].tolist(),
        "values": instance["values"].tolist(),
        "interactions": instance["interactions"].tolist(),
        "capacity": instance["capacity"],
    }


def write_record(index: int, record: dict[str, Any]) -> None:
    """Persist one task's record. Best-effort: a failed write never changes a score."""
    try:
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        (HISTORY_DIR / f"task-{index:04d}.json").write_text(json.dumps(record, indent=2))
    except Exception as exc:  # noqa: BLE001
        print(f"record write failed for task {index}: {exc}", file=__import__("sys").stderr)


class QuadraticKnapsackReferee(Referee):
    def play_game(self, ctx: RefereeContext, players: list[PlayerClient]) -> GameResult:
        started = time.monotonic()
        config = ctx.config or {}
        tasks = config.get("tasks", [])
        player = players[0]

        ratios: list[float] = []
        summary: list[dict[str, Any]] = []
        solved = 0

        for index, task in enumerate(tasks):
            conditions = {k: task[k] for k in ("n", "density", "capacity_ratio")}
            instance = build_instance(ctx.seed, index, conditions)
            reference = objective(instance, reference_selection(instance))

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

            outcome = normalise_selection(instance, action) if not fault else fault
            if isinstance(outcome, str):
                reason, value, ratio = (fault or outcome), 0, 0.0
            else:
                weight = int(instance["weights"][outcome].sum()) if outcome.size else 0
                if weight > instance["capacity"]:
                    reason = f"over capacity: {weight} > {instance['capacity']}"
                    value, ratio = 0, 0.0
                else:
                    reason = "scored"
                    value = objective(instance, outcome)
                    # Ratio to the reference. Bounded above so one task cannot carry the
                    # mean, and every task is required: a rejected task contributes 0.0
                    # rather than dropping out of the denominator.
                    ratio = min(5.0, value / reference) if reference > 0 else 0.0
                    solved += 1

            ratios.append(ratio)
            row = {
                "format": RECORD_FORMAT,
                "task": task.get("task_name", f"task-{index}"),
                "conditions": conditions,
                "terminal_reason": reason,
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
    QuadraticKnapsackReferee().run()
