"""max_cut_random gym_v1 REFEREE (the scorer sandbox, run by convention at /app/referee.py).

Holds everything the submission must not see: instance generation, the reference solver and
the scoring rule. Drives the player over the per-job network and writes /data/result.json
plus one record per task.

The task: give every vertex of an undirected weighted graph one of two side labels. An edge
pays its weight if its endpoints end up on opposite sides; maximise that total. Max-Cut is
one of Karp's original 21 NP-complete problems and the canonical testbed for local search and
for the Goemans-Williamson relaxation.

This board runs the uniform random family, G(n, m) at a target average degree,
with integer weights. There is no good cut hiding in the instance - only a search
problem - and a uniformly random assignment already collects half the total
weight, so the whole contest lives in the margin above half. That margin is the
known weakness of this board and it is documented in HANDOFF.md.

Provenance: classic Max-Cut (Karp 1972); the standard formulation, scored as a ratio to this
competition's own reference solver rather than as a reproduction of any paper's benchmark
protocol.

Higher is better: the raw objective is cut weight, and a task scores the submission's cut
weight divided by the reference solver's.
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
RECORD_FORMAT = "max_cut_random/1"

#: Per-task wall clock the player gets to answer. A boundary, not a quantity: it decides
#: whether a response counted at all, never how much it was worth. Nothing in raw_score is
#: measured in wall-clock time, so a throttled host changes nothing about the result.
DEADLINE_MS = 3000

#: The conditions a task carries. These are problem conditions, never seeds: everything
#: random is derived from the platform-injected SEED inside this image.
CONDITION_KEYS = ("n", "avg_degree", "weight_max")

#: Clamp on a single task's ratio, so no one task can carry the mean.
RATIO_CAP = 5.0

#: Sweeps the reference solver is allowed before it is called converged. A cap, not a timer:
#: 1-opt descent on these sizes converges in well under ten sweeps, and the cap only exists
#: so a pathological instance cannot spin.
REFERENCE_MAX_SWEEPS = 200


def _task_rng(seed: int, index: int, label: str) -> np.random.Generator:
    """Deterministic per-task, per-structure randomness.

    Everything derives from the platform's injected SEED and the task index, so the same
    round regenerates identically in the referee no matter where it runs. Separate labels
    keep the topology stable when the weight sampling changes.
    """
    payload = f"apex-maxcut-random-v1|{seed}|{index}|{label}".encode()
    digest = hashlib.blake2b(payload, digest_size=32).digest()
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(int.from_bytes(digest, "little"))))


def _build_adjacency(n: int, edges: np.ndarray, weights: np.ndarray):
    """CSR adjacency over both directions of every edge."""
    sources = np.concatenate([edges[:, 0], edges[:, 1]])
    targets = np.concatenate([edges[:, 1], edges[:, 0]])
    doubled = np.concatenate([weights, weights])
    order = np.argsort(sources, kind="stable")
    adj_nodes = targets[order]
    adj_weights = doubled[order]
    counts = np.bincount(sources, minlength=n).astype(np.int64)
    adj_ptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(counts, out=adj_ptr[1:])
    return adj_ptr, adj_nodes, adj_weights


def build_instance(seed: int, index: int, conditions: dict[str, Any]) -> dict[str, Any]:
    """Build one uniform random weighted graph G(n, m) from the seed and the conditions.

    Edge *indices* are drawn out of the n(n-1)/2 possible pairs and decoded, rather than
    rejection-sampling endpoint pairs: one draw, no loop, and exactly the requested edge
    count on every instance, which keeps total weight comparable across a round.
    """
    n = int(conditions["n"])
    avg_degree = float(conditions["avg_degree"])
    weight_max = int(conditions["weight_max"])

    possible = n * (n - 1) // 2
    target = max(1, min(int(round(n * avg_degree / 2.0)), possible))
    picked = _task_rng(seed, index, "edges").choice(possible, size=target, replace=False)

    # Decoded with integer arithmetic rather than by inverting the triangular-number formula
    # in floating point, which lands a row off at the extremes and silently drops edges.
    row_sizes = np.arange(n - 1, 0, -1, dtype=np.int64)
    row_starts = np.zeros(n, dtype=np.int64)
    np.cumsum(row_sizes, out=row_starts[1:])
    u = np.searchsorted(row_starts, picked, side="right").astype(np.int64) - 1
    v = picked - row_starts[u] + u + 1
    edges = np.stack([u, v], axis=1).astype(np.int64)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges = np.ascontiguousarray(edges[order])

    weights = (
        np.ones(edges.shape[0], dtype=np.int64)
        if weight_max <= 1
        else _task_rng(seed, index, "weights").integers(1, weight_max + 1, size=edges.shape[0], dtype=np.int64)
    )
    return _instance(n, edges, weights)


def _instance(n: int, edges: np.ndarray, weights: np.ndarray) -> dict[str, Any]:
    adj_ptr, adj_nodes, adj_weights = _build_adjacency(n, edges, weights)
    strength = np.zeros(n, dtype=np.int64)
    np.add.at(strength, edges[:, 0], weights)
    np.add.at(strength, edges[:, 1], weights)
    return {
        "n": n,
        "edges": edges,
        "weights": weights,
        "adj_ptr": adj_ptr,
        "adj_nodes": adj_nodes,
        "adj_weights": adj_weights,
        "strength": strength,
    }


def normalise_sides(instance: dict[str, Any], action: Any) -> np.ndarray | str:
    """Turn a player response into a length-n 0/1 side vector, or a rejection reason.

    Every response is attacker-controlled input. Anything malformed resolves to a reason
    string the caller turns into a deliberate zero - never an exception, never a default that
    carries credit.
    """
    n = instance["n"]
    if action is None:
        return "no action returned"
    if isinstance(action, (str, bytes, bytearray, int, float, bool, complex)):
        return f"action must be a sequence, got {type(action).__name__}"
    if isinstance(action, (dict, set, frozenset)):
        return f"action must be a sequence, got {type(action).__name__}"
    try:
        array = np.asarray(action)
    except Exception:  # noqa: BLE001 - ragged or exotic input raises from numpy itself
        return "action could not be read as an array"

    # dtype.kind, not issubdtype(..., np.number): timedelta64 subclasses signedinteger,
    # passes that test, then raises on np.floor below. Booleans are accepted on purpose -
    # a boolean mask is the most natural thing to return and rejecting it would cost a
    # miner a submission over a dtype.
    if array.dtype.kind not in "biuf":
        return f"action must be numeric or boolean, got dtype {array.dtype}"
    if array.ndim != 1:
        return f"action must be 1-D of length {n}, got shape {array.shape}"
    if array.shape[0] != n:
        return f"action must have one side label per vertex: expected {n}, got {array.shape[0]}"
    if array.dtype.kind == "b":
        return array.astype(np.int64)
    if array.dtype.kind == "f":
        if not np.all(np.isfinite(array)):
            return "action contains NaN or infinity"
        if not np.all(array == np.floor(array)):
            return "side labels must be whole numbers"
    # Range-checked before astype: a uint64 near its maximum wraps silently into 0 or 1 and
    # a nonsense label would read as a valid side.
    if np.any(array < 0) or np.any(array > 1):
        return "side labels must be 0 or 1"
    return array.astype(np.int64)


def objective(instance: dict[str, Any], sides: np.ndarray) -> int:
    """Total weight of the edges whose endpoints sit on opposite sides."""
    edges = instance["edges"]
    if edges.shape[0] == 0:
        return 0
    crossing = sides[edges[:, 0]] != sides[edges[:, 1]]
    return int(instance["weights"][crossing].sum())


def _local_search(instance: dict[str, Any], sides: np.ndarray, max_sweeps: int) -> np.ndarray:
    """Flip any vertex whose neighbourhood says it is on the wrong side; repeat to a 1-opt
    local optimum.

    Each sweep computes every vertex's flip gain in one vectorised pass, then applies the
    improving flips sequentially so later vertices see earlier ones - applying them all at
    once instead lets two neighbours flip together and undo each other, which oscillates
    rather than converges.
    """
    sides = np.asarray(sides, dtype=np.int64).copy()
    edges, weights = instance["edges"], instance["weights"]
    strength = instance["strength"]
    adj_ptr, adj_nodes, adj_weights = instance["adj_ptr"], instance["adj_nodes"], instance["adj_weights"]
    n = instance["n"]

    for _ in range(max(0, max_sweeps)):
        agree = np.zeros(n, dtype=np.int64)
        same_side = sides[edges[:, 0]] == sides[edges[:, 1]]
        if np.any(same_side):
            np.add.at(agree, edges[same_side, 0], weights[same_side])
            np.add.at(agree, edges[same_side, 1], weights[same_side])
        gains = 2 * agree - strength
        candidates = np.flatnonzero(gains > 0)
        if candidates.size == 0:
            break
        for vertex in candidates:
            v = int(vertex)
            lo, hi = int(adj_ptr[v]), int(adj_ptr[v + 1])
            if lo == hi:
                continue
            neighbours = adj_nodes[lo:hi]
            nweights = adj_weights[lo:hi]
            same = int(nweights[sides[neighbours] == sides[v]].sum())
            # Re-checked against the live assignment: an earlier flip in this same sweep may
            # already have removed this vertex's reason to move.
            if 2 * same - int(strength[v]) > 0:
                sides[v] = 1 - sides[v]
    return sides


def reference_sides(instance: dict[str, Any]) -> np.ndarray:
    """Heaviest-first greedy construction, then 1-opt descent to convergence.

    This is the yardstick every task is scored against, not a bar to clear. The construction
    is the textbook one - visit vertices heaviest-first, place each on whichever side its
    already-placed neighbours argue against - and the descent after it is the first thing
    anyone tries on Max-Cut. A reference that stopped at the construction would be beaten on
    day one by four lines of flipping, and the leaderboard would measure nothing.
    """
    n = instance["n"]
    order = np.argsort(-instance["strength"], kind="stable")
    sides = np.full(n, -1, dtype=np.int64)
    adj_ptr, adj_nodes, adj_weights = instance["adj_ptr"], instance["adj_nodes"], instance["adj_weights"]
    for vertex in order:
        v = int(vertex)
        lo, hi = int(adj_ptr[v]), int(adj_ptr[v + 1])
        neighbours = adj_nodes[lo:hi]
        nweights = adj_weights[lo:hi]
        placed = sides[neighbours]
        on_zero = int(nweights[placed == 0].sum())
        on_one = int(nweights[placed == 1].sum())
        # Join the lighter side, so the heavier side's weight becomes cut weight.
        sides[v] = 1 if on_zero >= on_one else 0
    return _local_search(instance, sides, max_sweeps=REFERENCE_MAX_SWEEPS)


def observation_for(instance: dict[str, Any]) -> dict[str, Any]:
    """What the player is given: the graph, and nothing else about the round.

    Built field by field rather than by handing over the instance, so nothing the referee
    keeps - the block labels, the conditions, the seed - can leak by accident.
    """
    return {
        "n": int(instance["n"]),
        "edges": instance["edges"].tolist(),
        "weights": instance["weights"].tolist(),
    }


def write_record(index: int, record: dict[str, Any]) -> None:
    """Persist one task's record. Best-effort: a failed write never changes a score."""
    try:
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        (HISTORY_DIR / f"task-{index:04d}.json").write_text(json.dumps(record, indent=2))
    except Exception as exc:  # noqa: BLE001
        print(f"record write failed for task {index}: {exc}", file=sys.stderr)


class MaxCutRandomReferee(Referee):
    def play_game(self, ctx: RefereeContext, players: list[PlayerClient]) -> GameResult:
        started = time.monotonic()
        config = ctx.config or {}
        tasks = config.get("tasks", [])
        player = players[0]

        ratios: list[float] = []
        summary: list[dict[str, Any]] = []
        solved = 0

        for index, task in enumerate(tasks):
            conditions = {k: task[k] for k in CONDITION_KEYS}
            instance = build_instance(ctx.seed, index, conditions)
            reference = objective(instance, reference_sides(instance))

            try:
                action = player.act(observation=observation_for(instance), deadline_ms=DEADLINE_MS)
                fault = ""
            except PlayerError as exc:
                action, fault = None, f"player fault: {exc}"
            except Exception as exc:  # noqa: BLE001
                # Anything the transport can raise - a malformed body, a reset connection, a
                # decode failure - resolves to a scored zero for this task. An exception
                # escaping here would be a referee failure charged to the competition rather
                # than to the submission, which would make crashing the scorer pay better
                # than answering badly.
                action, fault = None, f"player fault: {type(exc).__name__}"

            outcome = fault if fault else normalise_sides(instance, action)
            if isinstance(outcome, str):
                reason, value, ratio = outcome, 0, 0.0
            else:
                reason = "scored"
                value = objective(instance, outcome)
                # Every assignment is feasible on Max-Cut - there are no side constraints -
                # so the whole job of separating good from bad falls to the ratio. Bounded
                # above so one task cannot carry the mean, and every task is required: a
                # rejected task contributes 0.0 rather than dropping out of the denominator.
                ratio = min(RATIO_CAP, value / reference) if reference > 0 else 0.0
                solved += 1

            ratios.append(ratio)
            row = {
                "format": RECORD_FORMAT,
                "task": task.get("task_name", f"task-{index}"),
                "conditions": conditions,
                "terminal_reason": reason,
                "reference_weight": reference,
                "submitted_weight": value,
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
    MaxCutRandomReferee().run()
