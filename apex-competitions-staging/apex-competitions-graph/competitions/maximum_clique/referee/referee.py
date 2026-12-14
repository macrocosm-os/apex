"""maximum_clique gym_v1 REFEREE (the scorer sandbox, run by convention at /app/referee.py).

Holds everything the submission must not see: instance generation, the reference solver and
the scoring rule. Drives the player over the per-job network and writes /data/result.json
plus one record per task.

The task: find the largest set of vertices that are all pairwise adjacent. The graphs are
dense, which is where clique search is interesting — in a dense graph a greedy expansion
reaches roughly half the size of the best clique, so the gap between "a clique" and "a large
clique" is wide and has to be closed by search rather than by construction.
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
RECORD_FORMAT = "maximum_clique/1"

#: Per-task wall clock the player gets to answer. A boundary, not a quantity: it decides
#: whether a response counted at all, never how much it was worth. Nothing in raw_score is
#: measured in wall-clock time, so a throttled host changes nothing about the result.
DEADLINE_MS = 2500


def _task_rng(seed: int, index: int, label: str) -> np.random.Generator:
    """Deterministic per-task, per-structure randomness.

    Everything derives from the platform's injected SEED and the task index, so the same
    round regenerates identically in the referee no matter where it runs. Separate labels
    keep one part of the instance stable when another part's sampling changes.
    """
    payload = f"apex-clique-v1|{seed}|{index}|{label}".encode()
    digest = hashlib.blake2b(payload, digest_size=32).digest()
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(int.from_bytes(digest, "little"))))


def build_instance(seed: int, index: int, conditions: dict[str, Any]) -> dict[str, Any]:
    """Build one instance from the round seed and the task's conditions.

    A dense background graph with one larger clique written into it, after which the
    vertices of that clique have their surplus outside edges trimmed back towards the median
    degree. Without that trim the clique is a bump in the degree sequence and a single sort
    finds it; with it, degree alone says nothing.
    """
    n = int(conditions["n"])
    edge_prob = float(conditions["edge_prob"])
    planted_size = int(conditions["planted_size"])

    rng = _task_rng(seed, index, "graph")
    adjacency = rng.random((n, n)) < edge_prob
    adjacency = np.triu(adjacency, 1)
    adjacency = adjacency | adjacency.T

    members = rng.choice(n, size=planted_size, replace=False)
    adjacency[np.ix_(members, members)] = True
    np.fill_diagonal(adjacency, False)

    inside = np.zeros(n, dtype=bool)
    inside[members] = True
    degrees = adjacency.sum(axis=1)
    target = int(np.median(degrees))
    for v in members:
        outside = np.flatnonzero(adjacency[v] & ~inside)
        surplus = int(adjacency[v].sum()) - target
        if surplus > 0 and outside.size:
            drop = rng.choice(outside, size=min(surplus, outside.size), replace=False)
            adjacency[v, drop] = False
            adjacency[drop, v] = False
    np.fill_diagonal(adjacency, False)
    return {"adjacency": adjacency, "n": n}


def is_clique(adjacency: np.ndarray, vertices: np.ndarray) -> bool:
    if vertices.size <= 1:
        return True
    block = adjacency[np.ix_(vertices, vertices)]
    return bool((block | np.eye(vertices.size, dtype=bool)).all())


def reference_clique(instance: dict[str, Any]) -> np.ndarray:
    """Greedy expansion from EVERY vertex, picking the candidate of highest in-candidate
    degree and breaking ties by lowest index; the best clique found wins.

    This is the yardstick every task is scored against, not a bar to clear. Starting from
    every vertex exhausts the restart axis deliberately: a reference that sampled starts
    would improve when given more time, and the leaderboard would then be measuring the
    miner's CPU rather than the miner's method. With every start already taken, extra
    compute buys the reference nothing, so everything above it has to come from a better
    search — swapping vertices out of a clique to get two back in, which this never does.
    """
    adjacency = instance["adjacency"]
    n = instance["n"]
    best = np.zeros(0, dtype=np.int64)
    for start in range(n):
        clique = [start]
        candidates = adjacency[start].copy()
        while candidates.any():
            idx = np.flatnonzero(candidates)
            degree = adjacency[np.ix_(idx, idx)].sum(axis=1)
            pick = int(idx[int(np.argmax(degree))])
            clique.append(pick)
            candidates &= adjacency[pick]
        if len(clique) > best.size:
            best = np.array(sorted(clique), dtype=np.int64)
    return best


def normalise_vertices(instance: dict[str, Any], action: Any) -> np.ndarray | str:
    """Turn a player response into sorted unique vertex indices, or a rejection reason.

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
    except Exception:  # noqa: BLE001
        return "action could not be read as an array"

    # dtype.kind, not issubdtype(..., np.number): timedelta64 subclasses signedinteger,
    # passes that test, then raises on np.floor below.
    if array.dtype.kind not in "biuf":
        return f"action must be numeric, got dtype {array.dtype}"
    if array.ndim != 1:
        return f"action must be 1-D, got shape {array.shape}"
    if array.size == 0:
        return np.zeros(0, dtype=np.int64)
    if array.dtype.kind == "f" and not np.all(np.isfinite(array)):
        return "action contains NaN or infinity"
    if not np.all(array == np.floor(array)):
        return "vertex list must contain whole numbers"
    # Range-check before astype: a uint64 near its maximum wraps silently into a valid index.
    if array.min() < 0 or array.max() >= n:
        return f"vertex index outside [0, {n})"
    vertices = array.astype(np.int64)
    if vertices.size != np.unique(vertices).size:
        return "vertex list contains duplicates"
    return np.sort(vertices)


def observation_for(instance: dict[str, Any]) -> dict[str, Any]:
    """What the player is given. The graph, and nothing else about the round.

    Note what is NOT here: the reference clique, the planted vertices, the seed, the
    reference's size. The player gets the graph and has to find a clique in it.
    """
    adjacency = instance["adjacency"]
    return {
        "n": instance["n"],
        "adjacency": [np.flatnonzero(row).tolist() for row in adjacency],
    }


def write_record(index: int, record: dict[str, Any]) -> None:
    """Persist one task's record. Best-effort: a failed write never changes a score."""
    try:
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        (HISTORY_DIR / f"task-{index:04d}.json").write_text(json.dumps(record, indent=2))
    except Exception as exc:  # noqa: BLE001
        print(f"record write failed for task {index}: {exc}", file=sys.stderr)


class MaximumCliqueReferee(Referee):
    def play_game(self, ctx: RefereeContext, players: list[PlayerClient]) -> GameResult:
        started = time.monotonic()
        config = ctx.config or {}
        tasks = config.get("tasks", [])
        player = players[0]

        ratios: list[float] = []
        summary: list[dict[str, Any]] = []
        solved = 0

        for index, task in enumerate(tasks):
            conditions = {k: task[k] for k in ("n", "edge_prob", "planted_size")}
            instance = build_instance(ctx.seed, index, conditions)
            reference = int(reference_clique(instance).size)

            try:
                action = player.act(observation=observation_for(instance), deadline_ms=DEADLINE_MS)
                fault = ""
            except PlayerError as exc:
                action, fault = None, f"player fault: {exc}"
            except Exception as exc:  # noqa: BLE001
                # Anything the transport can raise — a malformed body, a reset connection, a
                # decode failure — resolves to a scored zero for this task. An exception
                # escaping here would be a referee failure charged to the competition rather
                # than to the submission, which would make crashing the scorer pay better
                # than answering badly.
                action, fault = None, f"player fault: {type(exc).__name__}"

            outcome = normalise_vertices(instance, action) if not fault else fault
            if isinstance(outcome, str):
                reason, value, ratio = (fault or outcome), 0, 0.0
            elif outcome.size == 0:
                # Vacuously a clique, worth nothing. Counted as a rejected task so the
                # "scored" tally means "returned something of value", not "returned JSON".
                reason, value, ratio = "empty vertex set", 0, 0.0
            elif not is_clique(instance["adjacency"], outcome):
                reason, value, ratio = "submitted vertices are not a clique", 0, 0.0
            else:
                reason = "scored"
                value = int(outcome.size)
                # Ratio to the reference. Bounded above so one task cannot carry the mean,
                # and every task is required: a rejected task contributes 0.0 rather than
                # dropping out of the denominator.
                ratio = min(5.0, value / reference) if reference > 0 else 0.0
                solved += 1

            ratios.append(ratio)
            row = {
                "format": RECORD_FORMAT,
                "task": task.get("task_name", f"task-{index}"),
                "conditions": conditions,
                "terminal_reason": reason,
                "reference_size": reference,
                "submitted_size": value,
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
    MaximumCliqueReferee().run()
