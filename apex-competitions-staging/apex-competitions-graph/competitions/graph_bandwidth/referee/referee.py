"""graph_bandwidth gym_v1 REFEREE (the scorer sandbox, run by convention at /app/referee.py).

Holds everything the submission must not see: instance generation, the reference solver and
the scoring rule. Drives the player over the per-job network and writes /data/result.json
plus one record per task.

The task: lay the vertices of a graph out in a line, one per position, so that the longest
edge — the largest gap between the positions of two adjacent vertices — is as short as
possible. The graphs are built as small dense blocks joined into a tree, with a few stray
chords. That shape matters: the blocks must be kept contiguous AND the tree of blocks must
be flattened into a good linear order, and a layout can be perfect on one of those and poor
on the other. Breadth-first layouts handle the blocks and mishandle the tree.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from gym_v1.client import PlayerClient, PlayerError
from gym_v1.referee import GameResult, Referee, RefereeContext

HISTORY_DIR = Path("/data/history")
RECORD_FORMAT = "graph_bandwidth/1"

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
    payload = f"apex-bandwidth-v1|{seed}|{index}|{label}".encode()
    digest = hashlib.blake2b(payload, digest_size=32).digest()
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(int.from_bytes(digest, "little"))))


def _components(adjacency: np.ndarray) -> np.ndarray:
    n = adjacency.shape[0]
    label = -np.ones(n, dtype=np.int64)
    current = 0
    for start in range(n):
        if label[start] >= 0:
            continue
        queue = deque([start])
        label[start] = current
        while queue:
            u = queue.popleft()
            for v in np.flatnonzero(adjacency[u]):
                if label[v] < 0:
                    label[v] = current
                    queue.append(int(v))
        current += 1
    return label


def build_instance(seed: int, index: int, conditions: dict[str, Any]) -> dict[str, Any]:
    """Build one instance from the round seed and the task's conditions."""
    n = int(conditions["n"])
    block_size = int(conditions["block_size"])
    block_density = float(conditions["block_density"])
    chord_ratio = float(conditions["chord_ratio"])

    rng = _task_rng(seed, index, "graph")
    adjacency = np.zeros((n, n), dtype=bool)
    blocks = [list(range(i, min(n, i + block_size))) for i in range(0, n, block_size)]

    for block in blocks:
        idx = np.array(block)
        if block_density >= 1.0:
            adjacency[np.ix_(idx, idx)] = True
        else:
            draw = rng.random((idx.size, idx.size)) < block_density
            draw = np.triu(draw, 1)
            adjacency[np.ix_(idx, idx)] |= draw | draw.T

    # join the blocks into a random tree: one edge from each block to an earlier one
    for b in range(1, len(blocks)):
        parent = blocks[int(rng.integers(0, b))]
        u = int(parent[int(rng.integers(0, len(parent)))])
        v = int(blocks[b][int(rng.integers(0, len(blocks[b])))])
        adjacency[u, v] = adjacency[v, u] = True

    for _ in range(int(chord_ratio * n)):
        u, v = rng.integers(0, n, 2)
        if u != v:
            adjacency[u, v] = adjacency[v, u] = True

    np.fill_diagonal(adjacency, False)
    label = _components(adjacency)
    while label.max() > 0:
        a = int(np.flatnonzero(label == 0)[0])
        b = int(np.flatnonzero(label == 1)[0])
        adjacency[a, b] = adjacency[b, a] = True
        label = _components(adjacency)

    edges = np.array(np.triu(adjacency, 1).nonzero()).T.astype(np.int64)
    return {"n": n, "adjacency": adjacency, "edges": edges}


def bandwidth(instance: dict[str, Any], position: np.ndarray) -> int:
    """Longest edge under a layout. `position[v]` is the slot vertex v sits in."""
    edges = instance["edges"]
    return int(np.abs(position[edges[:, 0]] - position[edges[:, 1]]).max())


def _position_of(order: list[int] | np.ndarray) -> np.ndarray:
    order = np.asarray(order, dtype=np.int64)
    position = np.empty(order.size, dtype=np.int64)
    position[order] = np.arange(order.size)
    return position


def _cuthill_mckee_order(adjacency: np.ndarray, start: int) -> list[int]:
    """Breadth-first order, visiting each frontier's neighbours lowest-degree first."""
    n = adjacency.shape[0]
    degree = adjacency.sum(axis=1)
    seen = np.zeros(n, dtype=bool)
    order: list[int] = []
    queue = deque([start])
    seen[start] = True
    while queue or not seen.all():
        if not queue:
            remaining = np.flatnonzero(~seen)
            nxt = int(remaining[int(np.argmin(degree[remaining]))])
            queue.append(nxt)
            seen[nxt] = True
        u = queue.popleft()
        order.append(u)
        neighbours = [int(v) for v in np.flatnonzero(adjacency[u]) if not seen[v]]
        neighbours.sort(key=lambda v: int(degree[v]))
        for v in neighbours:
            seen[v] = True
            queue.append(v)
    return order


def reference_position(instance: dict[str, Any]) -> np.ndarray:
    """Cuthill-McKee from EVERY start vertex, in both orientations; best layout wins.

    This is the yardstick every task is scored against, not a bar to clear. Starting from
    every vertex exhausts the restart axis deliberately: single-start Cuthill-McKee is very
    sensitive to its start, so a reference that picked one start would improve a lot when
    given more time, and the leaderboard would then be measuring the miner's CPU rather than
    the miner's method. With every start already taken, extra compute buys the reference
    nothing, so everything above it has to come from a different kind of search — one that
    reorders a layout rather than generating a new one.
    """
    adjacency = instance["adjacency"]
    best = None
    best_bandwidth = None
    for start in range(instance["n"]):
        order = _cuthill_mckee_order(adjacency, start)
        # The reverse of a Cuthill-McKee order is the "reverse Cuthill-McKee" layout; it is
        # a different layout and free to evaluate, so both orientations are tried.
        for candidate in (order, order[::-1]):
            position = _position_of(candidate)
            value = bandwidth(instance, position)
            if best_bandwidth is None or value < best_bandwidth:
                best_bandwidth, best = value, position
    return best  # type: ignore[return-value]


def normalise_layout(instance: dict[str, Any], action: Any) -> np.ndarray | str:
    """Turn a player response into a layout, or return a rejection reason.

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
    if array.size != n:
        return f"layout must have exactly {n} entries, got {array.size}"
    if array.dtype.kind == "f" and not np.all(np.isfinite(array)):
        return "action contains NaN or infinity"
    if not np.all(array == np.floor(array)):
        return "layout must contain whole numbers"
    # Range-check before astype: a uint64 near its maximum wraps silently into a valid index.
    if array.min() < 0 or array.max() >= n:
        return f"vertex index outside [0, {n})"
    order = array.astype(np.int64)
    if np.unique(order).size != n:
        return "layout is not a permutation (repeated vertex)"
    return _position_of(order)


def observation_for(instance: dict[str, Any]) -> dict[str, Any]:
    """What the player is given. The graph, and nothing else about the round."""
    return {
        "n": instance["n"],
        "edges": instance["edges"].tolist(),
    }


def write_record(index: int, record: dict[str, Any]) -> None:
    """Persist one task's record. Best-effort: a failed write never changes a score."""
    try:
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        (HISTORY_DIR / f"task-{index:04d}.json").write_text(json.dumps(record, indent=2))
    except Exception as exc:  # noqa: BLE001
        print(f"record write failed for task {index}: {exc}", file=sys.stderr)


class GraphBandwidthReferee(Referee):
    def play_game(self, ctx: RefereeContext, players: list[PlayerClient]) -> GameResult:
        started = time.monotonic()
        config = ctx.config or {}
        tasks = config.get("tasks", [])
        player = players[0]

        ratios: list[float] = []
        summary: list[dict[str, Any]] = []
        solved = 0

        for index, task in enumerate(tasks):
            conditions = {k: task[k] for k in ("n", "block_size", "block_density", "chord_ratio")}
            instance = build_instance(ctx.seed, index, conditions)
            reference = bandwidth(instance, reference_position(instance))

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

            outcome = normalise_layout(instance, action) if not fault else fault
            if isinstance(outcome, str):
                reason, value, ratio = (fault or outcome), 0, 0.0
            else:
                value = bandwidth(instance, outcome)
                if value <= 0:
                    # Only possible on an edgeless graph, which the generator cannot produce.
                    reason, ratio = "degenerate zero-bandwidth layout", 0.0
                else:
                    reason = "scored"
                    # Lower bandwidth is better, so the ratio inverts. Bounded above so one
                    # task cannot carry the mean, and every task is required: a rejected task
                    # contributes 0.0 rather than dropping out of the denominator.
                    ratio = min(5.0, reference / value) if reference > 0 else 0.0
                    solved += 1

            ratios.append(ratio)
            row = {
                "format": RECORD_FORMAT,
                "task": task.get("task_name", f"task-{index}"),
                "conditions": conditions,
                "terminal_reason": reason,
                "reference_bandwidth": reference,
                "submitted_bandwidth": value,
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
    GraphBandwidthReferee().run()
