"""graph_coloring_leighton gym_v1 REFEREE (the scorer sandbox, run by convention at /app/referee.py).

Holds everything the submission must not see: instance generation, the reference colouring
heuristic and the scoring rule. Drives the player over the per-job network and writes
/data/result.json plus one record per task.

The task: assign a colour to every vertex of an undirected graph so that no edge joins two
vertices of the same colour, using as few distinct colours as possible. Minimum graph
colouring is NP-hard and the gap between what a single constructive pass finds and what
exists is wide: DSATUR, the strongest classical one-pass heuristic, routinely sits well above
the chromatic number on instances whose chromatic number is known by construction. Closing
that gap needs search, not a better ordering rule.

This board runs the Leighton family (Leighton, 1979): a planted k-colouring with a
large number of cliques of mixed size embedded across the colour classes, so the
graph is locally dense and globally sparse. Each clique takes at most one vertex
per class, so the planted colouring survives and the chromatic number is pinned at
the size of the largest embedded clique. The local density is what misleads a
saturation-driven pass: it keeps finding reasons to open a new colour.

Provenance: classic minimum graph colouring. The instance family follows the shape of the
Second DIMACS Implementation Challenge benchmark set (Johnson & Trick, 1993), specifically the le450_* Leighton instances (Leighton, 1979).
The generator here is our own reimplementation of that scheme; no DIMACS instance file is
redistributed.

Lower is better on the raw objective (fewer colours), so the score is inverted: a task scores
the reference colour count divided by the submission's colour count. Higher raw_score is
better, which is what the spec declares.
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
RECORD_FORMAT = "graph_coloring_leighton/1"

#: Per-task wall clock the player gets to answer. A boundary, not a quantity: it decides
#: whether a response counted at all, never how much it was worth. Nothing in raw_score is
#: measured in wall-clock time, so a throttled host changes nothing about the result.
DEADLINE_MS = 4000

#: The conditions a task carries. These are problem conditions, never seeds: everything
#: random is derived from the platform-injected SEED inside this image.
CONDITION_KEYS = ("n", "k", "cliques", "max_clique")

#: Clamp on a single task's ratio, so no one task can carry the mean.
RATIO_CAP = 5.0


def _task_rng(seed: int, index: int, label: str) -> np.random.Generator:
    """Deterministic per-task, per-structure randomness.

    Everything derives from the platform's injected SEED and the task index, so the same
    round regenerates identically in the referee no matter where it runs. Separate labels
    keep one part of the instance stable when another part's sampling changes.
    """
    payload = f"apex-gcol-leighton-v1|{seed}|{index}|{label}".encode()
    digest = hashlib.blake2b(payload, digest_size=32).digest()
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(int.from_bytes(digest, "little"))))


def _neighbour_lists(n: int, edges: np.ndarray) -> tuple:
    """Adjacency lists as a tuple of sorted int64 arrays.

    Built from the edge array with a counting sort rather than a dict of sets, so the result
    is a pure function of `edges` with no dependence on hash or set ordering.
    """
    if edges.size == 0:
        return tuple(np.empty(0, dtype=np.int64) for _ in range(n))
    both = np.concatenate([edges, edges[:, ::-1]], axis=0)
    order = np.lexsort((both[:, 1], both[:, 0]))
    both = both[order]
    counts = np.bincount(both[:, 0], minlength=n)
    bounds = np.concatenate([[0], np.cumsum(counts)])
    tail = both[:, 1]
    return tuple(tail[bounds[v] : bounds[v + 1]].copy() for v in range(n))


def _dedup_edges(pairs: np.ndarray) -> np.ndarray:
    """Normalise a pile of vertex pairs into sorted unique u<v edges."""
    if pairs.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    pairs = pairs.astype(np.int64)
    lo = np.minimum(pairs[:, 0], pairs[:, 1])
    hi = np.maximum(pairs[:, 0], pairs[:, 1])
    keep = lo != hi
    lo, hi = lo[keep], hi[keep]
    if lo.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    packed = np.unique(lo * (1 << 32) + hi)
    return np.stack([packed >> 32, packed & 0xFFFFFFFF], axis=1).astype(np.int64)



def build_instance(seed: int, index: int, conditions: dict[str, Any]) -> dict[str, Any]:
    """Build one Leighton graph from the round seed and the task's conditions.

    A planted equal-sized k-colouring with `cliques` cliques of mixed size embedded across
    the classes. Each clique takes at most one vertex per class, so the planted colouring
    survives; the largest clique is forced to appear at full size so the chromatic number is
    pinned at k rather than merely bounded by it.
    """
    n = int(conditions["n"])
    k = int(conditions["k"])
    cliques = int(conditions["cliques"])
    max_clique = int(conditions["max_clique"])

    # `arange(n) % k`, not `repeat(arange(k), ceil(n/k))[:n]`: the latter truncates whole
    # classes off the end whenever k does not divide n, which leaves a colour class EMPTY and
    # makes the clique draw below raise. A referee that raises during instance generation is a
    # referee failure charged to this competition, so the class sizes are made structurally
    # balanced rather than checked for afterwards.
    classes = np.arange(n, dtype=np.int64) % k
    _task_rng(seed, index, "leighton-classes").shuffle(classes)
    by_class = [np.flatnonzero(classes == c) for c in range(k)]

    rng = _task_rng(seed, index, "leighton-cliques")
    # Sizes skewed small, with the maximum guaranteed to appear.
    sizes = rng.integers(3, max_clique + 1, size=cliques)
    sizes[0] = max_clique
    pairs: list[np.ndarray] = []
    for size in sizes:
        size = int(min(int(size), k))
        chosen_classes = rng.choice(k, size=size, replace=False)
        members = np.array(
            [int(rng.choice(by_class[int(c)])) for c in chosen_classes], dtype=np.int64
        )
        a, b = np.triu_indices(size, k=1)
        pairs.append(np.stack([members[a], members[b]], axis=1))
    edges = _dedup_edges(np.concatenate(pairs, axis=0))

    return {
        "n": n,
        "edges": edges,
        "neighbours": _neighbour_lists(n, edges),
        "planted_k": k,
    }


def normalise_colouring(instance: dict[str, Any], action: Any) -> np.ndarray | str:
    """Turn a player response into a length-n int64 colour vector, or a rejection reason.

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
    # passes that test, then raises on np.floor below.
    if array.dtype.kind not in "biuf":
        return f"action must be numeric, got dtype {array.dtype}"
    if array.ndim != 1:
        return f"action must be 1-D of length {n}, got shape {array.shape}"
    if array.shape[0] != n:
        return f"action must have one colour per vertex: expected {n}, got {array.shape[0]}"
    if array.dtype.kind == "f":
        if not np.all(np.isfinite(array)):
            return "action contains NaN or infinity"
        if not np.all(array == np.floor(array)):
            return "colour labels must be whole numbers"
    # Range-checked before astype: a uint64 near its maximum wraps silently into a small
    # int64, which would turn a nonsense label into a plausible one.
    if np.any(array < 0) or np.any(array > n):
        return f"colour labels must lie in [0, {n}]"
    return array.astype(np.int64)


def improper_reason(instance: dict[str, Any], colours: np.ndarray) -> str:
    """Return a reason string if any edge is monochromatic, else an empty string.

    Labels need not be contiguous or start at zero - only the count of distinct labels is
    scored - but every edge must be bichromatic. An improper colouring is not merely bad,
    it is not a colouring.
    """
    edges = instance["edges"]
    if edges.shape[0] == 0:
        return ""
    u, v = edges[:, 0], edges[:, 1]
    clash = np.flatnonzero(colours[u] == colours[v])
    if clash.size:
        first = int(clash[0])
        return (
            f"improper colouring: {int(clash.size)} monochromatic edge(s), e.g. "
            f"({int(u[first])}, {int(v[first])}) both colour {int(colours[u[first]])}"
        )
    return ""


def objective(colours: np.ndarray) -> int:
    """The quantity being minimised: how many distinct colours the assignment uses."""
    return int(np.unique(colours).size)


def reference_colouring(instance: dict[str, Any]) -> np.ndarray:
    """DSATUR (Brelaz, 1979) - the standard constructive heuristic, and the yardstick.

    Not a bar to clear and not a straw man: DSATUR beats random-order and largest-first
    greedy on every family here. A reference that ignored saturation would be beaten on day
    one by anyone who had read a textbook, and the leaderboard would top out immediately.
    The headroom a miner is paid for is the search a single constructive pass cannot do.
    """
    n = instance["n"]
    neighbours = instance["neighbours"]
    degree = np.array([nb.size for nb in neighbours], dtype=np.int64)

    # used[v, c] is True when a neighbour of v already holds colour c. At most n colours can
    # ever be needed, so the matrix is sized once and never grows.
    used = np.zeros((n, n), dtype=bool)
    saturation = np.zeros(n, dtype=np.int64)
    colours = np.full(n, -1, dtype=np.int64)
    uncoloured = np.ones(n, dtype=bool)

    for _ in range(n):
        candidates = np.flatnonzero(uncoloured)
        sat = saturation[candidates]
        best = candidates[sat == sat.max()]
        # argmax takes the first maximum, so ties break on the lowest index and the whole
        # procedure is a pure function of the graph.
        v = int(best[degree[best].argmax()])

        colour = int(np.argmin(used[v]))
        colours[v] = colour
        uncoloured[v] = False

        nb = neighbours[v]
        if nb.size:
            fresh = nb[~used[nb, colour]]
            used[fresh, colour] = True
            saturation[fresh] += 1

    return colours


def observation_for(instance: dict[str, Any]) -> dict[str, Any]:
    """What the player is given: the graph, and nothing else about the round.

    Built field by field rather than by handing over the instance, so nothing the referee
    keeps - the planted colour count, the conditions, the seed - can leak by accident.
    """
    return {
        "n": int(instance["n"]),
        "edges": instance["edges"].tolist(),
    }


def write_record(index: int, record: dict[str, Any]) -> None:
    """Persist one task's record. Best-effort: a failed write never changes a score."""
    try:
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        (HISTORY_DIR / f"task-{index:04d}.json").write_text(json.dumps(record, indent=2))
    except Exception as exc:  # noqa: BLE001
        print(f"record write failed for task {index}: {exc}", file=sys.stderr)


class GraphColouringLeightonReferee(Referee):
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
            reference = objective(reference_colouring(instance))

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

            outcome = fault if fault else normalise_colouring(instance, action)
            if isinstance(outcome, str):
                reason, used_colours, ratio = outcome, 0, 0.0
            else:
                bad = improper_reason(instance, outcome)
                if bad:
                    reason, used_colours, ratio = bad, 0, 0.0
                else:
                    reason = "scored"
                    used_colours = objective(outcome)
                    # Fewer colours is better, so the ratio is inverted. Bounded above so one
                    # task cannot carry the mean, and every task is required: a rejected task
                    # contributes 0.0 rather than dropping out of the denominator.
                    ratio = min(RATIO_CAP, reference / used_colours) if used_colours > 0 else 0.0
                    solved += 1

            ratios.append(ratio)
            row = {
                "format": RECORD_FORMAT,
                "task": task.get("task_name", f"task-{index}"),
                "conditions": conditions,
                "terminal_reason": reason,
                "reference_colours": reference,
                "submitted_colours": used_colours,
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
    GraphColouringLeightonReferee().run()
