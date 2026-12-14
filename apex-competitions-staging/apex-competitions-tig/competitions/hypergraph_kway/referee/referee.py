"""hypergraph_kway gym_v1 REFEREE (the scorer sandbox, run by convention at /app/referee.py).

Holds everything the submission must not see: instance generation, the reference solver and
the scoring rule. Drives the player over the per-job network and writes /data/result.json
plus one record per task.

The task: split the vertices of a hypergraph into EIGHT parts under a tight 3% balance
tolerance, cutting as few nets as possible. A net (hyperedge) joins any number of vertices
and is cut the moment any one of them sits in a different part, so local moves interact at
long range. Eight-way balance leaves almost no slack: most single-vertex moves are blocked
by the size limit, so progress needs moves that look sideways rather than downhill, which
is a different search problem from bisection rather than a bigger one.

Balance is a hard constraint, not a penalty term. Without it the trivial answer — put every
vertex in part 0 — cuts nothing and wins, so an over-full part is a rejected task, not a
discounted one. Under a 3% tolerance that constraint binds on almost every move.

Scores are reported as cut nets *below* the random-partition floor: the number of nets a
uniformly random assignment would be expected to cut. At these net sizes almost every
answer cuts almost every net, so without the shift the entire competitive range compresses
into a few percent of the scale. The shift is affine and reorders nothing.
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
RECORD_FORMAT = "hypergraph_kway/1"

#: Per-task wall clock the player gets to answer. A boundary, not a quantity: it decides
#: whether a response counted at all, never how much it was worth. Nothing in raw_score is
#: measured in wall-clock time, so a throttled host changes nothing about the result.
DEADLINE_MS = 3000

#: Ratio clamp on the per-task score, so no single task can carry the mean.
RATIO_CLAMP = 5.0


def _task_rng(seed: int, index: int, label: str) -> np.random.Generator:
    """Deterministic per-task, per-structure randomness.

    Everything derives from the platform's injected SEED and the task index, so the same
    round regenerates identically in the referee no matter where it runs. Separate labels
    keep the latent groups stable when the net sampling changes.
    """
    payload = f"apex-hgp-kway-v1|{seed}|{index}|{label}".encode()
    digest = hashlib.blake2b(payload, digest_size=32).digest()
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(int.from_bytes(digest, "little"))))


def build_instance(seed: int, index: int, conditions: dict[str, Any]) -> dict[str, Any]:
    """Planted-cluster hypergraph in CSR form, plus the balance contract.

    Vertices are drawn into latent groups and most nets are drawn wholly inside one group,
    at a controlled locality. Nets are stored as a flat vertex array with an offset pointer
    — the layout every serious partitioner uses, because a list of lists makes the inner
    loop of a refinement pass allocate.
    """
    n = int(conditions["n"])
    k = int(conditions["k"])
    groups = int(conditions["groups"])
    locality = float(conditions["locality"])
    net_size_max = int(conditions["net_size_max"])
    epsilon = float(conditions["epsilon"])
    num_nets = int(round(n * float(conditions["nets_per_vertex"])))

    g_rng = _task_rng(seed, index, "groups")
    s_rng = _task_rng(seed, index, "net-sizes")
    m_rng = _task_rng(seed, index, "net-membership")

    group_of = g_rng.integers(0, groups, size=n, dtype=np.int64)
    members = [np.flatnonzero(group_of == g) for g in range(groups)]
    # A group that drew no vertices would make the membership draw below undefined.
    members = [arr if arr.size >= 2 else np.arange(n, dtype=np.int64) for arr in members]

    sizes = s_rng.integers(2, net_size_max + 1, size=num_nets, dtype=np.int64)
    local = m_rng.random(num_nets) < locality
    home = m_rng.integers(0, groups, size=num_nets, dtype=np.int64)

    pieces: list[np.ndarray] = []
    ptr = np.zeros(num_nets + 1, dtype=np.int64)
    for i in range(num_nets):
        pool = members[int(home[i])] if local[i] else None
        size = int(sizes[i])
        if pool is None:
            chosen = m_rng.choice(n, size=min(size, n), replace=False)
        else:
            chosen = pool[m_rng.choice(pool.size, size=min(size, int(pool.size)), replace=False)]
        chosen = np.sort(chosen.astype(np.int64))
        pieces.append(chosen)
        ptr[i + 1] = ptr[i] + chosen.size

    net_vertices = np.concatenate(pieces).astype(np.int64)

    # The transpose incidence, built once at generation time: every solver and the scorer
    # want vertex -> nets, and recomputing it per call is the easiest way to blow the budget.
    owner = np.repeat(np.arange(num_nets, dtype=np.int64), np.diff(ptr))
    order = np.argsort(net_vertices, kind="stable")
    vertex_nets = owner[order]
    counts = np.bincount(net_vertices, minlength=n).astype(np.int64)
    vertex_ptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(counts, out=vertex_ptr[1:])

    return {
        "num_vertices": n,
        "k": k,
        "epsilon": epsilon,
        "net_ptr": ptr,
        "net_vertices": net_vertices,
        "vertex_ptr": vertex_ptr,
        "vertex_nets": vertex_nets,
        "num_nets": num_nets,
        "max_part_size": int(np.floor((1.0 + epsilon) * n / k)),
    }


def normalise_parts(instance: dict[str, Any], action: Any) -> np.ndarray | str:
    """Turn a player response into an (n,) int64 part-assignment, or a rejection reason.

    Every response is attacker-controlled input. Anything malformed resolves to a reason
    string the caller turns into a deliberate zero — never an exception, never a default
    that carries credit.
    """
    n = instance["num_vertices"]
    k = instance["k"]
    if action is None:
        return "no action returned"
    if isinstance(action, (str, bytes, bytearray, int, float, bool, complex)):
        return f"action must be a sequence of {n} part labels, got {type(action).__name__}"
    if isinstance(action, dict):
        return "action must be a sequence of part labels, got dict"

    try:
        array = np.asarray(action)
    except Exception:  # noqa: BLE001 - ragged input raises from numpy itself
        return "action could not be read as an array"

    if array.dtype == object:
        return "action has object dtype; expected numeric part labels"
    # Tested on dtype.kind, not with np.issubdtype(..., np.number). numpy's timedelta64 is
    # a subclass of signedinteger, so the issubdtype test calls it a number and np.floor
    # below then raises TypeError on it — a hostile submission turning into what reads as a
    # platform fault. Bool, signed, unsigned and float are the only kinds a part label can
    # honestly have.
    if array.dtype.kind not in "biuf":
        return f"action must be integer or float part labels, got dtype {array.dtype}"
    if array.ndim != 1:
        return f"action must be 1-D of length {n}, got shape {array.shape}"
    if array.shape[0] != n:
        return f"action must have one label per vertex: expected {n}, got {array.shape[0]}"
    if array.dtype.kind == "f":
        if not np.all(np.isfinite(array)):
            return "action contains NaN or infinity"
        if not np.all(array == np.floor(array)):
            return "part labels must be integers"
    # Range-checked before the cast, not after: astype(np.int64) on a value outside int64
    # wraps silently, so a uint64 label of 2**64-1 would otherwise land inside [0, k).
    if np.any(array < 0) or np.any(array >= k):
        return f"part labels must lie in [0, {k})"
    return array.astype(np.int64)


def cut_nets(instance: dict[str, Any], parts: np.ndarray) -> int:
    """Count nets whose vertices do not all share a part.

    Vectorised over pins rather than looped over nets: at a few thousand nets the
    Python-level loop costs more than the whole rest of the evaluation.
    """
    pin_part = parts[instance["net_vertices"]]
    if pin_part.size == 0:
        return 0
    owner = np.repeat(np.arange(instance["num_nets"], dtype=np.int64), np.diff(instance["net_ptr"]))
    same_net = owner[1:] == owner[:-1]
    disagree = pin_part[1:] != pin_part[:-1]
    cut_flags = np.zeros(instance["num_nets"], dtype=bool)
    np.logical_or.at(cut_flags, owner[1:][same_net & disagree], True)
    return int(cut_flags.sum())


def random_floor(instance: dict[str, Any]) -> float:
    """Expected cut nets under a uniformly random (unbalanced) part assignment.

    A net of size s survives uncut only if all s of its vertices land in the same part, so
    it is cut with probability 1 - k^(1-s). Summed over the nets this is a closed-form
    constant of the instance, computed identically in the referee every round.

    Scores are reported as how far *below* this floor a partition gets. Without the shift
    almost every answer — random included — cuts nearly every net at these net sizes, every
    solver reports a number just under m, and the whole competitive range compresses into a
    few percent of the scale. The shift is affine: it reorders nothing, fewer cut nets still
    scores higher, and `cut = floor - score` recovers the raw count, which the per-task
    record keeps.
    """
    sizes = np.diff(instance["net_ptr"]).astype(np.float64)
    k = float(instance["k"])
    return float(np.sum(1.0 - np.power(k, 1.0 - sizes)))


def objective(instance: dict[str, Any], parts: np.ndarray) -> float:
    """Nets saved relative to the random-partition floor. Higher is better."""
    return random_floor(instance) - float(cut_nets(instance, parts))

def bfs_order(instance: dict[str, Any], start: int | None = None) -> np.ndarray:
    """A breadth-first vertex ordering over the hypergraph's net incidence.

    Deterministic: starts from `start` (default: the highest-degree vertex, ties broken by
    index) and expands nets and their vertices in stored order. No set iteration anywhere —
    a set's iteration order is stable within a process but is not something to stake a
    leaderboard on.
    """
    n = instance["num_vertices"]
    vertex_ptr, vertex_nets = instance["vertex_ptr"], instance["vertex_nets"]
    net_ptr, net_vertices = instance["net_ptr"], instance["net_vertices"]
    degree = np.diff(vertex_ptr)
    start = int(np.argmax(degree)) if start is None else int(start)

    seen = np.zeros(n, dtype=bool)
    order = np.empty(n, dtype=np.int64)
    filled = 0
    queue: list[int] = []
    head = 0
    next_unseen = 0

    while filled < n:
        if head >= len(queue):
            if filled == 0:
                root = start
            else:
                while next_unseen < n and seen[next_unseen]:
                    next_unseen += 1
                if next_unseen >= n:
                    break
                root = next_unseen
            if seen[root]:
                continue
            seen[root] = True
            order[filled] = root
            filled += 1
            queue.append(root)

        vertex = queue[head]
        head += 1
        for net in vertex_nets[vertex_ptr[vertex] : vertex_ptr[vertex + 1]]:
            lo, hi = net_ptr[net], net_ptr[net + 1]
            for other in net_vertices[lo:hi]:
                o = int(other)
                if not seen[o]:
                    seen[o] = True
                    order[filled] = o
                    filled += 1
                    queue.append(o)

    return order[:filled] if filled == n else np.concatenate([order[:filled], np.flatnonzero(~seen)])


def chunk_parts(instance: dict[str, Any], order: np.ndarray) -> np.ndarray:
    """Cut a vertex ordering into k equal consecutive chunks.

    Chunk boundaries are chosen so no chunk exceeds ceil(n/k), which satisfies the balance
    constraint for every epsilon the schema admits at these sizes.
    """
    n, k = instance["num_vertices"], instance["k"]
    parts = np.empty(n, dtype=np.int64)
    bounds = np.linspace(0, n, k + 1).astype(np.int64)
    for part in range(k):
        parts[order[bounds[part] : bounds[part + 1]]] = part
    return parts


def net_part_counts(instance: dict[str, Any], parts: np.ndarray) -> np.ndarray:
    """(m, k) matrix of how many of each net's pins sit in each part."""
    owner = np.repeat(np.arange(instance["num_nets"], dtype=np.int64), np.diff(instance["net_ptr"]))
    counts = np.zeros((instance["num_nets"], instance["k"]), dtype=np.int64)
    np.add.at(counts, (owner, parts[instance["net_vertices"]]), 1)
    return counts


def refine(instance: dict[str, Any], parts: np.ndarray, passes: int) -> np.ndarray:
    """Fiduccia-Mattheyses style boundary refinement, balance-respecting.

    Each pass walks the vertices sitting on a cut net and moves any whose relocation
    strictly reduces the cut count, skipping targets that would breach the balance limit.
    The (m, k) pin-count matrix is maintained incrementally; recomputing the cut after every
    candidate move would be correct and far too slow. Returns a fresh array.
    """
    parts = np.asarray(parts, dtype=np.int64).copy()
    k = instance["k"]
    counts = net_part_counts(instance, parts)
    nonzero = (counts > 0).sum(axis=1)
    sizes = np.bincount(parts, minlength=k).astype(np.int64)
    limit = instance["max_part_size"]

    vertex_ptr, vertex_nets = instance["vertex_ptr"], instance["vertex_nets"]
    net_ptr, net_vertices = instance["net_ptr"], instance["net_vertices"]

    def move_gain(vertex: int, source: int, target: int) -> int:
        gain = 0
        for net in vertex_nets[vertex_ptr[vertex] : vertex_ptr[vertex + 1]]:
            touched = nonzero[net]
            after = touched - (1 if counts[net, source] == 1 else 0) + (1 if counts[net, target] == 0 else 0)
            gain += (1 if touched > 1 else 0) - (1 if after > 1 else 0)
        return gain

    def apply_move(vertex: int, source: int, target: int) -> None:
        for net in vertex_nets[vertex_ptr[vertex] : vertex_ptr[vertex + 1]]:
            if counts[net, source] == 1:
                nonzero[net] -= 1
            counts[net, source] -= 1
            if counts[net, target] == 0:
                nonzero[net] += 1
            counts[net, target] += 1
        parts[vertex] = target
        sizes[source] -= 1
        sizes[target] += 1

    for _ in range(max(0, passes)):
        cut = np.flatnonzero(nonzero > 1)
        if cut.size == 0:
            break
        # Only a vertex on a cut net can have positive gain, so the sweep is over the
        # boundary rather than over all n vertices.
        boundary = np.unique(np.concatenate([net_vertices[net_ptr[net] : net_ptr[net + 1]] for net in cut]))

        moved = 0
        for vertex in boundary:
            v = int(vertex)
            source = int(parts[v])
            best_target, best_gain = -1, 0
            for target in range(k):
                if target == source or sizes[target] + 1 > limit:
                    continue
                gain = move_gain(v, source, target)
                if gain > best_gain:
                    best_target, best_gain = target, gain
            if best_target >= 0:
                apply_move(v, source, best_target)
                moved += 1
        if moved == 0:
            break

    return parts


def reference_parts(instance: dict[str, Any]) -> np.ndarray:
    """Breadth-first linear ordering, sliced into k chunks, then one refinement pass.

    This is the yardstick every task is scored against, not a bar to clear. It is a genuine
    classic — the ordering-then-slicing partitioner that predates the multilevel era — plus
    the single boundary sweep any serious implementation includes, because slicing an
    ordering strands every vertex near a boundary and sweeping those once is cheap and
    obvious. A reference without that sweep would be a straw man.
    """
    return refine(instance, chunk_parts(instance, bfs_order(instance)), passes=1)


def observation_for(instance: dict[str, Any]) -> dict[str, Any]:
    """What the player is given. The hypergraph and the balance contract, nothing else."""
    ptr = instance["net_ptr"]
    vertices = instance["net_vertices"]
    return {
        "num_vertices": instance["num_vertices"],
        "k": instance["k"],
        "max_part_size": instance["max_part_size"],
        "nets": [vertices[ptr[i] : ptr[i + 1]].tolist() for i in range(instance["num_nets"])],
    }


def write_record(index: int, record: dict[str, Any]) -> None:
    """Persist one task's record. Best-effort: a failed write never changes a score."""
    try:
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        (HISTORY_DIR / f"task-{index:04d}.json").write_text(json.dumps(record, indent=2))
    except Exception as exc:  # noqa: BLE001
        print(f"record write failed for task {index}: {exc}", file=sys.stderr)


CONDITION_KEYS = ("n", "k", "nets_per_vertex", "net_size_max", "locality", "groups", "epsilon")


class HypergraphKwayReferee(Referee):
    def play_game(self, ctx: RefereeContext, players: list[PlayerClient]) -> GameResult:
        started = time.monotonic()
        config = ctx.config or {}
        tasks = config.get("tasks", [])
        player = players[0]

        ratios: list[float] = []
        summary: list[dict[str, Any]] = []
        solved = 0

        for index, task in enumerate(tasks):
            conditions = {key: task[key] for key in CONDITION_KEYS}
            instance = build_instance(ctx.seed, index, conditions)
            floor = random_floor(instance)
            reference_cut = cut_nets(instance, reference_parts(instance))
            reference = floor - float(reference_cut)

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

            outcome = normalise_parts(instance, action) if not fault else fault
            value = -1
            if isinstance(outcome, str):
                reason, ratio = (fault or outcome), 0.0
            else:
                sizes = np.bincount(outcome, minlength=instance["k"])
                worst = int(sizes.max())
                if worst > instance["max_part_size"]:
                    heaviest = int(np.argmax(sizes))
                    reason = (
                        f"part {heaviest} holds {worst} vertices, over the balance limit of "
                        f"{instance['max_part_size']}"
                    )
                    ratio = 0.0
                else:
                    reason = "scored"
                    value = cut_nets(instance, outcome)
                    submitted = floor - float(value)
                    # Ratio to the reference, clamped above so one task cannot carry the
                    # mean and floored at zero so a partition worse than a random one
                    # cannot go negative and drag the mean below what a non-answer would
                    # score. Every task is required: a rejected task contributes 0.0 rather
                    # than dropping out of the denominator.
                    ratio = max(0.0, min(RATIO_CLAMP, submitted / reference)) if reference > 0 else 0.0
                    solved += 1

            ratios.append(ratio)
            row = {
                "format": RECORD_FORMAT,
                "task": task.get("task_name", f"task-{index}"),
                "conditions": conditions,
                "terminal_reason": reason,
                "nets": instance["num_nets"],
                "max_part_size": instance["max_part_size"],
                "random_floor": floor,
                "reference_cut": reference_cut,
                "reference_value": reference,
                "submitted_cut": value,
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
    HypergraphKwayReferee().run()
