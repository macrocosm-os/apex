"""keller_d6_s4 gym_v1 REFEREE (the scorer sandbox, run by convention at /app/referee.py).

Holds everything the submission must not see: the adjacency check, the reference solver
and the clique it finds. Drives the player over the per-job network and writes
/data/result.json plus one record per task.

The task: find the largest clique you can in the Keller graph G(6, 4). Its
vertices are the tuples in {0, ..., 4-1}^6; two are adjacent when they differ in
at least two coordinates AND some coordinate differs by exactly 2. Higher is
better, so the score is the submitted clique size over the reference clique size.

Verification is exact and re-derived from the submitted vertices' own coordinates — not a
lookup into the adjacency table the reference solver used. The point of the check is that
the claimed set really is a clique of the graph, so it is worth deriving twice.
"""

from __future__ import annotations

import functools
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
RECORD_FORMAT = "keller_d6_s4/1"

#: The one graph this competition is about.
DIM = 6
SYMBOLS = 4

#: Per-task wall clock the player gets to answer. A boundary, not a quantity: nothing in
#: raw_score is measured in wall-clock time.
DEADLINE_MS = 2000

#: How many evenly spaced starting vertices the shipped baseline greedily expands from.
BASELINE_STARTS = 64

#: Hard caps on the reference solver, as iteration counts rather than wall clocks, so its
#: result is a fixed number per round rather than a function of machine load. An
#: unbounded reference solver is the standard way an audit run hangs.
REFERENCE_RESTARTS = 60
REFERENCE_PLATEAU_STEPS = 2500
REFERENCE_TOP_K = 3

#: The reference solver's RNG seed is a constant, not the round seed. The instance is the
#: same every round, so drawing the reference's randomness from the round seed would add
#: variance to the denominator without adding information, and would make the same
#: submission score differently from round to round for reasons it cannot see.
REFERENCE_SEED = 11


def task_nonce(seed: int, index: int) -> int:
    """A per-task 63-bit nonce derived from the platform-injected round seed.

    The graph is fixed and public, so this is the only thing that varies from task to
    task: a legitimate, round-specific source of randomness for a submission that
    restarts a search. Nothing about the reference clique can be recovered from it.
    """
    payload = f"keller_d6_s4-v1|{seed}|{index}|nonce".encode()
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "little") & ((1 << 63) - 1)


def _bitset_members(mask: np.ndarray, num_vertices: int) -> np.ndarray:
    """Indices of the set bits in one packed row."""
    bits = np.unpackbits(mask.view(np.uint8), bitorder="little")
    return np.flatnonzero(bits[:num_vertices])


def _popcounts(rows: np.ndarray) -> np.ndarray:
    """Population count of each packed row."""
    return np.bitwise_count(rows).sum(axis=1)


@functools.lru_cache(maxsize=1)
def build_instance(dim: int, symbols: int) -> dict[str, Any]:
    """Build G(dim, symbols) as coordinates plus a packed adjacency bitset.

    A pure function of (dim, symbols) with no randomness in it: the Keller graph is a
    fixed mathematical object, so every task in a round is the same graph. That is why
    this is a record chase rather than a sample from a distribution — see HANDOFF.md
    section 4. Built once per round and cached.
    """
    half = symbols // 2
    num_vertices = symbols**dim

    index = np.arange(num_vertices, dtype=np.int64)
    vertices = np.empty((num_vertices, dim), dtype=np.int8)
    rest = index.copy()
    for axis in range(dim - 1, -1, -1):
        vertices[:, axis] = (rest % symbols).astype(np.int8)
        rest //= symbols

    words = (num_vertices + 63) // 64
    adjacency = np.zeros((num_vertices, words), dtype=np.uint64)
    wide = vertices.astype(np.int16)
    # Blocked so the dense (block, V) temporaries stay inside the sandbox's memory limit.
    block = max(1, 2_000_000 // max(num_vertices, 1))
    for lo in range(0, num_vertices, block):
        hi = min(lo + block, num_vertices)
        differing = np.zeros((hi - lo, num_vertices), dtype=np.int8)
        has_half = np.zeros((hi - lo, num_vertices), dtype=bool)
        for axis in range(dim):
            column = wide[lo:hi, axis][:, None]
            delta = np.abs(column - wide[None, :, axis])
            differing += (delta != 0).astype(np.int8)
            has_half |= delta == half
        adjacent = (differing >= 2) & has_half
        packed = np.packbits(adjacent, axis=1, bitorder="little")
        if packed.shape[1] % 8:
            packed = np.pad(packed, ((0, 0), (0, 8 - packed.shape[1] % 8)))
        adjacency[lo:hi] = packed.view(np.uint64)

    return {
        "dim": dim,
        "symbols": symbols,
        "half": half,
        "vertices": vertices,
        "adjacency": adjacency,
        "num_vertices": num_vertices,
        "degree": int(_popcounts(adjacency[:1])[0]),
    }


def normalise_vertex_set(instance: dict[str, Any], action: Any) -> np.ndarray | str:
    """Turn a player response into sorted unique vertex indices, or a rejection reason.

    Accepts a list of vertex indices or a 0/1 indicator vector of length V. Everything
    else is a reason string — never an exception, however hostile the input.
    """
    num_vertices = instance["num_vertices"]
    if action is None:
        return "no action returned"
    if isinstance(action, (str, bytes, int, float, bool)):
        return f"action must be a sequence, got {type(action).__name__}"
    try:
        array = np.asarray(action)
    except Exception:  # noqa: BLE001 - attacker-controlled input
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
    if array.size == num_vertices and np.all(np.isin(unique, (0, 1))):
        indices = np.flatnonzero(array.astype(np.int64)).astype(np.int64)
    else:
        if not np.all(array == np.floor(array)):
            return "vertex list must contain whole numbers"
        # Range-check BEFORE astype: a uint64 near its maximum wraps silently into a
        # valid-looking int64 index, so checking afterwards would admit it.
        if array.min() < 0 or array.max() >= num_vertices:
            return f"vertex index outside [0, {num_vertices})"
        indices = np.sort(array.astype(np.int64))
        if indices.size != np.unique(indices).size:
            return "vertex list contains duplicates"

    # A clique can never exceed one more than the degree, and this graph is regular.
    # Checking it here keeps a submission from forcing a quadratic pairwise test over the
    # whole vertex set.
    if indices.size > instance["degree"] + 1:
        return (
            f"{indices.size} vertices cannot be a clique in a "
            f"{instance['degree']}-regular graph"
        )
    return indices


def clique_fault(instance: dict[str, Any], chosen: np.ndarray) -> str:
    """Empty string if the vertices are pairwise adjacent, else the reason they are not.

    Re-derived from the vertices' coordinates rather than looked up in the adjacency
    table, and blocked so the (k, k, d) temporary stays bounded even for a large claim.
    """
    if chosen.size < 2:
        return ""
    coords = instance["vertices"][chosen].astype(np.int16)
    size = int(chosen.size)
    half = instance["half"]
    rows = max(1, 4_000_000 // max(size * instance["dim"], 1))
    for lo in range(0, size, rows):
        hi = min(lo + rows, size)
        delta = np.abs(coords[lo:hi, None, :] - coords[None, :, :])
        differing = (delta != 0).sum(axis=2)
        has_half = (delta == half).any(axis=2)
        adjacent = (differing >= 2) & has_half
        adjacent[np.arange(hi - lo), np.arange(lo, hi)] = True
        if not adjacent.all():
            i, j = np.argwhere(~adjacent)[0]
            u, v = int(chosen[lo + i]), int(chosen[j])
            return (
                f"vertices {u} and {v} are not adjacent: they must differ in at least "
                f"two coordinates and differ by exactly {half} in at least one"
            )
    return ""


def observation_for(instance: dict[str, Any], nonce: int, restart: int) -> dict[str, Any]:
    """What the player is given: the graph's parameters, and a nonce.

    The adjacency table is not shipped — it is 4096 or 7776 rows wide and the submission
    can build it from the published rule in a dozen lines, which the baseline does. No
    reference clique and no reference size reaches the player.
    """
    return {
        "dim": instance["dim"],
        "symbols": instance["symbols"],
        "num_vertices": instance["num_vertices"],
        "degree": instance["degree"],
        "restart": restart,
        "nonce": nonce,
    }


# --------------------------------------------------------------------------------------
# Baseline and reference solvers. Referee-only; the baseline is ALSO shipped to miners as
# player/submission.py, the reference solver is not.
# --------------------------------------------------------------------------------------


def _greedy_from(instance: dict[str, Any], start: int) -> list[int]:
    """Extend a clique from one vertex, always taking the best-connected candidate."""
    adjacency = instance["adjacency"]
    clique = [int(start)]
    candidates = adjacency[start].copy()
    while True:
        members = _bitset_members(candidates, instance["num_vertices"])
        if members.size == 0:
            return clique
        scores = _popcounts(adjacency[members] & candidates)
        best = int(members[int(np.argmax(scores))])
        clique.append(best)
        candidates &= adjacency[best]


def greedy_baseline(instance: dict[str, Any]) -> np.ndarray:
    """Greedy clique construction from BASELINE_STARTS evenly spaced vertices.

    A real algorithm, not a straw man: repeated greedy with a best-connected candidate
    rule is the standard construction heuristic for maximum clique, and it is what anyone
    would reach for first. What it cannot do is back out of a bad early choice, and that
    is the entire gap a submission has to exploit.
    """
    num_vertices = instance["num_vertices"]
    stride = max(1, num_vertices // BASELINE_STARTS)
    best: list[int] = []
    for start in range(0, num_vertices, stride):
        clique = _greedy_from(instance, start)
        if len(clique) > len(best):
            best = clique
    return np.array(sorted(best), dtype=np.int64)


def _randomised_greedy(instance: dict[str, Any], start: int, rng) -> list[int]:
    """Greedy, but choosing uniformly among the REFERENCE_TOP_K best candidates."""
    adjacency = instance["adjacency"]
    clique = [int(start)]
    candidates = adjacency[start].copy()
    while True:
        members = _bitset_members(candidates, instance["num_vertices"])
        if members.size == 0:
            return clique
        scores = _popcounts(adjacency[members] & candidates)
        k = min(REFERENCE_TOP_K, members.size)
        top = np.argpartition(-scores, k - 1)[:k]
        pick = int(members[top[int(rng.integers(k))]])
        clique.append(pick)
        candidates &= adjacency[pick]


def _plateau_search(instance: dict[str, Any], clique: list[int], rng, steps: int) -> list[int]:
    """Grow when you can, drop a vertex when you cannot.

    The move the baseline cannot make. When the candidate set empties, the search removes
    one or two vertices at random and carries on rather than restarting, so it can walk
    sideways across equally sized cliques and leave a basin greedy fell into.
    """
    adjacency = instance["adjacency"]
    words = adjacency.shape[1]
    full = np.full(words, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)

    def candidate_mask(members: list[int]) -> np.ndarray:
        mask = full.copy()
        for vertex in members:
            mask &= adjacency[vertex]
        return mask

    current = list(clique)
    best = list(current)
    candidates = candidate_mask(current)
    for _ in range(steps):
        members = _bitset_members(candidates, instance["num_vertices"])
        if members.size:
            scores = _popcounts(adjacency[members] & candidates)
            k = min(REFERENCE_TOP_K, members.size)
            top = np.argpartition(-scores, k - 1)[:k]
            pick = int(members[top[int(rng.integers(k))]])
            current.append(pick)
            candidates &= adjacency[pick]
            if len(current) > len(best):
                best = list(current)
            continue
        if not current:
            break
        drop = {int(x) for x in rng.integers(len(current), size=min(2, len(current)))}
        for position in sorted(drop, reverse=True):
            current.pop(position)
        candidates = candidate_mask(current)
    return best


def reference_clique(instance: dict[str, Any]) -> np.ndarray:
    """Reference solver: randomised greedy plus plateau search.

    Not shipped to miners. Its job is to be the denominator: a competent local search, so
    that a ratio of 1.000 means "as good as a solver that can undo a choice" rather than
    "better than a straw man". Verified by this referee's own clique check before use, so
    the denominator is a certificate and not a claim.

    Every bound is an iteration count, never a wall clock. Run once per round and cached.
    """
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(REFERENCE_SEED)))
    best = [int(x) for x in greedy_baseline(instance)]
    for _ in range(REFERENCE_RESTARTS):
        start = int(rng.integers(instance["num_vertices"]))
        found = _plateau_search(
            instance, _randomised_greedy(instance, start, rng), rng, REFERENCE_PLATEAU_STEPS
        )
        if len(found) > len(best):
            best = found
    candidate = np.array(sorted(best), dtype=np.int64)
    if clique_fault(instance, candidate):  # pragma: no cover - belt and braces
        return greedy_baseline(instance)
    return candidate


@functools.lru_cache(maxsize=1)
def round_setup() -> tuple[dict[str, Any], int]:
    """The graph and the reference clique size, built once per process.

    Every task in a round is a restart against the same graph, so this is pure setup
    rather than per-task work; caching it also means a referee that is driven twice in
    one process cannot disagree with itself.
    """
    instance = build_instance(DIM, SYMBOLS)
    return instance, int(reference_clique(instance).size)


def write_record(index: int, record: dict[str, Any]) -> None:
    """Persist one task's record. Best-effort: a failed write never changes a score."""
    try:
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        (HISTORY_DIR / f"task-{index:04d}.json").write_text(json.dumps(record, indent=2))
    except Exception as exc:  # noqa: BLE001
        print(f"record write failed for task {index}: {exc}", file=sys.stderr)


class KellerGraphReferee(Referee):
    def play_game(self, ctx: RefereeContext, players: list[PlayerClient]) -> GameResult:
        started = time.monotonic()
        config = ctx.config or {}
        tasks = config.get("tasks", [])
        player = players[0]

        # One graph, one reference, built once — see HANDOFF.md section 4.
        instance, reference_size = round_setup()

        ratios: list[float] = []
        summary: list[dict[str, Any]] = []
        solved = 0

        for index, task in enumerate(tasks):
            conditions = {k: task[k] for k in ("dim", "symbols", "restart") if k in task}
            nonce = task_nonce(ctx.seed, index)

            try:
                action = player.act(
                    observation=observation_for(instance, nonce, int(task.get("restart", index))),
                    deadline_ms=DEADLINE_MS,
                )
                fault = ""
            except PlayerError as exc:
                action, fault = None, f"player fault: {exc}"
            except Exception as exc:  # noqa: BLE001
                # Any transport failure resolves to a scored zero for this task. An
                # exception escaping here would be a referee failure charged to the
                # competition rather than to the submission.
                action, fault = None, f"player fault: {type(exc).__name__}"

            outcome = normalise_vertex_set(instance, action) if not fault else fault
            if isinstance(outcome, str):
                reason, size, ratio = (fault or outcome), 0, 0.0
            else:
                bad = clique_fault(instance, outcome)
                if bad:
                    reason, size, ratio = bad, 0, 0.0
                else:
                    size = int(outcome.size)
                    reason = "scored"
                    # Higher is better, so the ratio is submitted/reference. Bounded
                    # above so one task cannot carry the mean; every task is required,
                    # and a rejected task contributes 0.0 rather than leaving the
                    # denominator.
                    ratio = min(5.0, size / reference_size) if reference_size > 0 else 0.0
                    # An empty set is a clique, so it is feasible — but it earns nothing,
                    # and counting it as "scored" would make the metadata read as though
                    # a submission that returns nothing had answered 200 tasks.
                    solved += 1 if ratio > 0 else 0

            ratios.append(ratio)
            row = {
                "format": RECORD_FORMAT,
                "task": task.get("task_name", f"task-{index}"),
                "conditions": conditions,
                "terminal_reason": reason,
                "reference_clique_size": reference_size,
                "submitted_clique_size": size,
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
                "graph": f"G({DIM}, {SYMBOLS})",
                "tasks": len(tasks),
                "scored": solved,
                "reference_clique_size": reference_size,
                "best_submitted_clique_size": max(
                    (r["submitted_clique_size"] for r in summary), default=0
                ),
                "mean_ratio_to_reference": raw,
                "per_task": summary,
                "eval_time_in_seconds": time.monotonic() - started,
            },
        )


if __name__ == "__main__":
    KellerGraphReferee().run()
