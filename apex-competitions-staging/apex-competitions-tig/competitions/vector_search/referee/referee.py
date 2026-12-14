"""vector_search gym_v1 REFEREE (the scorer sandbox, run by convention at /app/referee.py).

Holds everything the submission must not see: instance generation, the reference probing
rule and the scoring rule. Drives the player over the per-job network and writes
/data/result.json plus one record per task.

The task: approximate nearest neighbour search over 256-bit codes under Hamming distance.
Each instance ships a coarse index — the base codes sorted by an LSH signature and cut into
equal-sized contiguous cells.

**A submission returns a probe plan, not a list of neighbours.** For each query it names
exactly `nprobe` distinct cells; the referee scans those cells itself and keeps the `k`
nearest codes it finds there. Every cell is the same size, so every submission examines
exactly the same number of candidates as every other and as the reference. The only thing
left to win on is which cells you choose.

Scoring is the mean Hamming distance of the neighbours the plan finds, lower is better,
reported relative to the reference plan's mean. It is deliberately not recall against a
stored ground truth: a stored ground truth is an answer sitting on the instance, and in the
legacy in-process form a submission could read it. Mean returned distance is the quantity
recall is a proxy for, it is minimised exactly by the true nearest neighbours, and it is
computed referee-side from a scan the submission does not perform.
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
RECORD_FORMAT = "vector_search/1"

#: 256-bit codes, held as four uint64 words.
CODE_WORDS = 4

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
    keep the cluster centres stable when the query sampling changes.
    """
    payload = f"apex-vector-search-v1|{seed}|{index}|{label}".encode()
    digest = hashlib.blake2b(payload, digest_size=32).digest()
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(int.from_bytes(digest, "little"))))


def _words(rng: np.random.Generator, shape) -> np.ndarray:
    return rng.integers(0, 1 << 63, size=shape, dtype=np.int64).view(np.uint64)


def hamming(codes: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Hamming distance from every row of `codes` to one `query` code."""
    return np.bitwise_count(codes ^ query).sum(axis=1).astype(np.int64)


def projections(instance: dict[str, Any], codes: np.ndarray) -> np.ndarray:
    """Signed LSH projections of each code: (len(codes), hash_bits) int64.

    Projection j counts the set bits a code has inside hash_plus[j] minus those inside
    hash_minus[j]. The sign gives the signature bit; the magnitude is how confident that
    bit is, which is what query-directed probing uses.
    """
    plus, minus = instance["hash_plus"], instance["hash_minus"]
    bits = plus.shape[0]
    result = np.empty((codes.shape[0], bits), dtype=np.int64)
    for j in range(bits):
        positive = np.bitwise_count(codes & plus[j]).sum(axis=1)
        negative = np.bitwise_count(codes & minus[j]).sum(axis=1)
        result[:, j] = positive.astype(np.int64) - negative.astype(np.int64)
    return result


def signatures(projected: np.ndarray) -> np.ndarray:
    """Pack projection signs into an integer signature per row."""
    weights = (1 << np.arange(projected.shape[1])).astype(np.int64)
    return ((projected > 0).astype(np.int64) * weights).sum(axis=1)


def build_instance(seed: int, index: int, conditions: dict[str, Any]) -> dict[str, Any]:
    """Plant clusters of related codes, then index them with a mismatched LSH hash.

    Two decisions worth stating, both load-bearing:

    * **Uniformly random codes are the degenerate case.** In 256-bit Hamming space random
      codes concentrate hard around distance 128, no query has meaningfully near
      neighbours, every index returns the same noise and there is nothing to compete over.
      So codes are drawn in clusters: a cluster centre plus sparse flips inside a
      per-cluster mask, with cluster radii spanning a wide range.
    * **The index must not be the generative clustering.** When the cells *are* the planted
      clusters, one probe finds everything, more probes change nothing, and the competition
      is dead. The index is an independent LSH signature, so a cluster straddles many cells.
    """
    n = int(conditions["n"])
    num_queries = int(conditions["queries"])
    cell_size = int(conditions["cell_size"])
    hash_bits = int(conditions["hash_bits"])
    clusters = int(conditions["clusters"])
    query_noise = int(conditions["query_noise"])

    centre_rng = _task_rng(seed, index, "centres")
    code_rng = _task_rng(seed, index, "codes")
    hash_rng = _task_rng(seed, index, "hash")
    query_rng = _task_rng(seed, index, "queries")

    # Cluster centres in groups around a shared parent, so some clusters are genuinely
    # close to one another and their members interleave.
    group = 8
    parents = _words(centre_rng, (-(-clusters // group), CODE_WORDS))
    centre_noise = (
        _words(centre_rng, (clusters, CODE_WORDS))
        & _words(centre_rng, (clusters, CODE_WORDS))
        & _words(centre_rng, (clusters, CODE_WORDS))
    )
    centres = np.repeat(parents, group, axis=0)[:clusters] ^ centre_noise

    # Per-cluster flip masks at three densities, so cluster radii span a wide range:
    # ANDing j independent uniform words leaves each bit set with probability 2^-j.
    pool = [_words(centre_rng, (clusters, CODE_WORDS))]
    for _ in range(4):
        pool.append(pool[-1] & _words(centre_rng, (clusters, CODE_WORDS)))
    level = centre_rng.integers(0, 3, size=clusters)
    masks = np.empty((clusters, CODE_WORDS), dtype=np.uint64)
    for slot, depth in enumerate((1, 2, 4)):
        masks[level == slot] = pool[depth][level == slot]

    per_cluster = n // clusters
    assignment = np.repeat(np.arange(clusters), per_cluster)
    total = assignment.shape[0]
    codes = centres[assignment] ^ (_words(code_rng, (total, CODE_WORDS)) & masks[assignment])

    # The LSH hash: each bit is the sign of (bits inside a plus-mask) minus (bits inside a
    # disjoint minus-mask). Integral, and computed with popcounts alone.
    plus = _words(hash_rng, (hash_bits, CODE_WORDS)) & _words(hash_rng, (hash_bits, CODE_WORDS))
    minus = (
        _words(hash_rng, (hash_bits, CODE_WORDS))
        & _words(hash_rng, (hash_bits, CODE_WORDS))
        & ~plus
    )

    shell = {"hash_plus": plus, "hash_minus": minus}
    signature_values = signatures(projections(shell, codes))
    order = np.argsort(signature_values, kind="stable")
    codes = codes[order]
    signature_values = signature_values[order]

    # Equal-sized contiguous cells cut out of the signature ordering. Balanced by
    # construction, which matters: with ragged cells a probing rule can look better merely
    # by landing in bigger cells, and the comparison stops being equal-cost.
    num_cells = total // cell_size
    cell_first_signature = signature_values[: num_cells * cell_size : cell_size].copy()

    # Queries are near-duplicates of base codes, so each really does have close neighbours;
    # the noise depth sets how close.
    picked = query_rng.integers(0, total, size=num_queries)
    noise = _words(query_rng, (num_queries, CODE_WORDS))
    for _ in range(query_noise - 1):
        noise &= _words(query_rng, (num_queries, CODE_WORDS))
    queries = codes[picked] ^ noise

    return {
        "codes": codes,
        "queries": queries,
        "hash_plus": plus,
        "hash_minus": minus,
        "cell_first_signature": cell_first_signature,
        "cell_size": cell_size,
        "k": int(conditions["k"]),
        "nprobe": int(conditions["nprobe"]),
        "n": total,
        "num_queries": num_queries,
        "num_cells": num_cells,
        "hash_bits": hash_bits,
    }


def cells_for_signatures(instance: dict[str, Any], signature_values) -> list[int]:
    """Map signatures to the cells that contain them."""
    located = np.searchsorted(instance["cell_first_signature"], signature_values, side="right") - 1
    limit = instance["num_cells"] - 1
    return sorted({min(limit, max(0, int(cell))) for cell in np.atleast_1d(located)})


def pad_to_nprobe(instance: dict[str, Any], cells: list[int]) -> list[int]:
    """Make a cell list exactly `nprobe` distinct ids.

    Flipping different signature bits can land in the same cell, so a probing rule can name
    fewer distinct cells than it has probes. Padding with neighbours of the cells already
    chosen keeps every plan the same size, which is what makes two submissions comparable.
    """
    nprobe = instance["nprobe"]
    chosen = list(dict.fromkeys(int(c) for c in cells))[:nprobe]
    seen = set(chosen)
    offset = 1
    while len(chosen) < nprobe:
        base = chosen[(len(chosen) - 1) % max(1, len(chosen))] if chosen else 0
        for candidate in (base + offset, base - offset):
            if 0 <= candidate < instance["num_cells"] and candidate not in seen:
                chosen.append(candidate)
                seen.add(candidate)
                if len(chosen) == nprobe:
                    break
        offset += 1
        if offset > instance["num_cells"]:
            break
    return chosen


def plan_from_order_keys(instance: dict[str, Any], order_keys: np.ndarray) -> np.ndarray:
    """Turn a per-query bit-flip ordering into a probe plan. Shape (num_queries, nprobe)."""
    signature_values = signatures(projections(instance, instance["queries"]))
    plan = np.empty((instance["num_queries"], instance["nprobe"]), dtype=np.int64)
    for index in range(instance["num_queries"]):
        order = np.argsort(order_keys[index], kind="stable")[: instance["nprobe"] - 1]
        signature = int(signature_values[index])
        wanted = [signature] + [signature ^ (1 << int(bit)) for bit in order]
        plan[index] = pad_to_nprobe(instance, cells_for_signatures(instance, np.array(wanted, dtype=np.int64)))
    return plan


def reference_plan(instance: dict[str, Any]) -> np.ndarray:
    """Query-directed multi-probe LSH: flip the least confident hash bits first.

    This is the yardstick every task is scored against, not a bar to clear. A signature bit
    whose projection is close to zero is the one most likely to have come out the other way
    for a true neighbour, so flipping it reaches the cell most likely to hold one — the
    central idea of Lv et al.'s multi-probe LSH. A reference that probed in a fixed bit
    order would be a straw man: it ignores the query entirely.
    """
    return plan_from_order_keys(instance, np.abs(projections(instance, instance["queries"])))


def mean_distance(instance: dict[str, Any], plan: np.ndarray) -> float:
    """Scan the planned cells and return the mean Hamming distance of what is found.

    **The referee does the scanning**, which is the mechanism, not an implementation
    detail. Every plan names exactly `nprobe` distinct cells and every cell holds
    `cell_size` codes, so every submission is charged the same candidate budget and the
    only difference between two scores is which cells were named.
    """
    size = instance["cell_size"]
    codes = instance["codes"]
    k = instance["k"]
    n = instance["n"]
    total = 0.0
    for index in range(instance["num_queries"]):
        pieces = [np.arange(c * size, min((c + 1) * size, n)) for c in plan[index].tolist()]
        candidates = np.concatenate(pieces) if len(pieces) > 1 else pieces[0]
        distances = hamming(codes[candidates], instance["queries"][index])
        if distances.size <= k:
            total += float(distances.sum()) + float(distances.max(initial=0)) * (k - distances.size)
            continue
        nearest = np.argpartition(distances, k - 1)[:k]
        total += float(distances[nearest].sum())
    return total / (instance["num_queries"] * k)


def normalise_plan(instance: dict[str, Any], action: Any) -> np.ndarray | str:
    """Turn a player response into a (num_queries, nprobe) plan, or a rejection reason.

    Every response is attacker-controlled input. Anything malformed resolves to a reason
    string the caller turns into a deliberate zero — never an exception, never a default
    that carries credit.
    """
    shape = (instance["num_queries"], instance["nprobe"])
    if action is None:
        return "no action returned"
    if isinstance(action, (str, bytes, bytearray, int, float, bool, complex)):
        return f"action must be a {shape} array of cell ids, got {type(action).__name__}"
    if isinstance(action, dict):
        return "action must be an array of cell ids, got dict"

    try:
        array = np.asarray(action)
    except Exception:  # noqa: BLE001 - ragged input raises from numpy itself
        return "action could not be read as an array"

    if array.dtype == object:
        return "action has object dtype; expected numeric cell ids"
    # dtype.kind, not issubdtype(..., np.number): timedelta64 subclasses signedinteger,
    # passes that test, then raises on the integrality check below.
    if array.dtype.kind not in "biuf":
        return f"action must be numeric, got dtype {array.dtype}"
    if array.ndim != 2 or array.shape != shape:
        return f"action must have shape {shape}, got shape {array.shape}"
    if array.dtype.kind == "f" and not np.all(np.isfinite(array)):
        return "action contains NaN or infinity"
    if not np.all(array == np.floor(array)):
        return "cell ids must be integers"
    # Range-checked before the cast: a uint64 near its maximum wraps into range.
    if array.min() < 0 or array.max() >= instance["num_cells"]:
        return f"cell ids must lie in [0, {instance['num_cells']})"
    ids = array.astype(np.int64)
    # Distinctness is the budget. A plan that names the same cell twice scans fewer
    # candidates than everyone else — harmless to its own score, but it breaks the
    # equal-cost comparison the format exists to guarantee, so it is rejected.
    ordered = np.sort(ids, axis=1)
    if np.any(ordered[:, 1:] == ordered[:, :-1]):
        return f"each row must name {instance['nprobe']} distinct cells"
    return ids


def observation_for(instance: dict[str, Any]) -> dict[str, Any]:
    """What the player is given: the codes, the queries and the index. No answers.

    The codes and queries are sent as signed 64-bit words because JSON has no unsigned
    integer type; the player image reinterprets them. Nothing derived from a scan, and
    nothing about the round beyond this instance, crosses this boundary.
    """
    return {
        "codes": instance["codes"].view(np.int64).tolist(),
        "queries": instance["queries"].view(np.int64).tolist(),
        "hash_plus": instance["hash_plus"].view(np.int64).tolist(),
        "hash_minus": instance["hash_minus"].view(np.int64).tolist(),
        "cell_first_signature": instance["cell_first_signature"].tolist(),
        "cell_size": instance["cell_size"],
        "num_cells": instance["num_cells"],
        "k": instance["k"],
        "nprobe": instance["nprobe"],
    }


def write_record(index: int, record: dict[str, Any]) -> None:
    """Persist one task's record. Best-effort: a failed write never changes a score."""
    try:
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        (HISTORY_DIR / f"task-{index:04d}.json").write_text(json.dumps(record, indent=2))
    except Exception as exc:  # noqa: BLE001
        print(f"record write failed for task {index}: {exc}", file=sys.stderr)


CONDITION_KEYS = ("n", "queries", "cell_size", "hash_bits", "k", "nprobe", "query_noise", "clusters")


class VectorSearchReferee(Referee):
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
            reference = mean_distance(instance, reference_plan(instance))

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

            outcome = normalise_plan(instance, action) if not fault else fault
            value = -1.0
            if isinstance(outcome, str):
                reason, ratio = (fault or outcome), 0.0
            else:
                reason = "scored"
                value = mean_distance(instance, outcome)
                # Lower mean distance is better, so the ratio is reference over submission.
                # Clamped above so one task cannot carry the mean. Every task is required:
                # a rejected task contributes 0.0 rather than dropping out of the
                # denominator.
                ratio = min(RATIO_CLAMP, reference / value) if value > 0 else RATIO_CLAMP
                solved += 1

            ratios.append(ratio)
            row = {
                "format": RECORD_FORMAT,
                "task": task.get("task_name", f"task-{index}"),
                "conditions": conditions,
                "terminal_reason": reason,
                "cells": instance["num_cells"],
                "reference_mean_distance": reference,
                "submitted_mean_distance": value,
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
    VectorSearchReferee().run()
