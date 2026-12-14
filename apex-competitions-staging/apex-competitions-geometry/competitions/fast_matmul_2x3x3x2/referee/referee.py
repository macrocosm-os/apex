"""fast_matmul_2x3x3x2 gym_v1 REFEREE (the scorer sandbox, run by convention at /app/referee.py).

Holds everything the submission must not see: the matrix multiplication tensor, the
exact verifier and the reference decomposition. Drives the player over the per-job
network and writes /data/result.json plus one record per task.

The task: find a rank decomposition of the 2x3-by-3x2 matrix
multiplication tensor with as few rank-1 terms as possible. Each term is one scalar
multiplication; additions are free in this model. Schoolbook uses 12.

Verification is exact integer arithmetic on the reconstructed tensor — never a
floating-point comparison with a tolerance. A near-miss decomposition is not a slower
algorithm, it is a wrong one, and a tolerance would admit schemes that compute something
other than the matrix product.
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
RECORD_FORMAT = "fast_matmul_2x3x3x2/1"

#: The shape this competition is about. One shape per competition: the three shapes are
#: genuinely different tensors with different known ranks, not three sizes of one problem.
SHAPE = (2, 3, 2)

#: Per-task wall clock the player gets to answer. A boundary, not a quantity: it decides
#: whether a response counted at all, never how much it was worth. Nothing in raw_score
#: is measured in wall-clock time, so a throttled host changes nothing about the result.
DEADLINE_MS = 2000

#: Largest number of rank-1 terms a submission may contain. Four times schoolbook is
#: already absurd as an algorithm; the cap exists so a hostile submission cannot make the
#: referee allocate an enormous tensor during reconstruction.
MAX_RANK_FACTOR = 4

#: Largest absolute value allowed in a factor entry. Known schemes use entries in
#: {-1, 0, 1}; the slack is for search methods that pass through larger coefficients.
MAX_COEFF = 64


def task_nonce(seed: int, index: int) -> int:
    """A per-task 63-bit nonce derived from the platform-injected round seed.

    The problem instance is fixed and public, so this is the only thing that varies from
    task to task: it is a legitimate, round-specific source of randomness for a
    submission that restarts a search, and nothing about the instance can be recovered
    from it.
    """
    payload = f"fast_matmul_2x3x3x2-v1|{seed}|{index}|nonce".encode()
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "little") & ((1 << 63) - 1)


def matmul_tensor(a: int, b: int, c: int) -> np.ndarray:
    """The matrix multiplication tensor for `(a, b, c)`, row-major vectorisation."""
    tensor = np.zeros((a * b, b * c, a * c), dtype=np.int64)
    for i in range(a):
        for j in range(b):
            for k in range(c):
                tensor[i * b + j, j * c + k, i * c + k] = 1
    return tensor


def build_instance(conditions: dict[str, Any]) -> dict[str, Any]:
    """Build the (single) instance this competition scores against.

    It is a pure function of the shape and carries no randomness: the matrix
    multiplication tensor is a fixed mathematical object. Every task in a round is the
    same object, which is why this is a record chase rather than a sample from a
    distribution — see HANDOFF.md section 4.
    """
    a, b, c = int(conditions["a"]), int(conditions["b"]), int(conditions["c"])
    return {
        "a": a,
        "b": b,
        "c": c,
        "tensor": matmul_tensor(a, b, c),
        "naive_rank": a * b * c,
        "factor_length": a * b + b * c + a * c,
    }


def normalise_factors(instance: dict[str, Any], action: Any) -> np.ndarray | str:
    """Turn a player response into an `(R, factor_length)` int64 array, or a reason.

    Every response is attacker-controlled input. Anything malformed resolves to a reason
    string the caller turns into a deliberate zero — never an exception, never a default
    that carries credit.
    """
    length = instance["factor_length"]
    if action is None:
        return "no action returned"
    if isinstance(action, (str, bytes, int, float, bool)):
        return f"action must be a 2-D array, got {type(action).__name__}"
    try:
        array = np.asarray(action)
    except Exception:  # noqa: BLE001 - attacker-controlled input
        return "action could not be read as an array"

    # dtype.kind, not issubdtype(..., np.number): timedelta64 subclasses signedinteger,
    # passes that test, then raises on np.floor below. "biuf" is bool/int/uint/float.
    if array.dtype.kind not in "biuf":
        return f"action must be numeric, got dtype {array.dtype}"
    if array.ndim != 2:
        return f"action must be 2-D of shape (R, {length}), got shape {array.shape}"
    rank, width = array.shape
    if width != length:
        return f"each row must hold {length} coefficients (u|v|w), got {width}"
    if rank < 1:
        return "action must contain at least one rank-1 term"
    max_rank = MAX_RANK_FACTOR * instance["naive_rank"]
    if rank > max_rank:
        return f"rank {rank} exceeds the cap of {max_rank}"
    if array.dtype.kind == "f" and not np.all(np.isfinite(array)):
        return "action contains NaN or infinity"
    if not np.all(array == np.floor(array)):
        return "factor entries must be integers"
    # Range-checked before the cast, not after: a uint64 near its maximum wraps silently
    # into a small-looking int64.
    if array.min() < -MAX_COEFF or array.max() > MAX_COEFF:
        return f"factor entries must lie in [-{MAX_COEFF}, {MAX_COEFF}]"
    return array.astype(np.int64)


def reconstruction_error(instance: dict[str, Any], factors: np.ndarray) -> int:
    """How many tensor entries the decomposition gets wrong. Exact integer arithmetic.

    Entries are bounded by MAX_COEFF and the rank by MAX_RANK_FACTOR * naive, so the
    largest possible partial sum is 4 * 27 * 64^3 ~ 2.8e7 — nowhere near int64 overflow.
    """
    ab = instance["a"] * instance["b"]
    bc = instance["b"] * instance["c"]
    u, v, w = factors[:, :ab], factors[:, ab : ab + bc], factors[:, ab + bc :]
    reconstructed = np.einsum("rp,rq,rs->pqs", u, v, w, optimize=True)
    return int(np.count_nonzero(reconstructed != instance["tensor"]))


def observation_for(instance: dict[str, Any], nonce: int, restart: int) -> dict[str, Any]:
    """What the player is given: the shape and the submission contract, nothing else.

    The tensor itself is omitted deliberately — not because it is secret (it is a
    textbook object the submission can build in four lines) but because shipping a
    megabyte of zeros per task would be the only thing in the payload that mattered.
    No reference decomposition and no ground truth reaches the player.
    """
    return {
        "a": instance["a"],
        "b": instance["b"],
        "c": instance["c"],
        "naive_rank": instance["naive_rank"],
        "factor_length": instance["factor_length"],
        "max_rank": MAX_RANK_FACTOR * instance["naive_rank"],
        "max_coeff": MAX_COEFF,
        "restart": restart,
        "nonce": nonce,
    }


# --------------------------------------------------------------------------------------
# Reference decompositions. Referee-only: never shipped in the player image.
# --------------------------------------------------------------------------------------

#: Strassen's 7 products for 2x2, as (A-combination, B-combination, C-contribution).
_STRASSEN = [
    ({(0, 0): 1, (1, 1): 1}, {(0, 0): 1, (1, 1): 1}, {(0, 0): 1, (1, 1): 1}),
    ({(1, 0): 1, (1, 1): 1}, {(0, 0): 1}, {(1, 0): 1, (1, 1): -1}),
    ({(0, 0): 1}, {(0, 1): 1, (1, 1): -1}, {(0, 1): 1, (1, 1): 1}),
    ({(1, 1): 1}, {(1, 0): 1, (0, 0): -1}, {(0, 0): 1, (1, 0): 1}),
    ({(0, 0): 1, (0, 1): 1}, {(1, 1): 1}, {(0, 0): -1, (0, 1): 1}),
    ({(1, 0): 1, (0, 0): -1}, {(0, 0): 1, (0, 1): 1}, {(1, 1): 1}),
    ({(0, 1): 1, (1, 1): -1}, {(1, 0): 1, (1, 1): 1}, {(0, 0): 1}),
]

#: Laderman's 23 products for 3x3 (Bull. AMS 82, 1976).
_LADERMAN_PRODUCTS = [
    ({(0, 0): 1, (0, 1): -1, (0, 2): -1, (1, 0): 1, (1, 1): -1, (2, 1): -1, (2, 2): -1}, {(1, 1): -1}),
    ({(0, 0): 1, (1, 0): 1}, {(0, 1): 1, (1, 1): 1}),
    ({(1, 1): 1}, {(0, 0): 1, (0, 1): -1, (1, 0): 1, (1, 1): -1, (1, 2): -1, (2, 0): 1, (2, 2): -1}),
    ({(0, 0): -1, (1, 0): -1, (1, 1): 1}, {(0, 0): -1, (0, 1): 1, (1, 1): 1}),
    ({(1, 0): -1, (1, 1): 1}, {(0, 0): -1, (0, 1): 1}),
    ({(0, 0): 1}, {(0, 0): -1}),
    ({(0, 0): 1, (2, 0): 1, (2, 1): 1}, {(0, 0): 1, (0, 2): -1, (1, 2): 1}),
    ({(0, 0): 1, (2, 0): 1}, {(0, 2): -1, (1, 2): 1}),
    ({(2, 0): 1, (2, 1): 1}, {(0, 0): 1, (0, 2): -1}),
    ({(0, 0): 1, (0, 1): 1, (0, 2): -1, (1, 1): -1, (1, 2): 1, (2, 0): 1, (2, 1): 1}, {(1, 2): 1}),
    ({(2, 1): 1}, {(0, 0): -1, (0, 2): 1, (1, 0): 1, (1, 1): -1, (1, 2): -1, (2, 0): -1, (2, 1): 1}),
    ({(0, 2): 1, (2, 1): 1, (2, 2): 1}, {(1, 1): 1, (2, 0): 1, (2, 1): -1}),
    ({(0, 2): 1, (2, 2): 1}, {(1, 1): -1, (2, 1): 1}),
    ({(0, 2): 1}, {(2, 0): 1}),
    ({(2, 1): -1, (2, 2): -1}, {(2, 0): -1, (2, 1): 1}),
    ({(0, 2): 1, (1, 1): 1, (1, 2): -1}, {(1, 2): 1, (2, 0): -1, (2, 2): 1}),
    ({(0, 2): -1, (1, 2): 1}, {(1, 2): 1, (2, 2): 1}),
    ({(1, 1): 1, (1, 2): -1}, {(2, 0): 1, (2, 2): -1}),
    ({(0, 1): 1}, {(1, 0): 1}),
    ({(1, 2): 1}, {(2, 1): 1}),
    ({(1, 0): 1}, {(0, 2): 1}),
    ({(2, 0): 1}, {(0, 1): 1}),
    ({(2, 2): 1}, {(2, 2): 1}),
]

#: Which products each output entry of C is assembled from (1-indexed into the list above).
_LADERMAN_OUTPUTS = {
    (0, 0): {6: -1, 14: 1, 19: 1},
    (0, 1): {1: 1, 4: -1, 5: 1, 6: -1, 12: -1, 14: 1, 15: 1},
    (0, 2): {6: -1, 7: -1, 9: 1, 10: 1, 14: 1, 16: 1, 18: 1},
    (1, 0): {2: 1, 3: 1, 4: 1, 6: 1, 14: 1, 16: 1, 17: 1},
    (1, 1): {2: 1, 4: 1, 5: -1, 6: 1, 20: 1},
    (1, 2): {14: 1, 16: 1, 17: 1, 18: 1, 21: 1},
    (2, 0): {6: 1, 7: 1, 8: -1, 11: 1, 12: 1, 13: 1, 14: -1},
    (2, 1): {12: 1, 13: 1, 14: -1, 15: -1, 22: 1},
    (2, 2): {6: 1, 7: 1, 8: -1, 9: -1, 23: 1},
}


def _pack(triples, a: int, b: int, c: int) -> np.ndarray:
    """Turn `(A-dict, B-dict, C-dict)` triples into the packed `(R, L)` submission form."""
    rows = []
    for ua, vb, wc in triples:
        u = np.zeros(a * b, dtype=np.int64)
        v = np.zeros(b * c, dtype=np.int64)
        w = np.zeros(a * c, dtype=np.int64)
        for (i, j), coef in ua.items():
            u[i * b + j] = coef
        for (j, k), coef in vb.items():
            v[j * c + k] = coef
        for (i, k), coef in wc.items():
            w[i * c + k] = coef
        rows.append(np.concatenate([u, v, w]))
    return np.stack(rows)


def _laderman_triples() -> list:
    outputs: list[dict] = [dict() for _ in _LADERMAN_PRODUCTS]
    for entry, terms in _LADERMAN_OUTPUTS.items():
        for product, coef in terms.items():
            outputs[product - 1][entry] = outputs[product - 1].get(entry, 0) + coef
    return [(ua, vb, wc) for (ua, vb), wc in zip(_LADERMAN_PRODUCTS, outputs)]


def _rectangular_2x3x2() -> list:
    """Rank 11 for (2x3)(3x2), by splitting off the last row/column.

    `A @ B` with A 2x3 and B 3x2 equals `A[:, :2] @ B[:2, :]` — a 2x2 product, seven
    multiplications by Strassen — plus the outer product of A's last column with B's last
    row, four more. Eleven against schoolbook's twelve; the rank of this shape is known to
    be 11 (Hopcroft & Kerr).
    """
    triples = list(_STRASSEN)
    for i in range(2):
        for k in range(2):
            triples.append(({(i, 2): 1}, {(2, k): 1}, {(i, k): 1}))
    return triples


def schoolbook(instance: dict[str, Any]) -> np.ndarray:
    """One multiplication per (i, j, k). The honest floor, and the shipped baseline."""
    a, b, c = instance["a"], instance["b"], instance["c"]
    triples = []
    for i in range(a):
        for j in range(b):
            for k in range(c):
                triples.append(({(i, j): 1}, {(j, k): 1}, {(i, k): 1}))
    return _pack(triples, a, b, c)


def reference_factors(instance: dict[str, Any]) -> np.ndarray:
    """The best decomposition known for this shape — the yardstick every task is scored
    against.

    It is a lookup, not a search, and that is the honest description. Scoring against the
    record rather than against schoolbook makes a ratio of 1.000 mean exactly "matched the
    best published algorithm", which is the only interpretable scale for a record chase.
    Verified against the tensor before it is used; if it ever failed to verify we fall
    back to schoolbook rather than score against something wrong.
    """
    shape = (instance["a"], instance["b"], instance["c"])
    if shape == (2, 2, 2):
        triples = _STRASSEN
    elif shape == (3, 3, 3):
        triples = _laderman_triples()
    elif shape == (2, 3, 2):
        triples = _rectangular_2x3x2()
    else:  # pragma: no cover - this competition has exactly one shape
        return schoolbook(instance)
    factors = _pack(triples, *shape)
    if reconstruction_error(instance, factors) != 0:  # pragma: no cover - belt and braces
        return schoolbook(instance)
    return factors


@functools.lru_cache(maxsize=1)
def round_setup() -> tuple[dict[str, Any], int]:
    """The instance and the reference rank, built once per process.

    Every task in a round is a restart against the same tensor, so this is pure setup
    rather than per-task work; caching it also means a referee that is driven twice in
    one process cannot disagree with itself.
    """
    instance = build_instance({"a": SHAPE[0], "b": SHAPE[1], "c": SHAPE[2]})
    return instance, int(reference_factors(instance).shape[0])


def write_record(index: int, record: dict[str, Any]) -> None:
    """Persist one task's record. Best-effort: a failed write never changes a score."""
    try:
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        (HISTORY_DIR / f"task-{index:04d}.json").write_text(json.dumps(record, indent=2))
    except Exception as exc:  # noqa: BLE001
        print(f"record write failed for task {index}: {exc}", file=sys.stderr)


class FastMatmulReferee(Referee):
    def play_game(self, ctx: RefereeContext, players: list[PlayerClient]) -> GameResult:
        started = time.monotonic()
        config = ctx.config or {}
        tasks = config.get("tasks", [])
        player = players[0]

        # One instance, one reference, built once. Every task is a restart against the
        # same tensor — see HANDOFF.md section 4.
        instance, reference_rank = round_setup()

        ratios: list[float] = []
        summary: list[dict[str, Any]] = []
        solved = 0

        for index, task in enumerate(tasks):
            conditions = {k: task[k] for k in ("a", "b", "c", "restart") if k in task}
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
                # Anything the transport can raise — a malformed body, a reset
                # connection, a decode failure — resolves to a scored zero for this task.
                # An exception escaping here would be a referee failure charged to the
                # competition rather than to the submission, which would make crashing
                # the scorer pay better than answering badly.
                action, fault = None, f"player fault: {type(exc).__name__}"

            outcome = normalise_factors(instance, action) if not fault else fault
            if isinstance(outcome, str):
                reason, rank, ratio = (fault or outcome), 0, 0.0
            else:
                wrong = reconstruction_error(instance, outcome)
                if wrong:
                    reason = f"decomposition is wrong in {wrong} of {instance['tensor'].size} tensor entries"
                    rank, ratio = 0, 0.0
                else:
                    rank = int(outcome.shape[0])
                    reason = "scored"
                    # Lower is better, so the ratio is reference/submitted. Bounded above
                    # so one task cannot carry the mean; every task is required, and a
                    # rejected task contributes 0.0 rather than leaving the denominator.
                    ratio = min(5.0, reference_rank / rank) if rank > 0 else 0.0
                    solved += 1

            ratios.append(ratio)
            row = {
                "format": RECORD_FORMAT,
                "task": task.get("task_name", f"task-{index}"),
                "conditions": conditions,
                "terminal_reason": reason,
                "reference_rank": reference_rank,
                "submitted_rank": rank,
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
                "shape": f"{SHAPE[0]}x{SHAPE[1]}-by-{SHAPE[1]}x{SHAPE[2]}",
                "tasks": len(tasks),
                "scored": solved,
                "reference_rank": reference_rank,
                "best_submitted_rank": min(
                    (r["submitted_rank"] for r in summary if r["submitted_rank"]), default=0
                ),
                "mean_ratio_to_reference": raw,
                "per_task": summary,
                "eval_time_in_seconds": time.monotonic() - started,
            },
        )


if __name__ == "__main__":
    FastMatmulReferee().run()
