"""lattice_reduction gym_v1 REFEREE (the scorer sandbox, run by convention at /app/referee.py).

Holds everything the submission must not see: the instance generator, the reference reducer
and the scoring rule. Drives the player over the per-job network and writes
/data/result.json plus one record per task.

The task: a lattice is the set of all integer combinations of a basis. The Shortest Vector
Problem asks for a nonzero lattice vector of minimal Euclidean norm. The instances here are
q-ary knapsack lattices, the family the SVP Challenge calls random lattices (Goldstein &
Mayer): for a modulus `q` and multipliers `a_1 .. a_{n-1}` drawn uniformly from `[1, q)`,

    b_0 = (q, 0, 0, ..., 0)
    b_i = (a_i, 0, ..., 1, ..., 0)      the 1 in position i

so the determinant is exactly `q` and membership has a closed form:

    v is in L   <=>   v_0 == sum_{i>=1} v_i * a_i   (mod q)

which is what the feasibility check uses, in exact Python integer arithmetic. That closed
form is why this family was chosen: a vector that is merely short without being in the
lattice is rejected in microseconds and without a linear solve.

Provenance: LLL — Lenstra, Lenstra & Lovasz, Math. Ann. 261 (1982), 515-534. Instance family
after Goldstein & Mayer (2003) as used by the TU Darmstadt SVP Challenge. The exact stage
follows de Weger's integral formulation. No third party's code is reproduced.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from gym_v1.client import PlayerClient, PlayerError
from gym_v1.referee import GameResult, Referee, RefereeContext

HISTORY_DIR = Path("/data/history")
RECORD_FORMAT = "lattice_reduction/1"

#: Largest absolute entry a submitted vector may contain. Bounds the work in the membership
#: check and keeps the squared norm a manageable integer. It sits well above the largest
#: modulus any task uses, so every row of the supplied basis is itself admissible.
MAX_ENTRY = 1 << 160

#: Iteration caps. Both stages of the reference reducer converge far below these; the caps
#: exist so that a pathological instance cannot turn into an unbounded loop in the referee.
FLOAT_LLL_MAX_STEPS = 100_000
EXACT_LLL_MAX_STEPS = 400_000

_LLL_DELTA_NUM = 99
_LLL_DELTA_DEN = 100

#: Per-task wall clock the player gets to answer. A boundary, not a quantity: it decides
#: whether a response counted at all, never how much it was worth. Nothing in raw_score is
#: measured in wall-clock time.
DEADLINE_MS = 6000


def _task_rng(seed: int, index: int, label: str) -> np.random.Generator:
    """Deterministic per-task, per-structure randomness, derived from the platform SEED."""
    payload = f"apex-lattice-v1|{seed}|{index}|{label}".encode()
    digest = hashlib.blake2b(payload, digest_size=32).digest()
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(int.from_bytes(digest, "little"))))


def _gaussian_heuristic(n: int, determinant: int) -> float:
    """The expected length of the shortest vector in a random lattice of that determinant."""
    return math.sqrt(n / (2.0 * math.pi * math.e)) * math.exp(math.log(determinant) / n)


def _squared_norm(vector) -> int:
    """Exact squared Euclidean norm. Integer throughout: entries reach 2^160."""
    return sum(int(x) * int(x) for x in vector)


# --------------------------------------------------------------------------- LLL, 2 stages


def _float_lll(basis: list[list[int]], delta: float = 0.99) -> list[list[int]]:
    """Floating-point LLL: fast, and used only to pull the magnitudes down.

    The starting basis has entries of size `q`, far past what a float64 Gram-Schmidt can
    represent accurately, so this stage is NOT trusted to produce an LLL-reduced basis. It is
    trusted only to produce a basis with small entries, which makes the exact stage cheap.
    """
    n = len(basis)
    work = [row[:] for row in basis]
    floats = np.array([[float(x) for x in row] for row in work], dtype=np.float64)
    ortho = np.zeros((n, n), dtype=np.float64)
    mu = np.zeros((n, n), dtype=np.float64)
    norms = np.zeros(n, dtype=np.float64)
    valid = -1

    def recompute(i: int) -> None:
        residual = floats[i].copy()
        for j in range(i):
            if norms[j] > 0.0:
                coefficient = float(floats[i] @ ortho[j]) / norms[j]
                mu[i, j] = coefficient
                residual = residual - coefficient * ortho[j]
        ortho[i] = residual
        norms[i] = float(residual @ residual)

    def ensure(i: int) -> None:
        nonlocal valid
        while valid < i:
            valid += 1
            recompute(valid)

    ensure(1)
    k, steps = 1, 0
    while k < n and steps < FLOAT_LLL_MAX_STEPS:
        steps += 1
        ensure(k)
        for j in range(k - 1, -1, -1):
            if not math.isfinite(mu[k, j]):
                continue
            rounded = int(round(mu[k, j]))
            if rounded:
                source, target = work[j], work[k]
                for t in range(n):
                    target[t] -= rounded * source[t]
                floats[k] = [float(x) for x in target]
                mu[k, :j] -= rounded * mu[j, :j]
                mu[k, j] -= rounded
        if norms[k] >= (delta - mu[k, k - 1] ** 2) * norms[k - 1]:
            k += 1
        else:
            work[k], work[k - 1] = work[k - 1], work[k]
            floats[[k, k - 1]] = floats[[k - 1, k]]
            valid = min(valid, k - 2)
            k = max(k - 1, 1)
            ensure(k)
    return work


def _exact_lll(basis: list[list[int]]) -> list[list[int]]:
    """Integral LLL (de Weger's formulation): exact, and the stage that is trusted.

    Every quantity is a Python integer and every division is exact, so the output is a
    genuinely LLL-reduced basis with delta = 99/100 — no floating-point Gram-Schmidt and no
    silent loss of reducedness in high dimension.
    """
    n = len(basis)
    work = [row[:] for row in basis]
    det = [0] * (n + 1)
    det[0] = 1
    lam = [[0] * n for _ in range(n)]

    def dot(x: list[int], y: list[int]) -> int:
        return sum(p * r for p, r in zip(x, y))

    det[1] = dot(work[0], work[0])
    kmax = 0

    def reduce_against(k: int, l: int) -> None:  # noqa: E741
        if 2 * abs(lam[k][l]) <= det[l + 1]:
            return
        quotient = (2 * lam[k][l] + det[l + 1]) // (2 * det[l + 1])
        source, target = work[l], work[k]
        for t in range(n):
            target[t] -= quotient * source[t]
        lam[k][l] -= quotient * det[l + 1]
        for i in range(l):
            lam[k][i] -= quotient * lam[l][i]

    def swap(k: int) -> None:
        work[k], work[k - 1] = work[k - 1], work[k]
        for j in range(k - 1):
            lam[k][j], lam[k - 1][j] = lam[k - 1][j], lam[k][j]
        carried = lam[k][k - 1]
        replacement = (det[k - 1] * det[k + 1] + carried * carried) // det[k]
        for i in range(k + 1, kmax + 1):
            held = lam[i][k]
            lam[i][k] = (det[k + 1] * lam[i][k - 1] - carried * held) // det[k]
            lam[i][k - 1] = (replacement * held + carried * lam[i][k]) // det[k + 1]
        det[k] = replacement

    k, steps = 1, 0
    while k < n and steps < EXACT_LLL_MAX_STEPS:
        steps += 1
        if k > kmax:
            kmax = k
            for j in range(k + 1):
                value = dot(work[k], work[j])
                for i in range(j):
                    value = (det[i + 1] * value - lam[k][i] * lam[j][i]) // det[i]
                if j < k:
                    lam[k][j] = value
                else:
                    det[k + 1] = value
        reduce_against(k, k - 1)
        if (
            _LLL_DELTA_DEN * det[k + 1] * det[k - 1]
            < _LLL_DELTA_NUM * det[k] * det[k] - _LLL_DELTA_DEN * lam[k][k - 1] ** 2
        ):
            swap(k)
            k = max(1, k - 1)
        else:
            for l in range(k - 2, -1, -1):  # noqa: E741
                reduce_against(k, l)
            k += 1
    return work


def _reduce(basis) -> list[list[int]]:
    return _exact_lll(_float_lll([list(row) for row in basis]))


def _shortest_row(rows: list[list[int]]) -> list[int]:
    best, best_sq = None, None
    for row in rows:
        if not any(row):
            continue
        length = _squared_norm(row)
        if best_sq is None or length < best_sq:
            best, best_sq = row, length
    # A basis of a full-rank lattice always has a nonzero row.
    return list(best) if best is not None else [0] * len(rows)


# -------------------------------------------------------------------------------- instance


def build_instance(seed: int, index: int, conditions: dict[str, Any]) -> dict[str, Any]:
    """Build one q-ary knapsack lattice from the round seed and the task's conditions."""
    n = int(conditions["n"])
    q_bits = int(conditions["q_bits"])

    q_rng = _task_rng(seed, index, "modulus")
    a_rng = _task_rng(seed, index, "multipliers")

    # An odd modulus near 2^q_bits. Drawn rather than fixed, so a miner cannot precompute
    # against one modulus and so two tasks of the same dimension are still different tasks.
    q = (1 << q_bits) | 1 | (int(q_rng.integers(0, 1 << 20)) << 1)

    words = q_bits // 32 + 2
    raw = a_rng.integers(0, 1 << 32, size=(n - 1, words), dtype=np.uint64)
    multipliers = []
    for row in raw:
        value = 0
        for word in row:
            value = (value << 32) | int(word)
        multipliers.append(value % q or 1)

    basis = [[0] * n for _ in range(n)]
    basis[0][0] = q
    for i in range(1, n):
        basis[i][0] = multipliers[i - 1]
        basis[i][i] = 1

    return {
        "n": n,
        "q": q,
        "multipliers": tuple(multipliers),
        "basis": basis,
        "gaussian_heuristic": _gaussian_heuristic(n, q),
    }


def normalise_vector(instance: dict[str, Any], action: Any) -> list[int] | str:
    """Turn a player response into n exact Python integers, or return a rejection reason.

    Every response is attacker-controlled input. Anything malformed resolves to a reason
    string the caller turns into a deliberate zero — never an exception, never a default
    that carries credit.
    """
    n = instance["n"]
    if action is None:
        return "no action returned"
    if isinstance(action, (str, bytes, bytearray, dict, int, float, bool)):
        return f"action must be a sequence of {n} integers, got {type(action).__name__}"

    # Python-first: a legitimate entry can exceed 2^63 and only a Python int holds it
    # exactly. Only non-list inputs fall through to the numpy branch.
    if isinstance(action, (list, tuple)) and all(isinstance(x, int) and not isinstance(x, bool) for x in action):
        if len(action) != n:
            return f"action must have {n} entries, got {len(action)}"
        if any(abs(x) > MAX_ENTRY for x in action):
            return "entries must lie in [-2**160, 2**160]"
        return [int(x) for x in action]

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
    if array.size != n:
        return f"action must have {n} entries, got {array.size}"
    if array.dtype.kind == "f" and not np.all(np.isfinite(array)):
        return "action contains NaN or infinity"
    if not np.all(array == np.floor(array)):
        return "entries must be whole numbers"
    # Range-checked before any conversion: a uint64 near its maximum would otherwise wrap
    # into a small-looking signed value.
    if array.min() < -MAX_ENTRY or array.max() > MAX_ENTRY:
        return "entries must lie in [-2**160, 2**160]"
    return [int(x) for x in array.tolist()]


def feasible(instance: dict[str, Any], vector: list[int]) -> str:
    """Empty string if the vector is a nonzero lattice point, else the reason it is not."""
    if not any(vector):
        return "the zero vector is not a solution: a lattice vector must be nonzero"
    residue = 0
    for coefficient, multiplier in zip(vector[1:], instance["multipliers"]):
        residue += coefficient * multiplier
    if (vector[0] - residue) % instance["q"] != 0:
        return "vector is not in the lattice: v[0] - sum(v[i] * a[i]) is not divisible by q"
    return ""


def observation_for(instance: dict[str, Any]) -> dict[str, Any]:
    """What the player is given. The public instance, and nothing else about the round.

    Built field by field from primitives. The instance dict is never handed over, so the
    reference solution cannot ride along in a field nobody looked at.
    """
    return {
        "n": int(instance["n"]),
        "q": int(instance["q"]),
        "multipliers": [int(a) for a in instance["multipliers"]],
        "basis": [[int(x) for x in row] for row in instance["basis"]],
        "max_entry_bits": 160,
    }


def write_record(index: int, record: dict[str, Any]) -> None:
    """Persist one task's record. Best-effort: a failed write never changes a score."""
    try:
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        (HISTORY_DIR / f"task-{index:04d}.json").write_text(json.dumps(record, indent=2))
    except Exception as exc:  # noqa: BLE001
        print(f"record write failed for task {index}: {exc}", file=sys.stderr)


class LatticeReductionReferee(Referee):
    def play_game(self, ctx: RefereeContext, players: list[PlayerClient]) -> GameResult:
        started = time.monotonic()
        config = ctx.config or {}
        tasks = config.get("tasks", [])
        player = players[0]

        ratios: list[float] = []
        summary: list[dict[str, Any]] = []
        scored = 0

        for index, task in enumerate(tasks):
            conditions = {k: task[k] for k in ("n", "q_bits")}
            instance = build_instance(ctx.seed, index, conditions)
            # The yardstick: LLL run to its genuine fixed point under exact integer
            # arithmetic, reporting the best of all n reduced rows rather than only b_0.
            reference = _shortest_row(_reduce(instance["basis"]))
            reference_sq = _squared_norm(reference)

            try:
                action = player.act(observation=observation_for(instance), deadline_ms=DEADLINE_MS)
                fault = ""
            except PlayerError as exc:
                action, fault = None, f"player fault: {exc}"
            except Exception as exc:  # noqa: BLE001
                # Anything the transport can raise resolves to a scored zero for this task.
                # An exception escaping here would be a referee failure charged to the
                # competition rather than to the submission, which would make crashing the
                # scorer pay better than answering badly.
                action, fault = None, f"player fault: {type(exc).__name__}"

            outcome = normalise_vector(instance, action) if not fault else fault
            if isinstance(outcome, str):
                reason, ratio, submitted_sq = (fault or outcome), 0.0, 0
            else:
                reason = feasible(instance, outcome)
                if reason:
                    ratio, submitted_sq = 0.0, 0
                else:
                    reason = "scored"
                    submitted_sq = _squared_norm(outcome)
                    # Lower norm is better, so the ratio is reference over submitted.
                    # Computed through logs because both squared norms are big integers
                    # that overflow a float. Bounded above so one task cannot carry the
                    # mean; every task is required, and a rejected one contributes 0.0
                    # rather than dropping out of the denominator.
                    if submitted_sq > 0 and reference_sq > 0:
                        ratio = min(5.0, math.exp(0.5 * (math.log(reference_sq) - math.log(submitted_sq))))
                    else:
                        ratio = 0.0
                    scored += 1

            ratios.append(ratio)
            gh = instance["gaussian_heuristic"]
            row = {
                "format": RECORD_FORMAT,
                "task": task.get("task_name", f"task-{index}"),
                "conditions": conditions,
                "terminal_reason": reason,
                # Reported against the Gaussian heuristic so tasks of different dimension
                # are comparable in the record. Diagnostic only; it is not what is scored.
                "reference_norm_over_gh": math.exp(0.5 * math.log(reference_sq)) / gh if reference_sq else 0.0,
                "submitted_norm_over_gh": math.exp(0.5 * math.log(submitted_sq)) / gh if submitted_sq else 0.0,
                "ratio": ratio,
            }
            summary.append(row)
            write_record(index, row)

        raw = sum(ratios) / len(ratios) if ratios else 0.0
        return GameResult(
            raw_scores=[raw],
            winner=0 if scored else -1,
            terminal_reason="scored",
            steps=len(tasks),
            metadata={
                "format": RECORD_FORMAT,
                "tasks": len(tasks),
                "scored": scored,
                "mean_ratio_to_reference": raw,
                "per_task": summary,
                "eval_time_in_seconds": time.monotonic() - started,
            },
        )


if __name__ == "__main__":
    LatticeReductionReferee().run()
