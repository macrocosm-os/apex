"""cur_decomposition_coherent gym_v1 REFEREE (the scorer sandbox, run by convention at /app/referee.py).

Holds everything the submission must not see: the matrix generator, the spectral
parameters behind it, the reference selection and the scoring rule. Drives the player
over the per-job network and writes /data/result.json plus one record per task.

The task: choose k actual columns and k actual rows of a matrix so that the matrix is
well approximated by what they span. A CUR decomposition approximates a matrix by three
factors, two of which are made of *actual columns and rows of the original* rather than
abstract singular vectors; that interpretability is the point, and the cost is that CUR
is strictly worse than the truncated SVD at the same rank by an amount that depends
entirely on which columns and rows you pick.

Given the selection the optimal middle factor is known in closed form (U = C^+ A R^+), so
the objective collapses to pure subset selection:

    error(cols, rows) = || A - P_C A P_R ||_F / || A ||_F

Lower is better, so the reported ratio is the reference's error over the submission's.

Regime: mid-size at 250x300 with twenty picks on each axis, slow spectral decay, and a handful of spiked columns that carry outsized leverage without carrying outsized information. Scoring by leverage alone wastes picks on the spikes.

Provenance: CUR matrix decomposition (Mahoney & Drineas, "CUR matrix decompositions for
improved data analysis", PNAS 2009); also featured as a challenge on The Innovation Game
(tig-foundation/tig-monorepo, challenge c009, MIT licensed). The instance generator and
the relative-Frobenius objective here are the standard formulation, written from the
published problem statement rather than copied from TIG's generator or scoring code.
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
RECORD_FORMAT = "cur_decomposition_coherent/1"

#: Per-task wall clock the player gets to answer. A boundary, not a quantity: it decides
#: whether a response counted at all, never how much it was worth. Nothing in raw_score is
#: measured in wall-clock time, so a throttled host changes nothing about the result.
DEADLINE_MS = 5000

#: Ratio ceiling, so no single task can carry the mean.
MAX_RATIO = 5.0


def _task_rng(seed: int, index: int, label: str) -> np.random.Generator:
    """Deterministic per-task, per-structure randomness.

    Everything derives from the platform's injected SEED and the task index, so the same
    round regenerates identically in the referee no matter where it runs. Separate labels
    keep the signal subspace stable when the noise sampling changes, and nothing a miner
    can observe narrows a future round's draw.
    """
    payload = f"apex-cur-coherent-v1|{seed}|{index}|{label}".encode()
    digest = hashlib.blake2b(payload, digest_size=32).digest()
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(int.from_bytes(digest, "little"))))


# ----------------------------------------------------------------------- instances


def _orthonormal(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    """A deterministic orthonormal basis of `cols` directions in R^rows."""
    gaussian = rng.standard_normal((rows, cols))
    basis, upper = np.linalg.qr(gaussian)
    # Fix the sign convention so the basis is a function of the draw alone and not of
    # LAPACK's internal choices, which are not guaranteed stable across builds.
    signs = np.sign(np.diag(upper))
    signs[signs == 0] = 1.0
    return basis * signs


def build_instance(seed: int, index: int, conditions: dict[str, Any]) -> dict[str, Any]:
    """Build one instance from the round seed and the task's conditions."""
    m = int(conditions["m"])
    n = int(conditions["n"])
    k = int(conditions["k"])
    alpha = float(conditions["alpha"])
    noise = float(conditions["noise"])
    spikes = int(conditions["spikes"])

    u_rng = _task_rng(seed, index, "left-basis")
    v_rng = _task_rng(seed, index, "right-basis")
    n_rng = _task_rng(seed, index, "noise")
    s_rng = _task_rng(seed, index, "spikes")

    rank = min(m, n)
    left = _orthonormal(u_rng, m, rank)
    right = _orthonormal(v_rng, n, rank)
    spectrum = (np.arange(1, rank + 1, dtype=np.float64)) ** (-alpha)

    matrix = (left * spectrum) @ right.T
    matrix += noise * spectrum[0] * n_rng.standard_normal((m, n))

    # Spiked columns: large norm, little shared structure. They dominate the leverage
    # scores of a truncated SVD while explaining almost nothing of the rest of the
    # matrix, which is exactly the trap a good selection has to avoid.
    if spikes > 0:
        targets = s_rng.choice(n, size=min(spikes, n), replace=False)
        matrix[:, targets] += 3.0 * spectrum[0] * n_rng.standard_normal((m, targets.size))

    frobenius = float(np.linalg.norm(matrix, "fro"))
    return {"matrix": matrix, "k": k, "m": m, "n": n, "frobenius": frobenius}


# -------------------------------------------------------------------------- scoring


def _column_space(block: np.ndarray) -> np.ndarray:
    """Orthonormal basis for the column space of `block`, rank-deficiency tolerated."""
    basis, upper = np.linalg.qr(block)
    diagonal = np.abs(np.diag(upper))
    if diagonal.size == 0:
        return basis[:, :0]
    keep = diagonal > max(block.shape) * np.finfo(np.float64).eps * diagonal.max()
    return basis[:, keep]


def relative_error(instance: dict[str, Any], columns: np.ndarray, rows: np.ndarray) -> float:
    """|| A - P_C A P_R ||_F / || A ||_F, formed without materialising a projector."""
    matrix = instance["matrix"]
    column_basis = _column_space(matrix[:, columns])
    row_basis = _column_space(matrix[rows, :].T)

    projected = column_basis @ (column_basis.T @ matrix) if column_basis.shape[1] else np.zeros_like(matrix)
    projected = (projected @ row_basis) @ row_basis.T if row_basis.shape[1] else np.zeros_like(matrix)
    residual = float(np.linalg.norm(matrix - projected, "fro"))
    denominator = instance["frobenius"] if instance["frobenius"] > 0 else 1.0
    value = residual / denominator
    return value if np.isfinite(value) else 1e3


def _normalise_axis(raw: Any, upper: int, k: int, label: str) -> np.ndarray | str:
    """Normalise one axis of a player response into indices, or a rejection reason."""
    if raw is None:
        return f"{label} is None"
    if isinstance(raw, (str, bytes, int, float, bool)):
        return f"{label} must be a sequence of indices, got {type(raw).__name__}"
    try:
        array = np.asarray(raw)
    except Exception:  # noqa: BLE001
        return f"{label} could not be read as an array"

    # dtype.kind, not issubdtype(..., np.number): timedelta64 subclasses signedinteger,
    # passes that test, then raises on np.floor below.
    if array.dtype.kind not in "biuf":
        return f"{label} must be numeric, got dtype {array.dtype}"
    if array.ndim != 1:
        return f"{label} must be 1-D, got shape {array.shape}"
    if array.size == 0:
        return f"{label} is empty; select between 1 and {k} indices"
    if array.size > k:
        return f"{label} holds {array.size} indices, over the budget of {k}"
    if array.dtype.kind == "f" and not np.all(np.isfinite(array)):
        return f"{label} contains NaN or infinity"
    if not np.all(array == np.floor(array)):
        return f"{label} must contain whole numbers"
    # Range-check before astype: a uint64 near its maximum wraps silently into a valid
    # index, and a float beyond int64 range is undefined behaviour on cast.
    if array.min() < 0 or array.max() >= upper:
        return f"{label} index outside [0, {upper})"
    indices = array.astype(np.int64)
    if np.unique(indices).size != indices.size:
        return f"{label} contains duplicate indices"
    return np.sort(indices)


def normalise_selection(instance: dict[str, Any], action: Any) -> tuple[np.ndarray, np.ndarray] | str:
    """Turn a player response into (columns, rows), or return a rejection reason.

    Accepts a mapping with `columns`/`rows` keys, or any two-element sequence holding the
    two index lists in that order. Both forms are natural to write and rejecting a correct
    answer over its encoding would waste a submission fee.

    Every response is attacker-controlled input. Anything malformed resolves to a reason
    string the caller turns into a deliberate zero -- never an exception, never a default
    that carries credit.
    """
    k = instance["k"]
    if isinstance(action, dict):
        missing = {"columns", "rows"} - set(action.keys())
        if missing:
            return f"missing key(s): {sorted(missing)}"
        raw_columns, raw_rows = action["columns"], action["rows"]
    elif action is None or isinstance(action, (str, bytes, int, float, bool)):
        return f"action must be a mapping or a pair, got {type(action).__name__}"
    else:
        try:
            parts = list(action)
        except TypeError:
            return "action is not iterable"
        if len(parts) != 2:
            return f"action must hold exactly two index lists, got {len(parts)}"
        raw_columns, raw_rows = parts[0], parts[1]

    columns = _normalise_axis(raw_columns, instance["n"], k, "columns")
    if isinstance(columns, str):
        return columns
    rows = _normalise_axis(raw_rows, instance["m"], k, "rows")
    if isinstance(rows, str):
        return rows
    return columns, rows


def reference_selection(instance: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic top-k leverage-score selection -- the textbook algorithm.

    This is the yardstick every task is scored against, not a bar to clear. Rank-k
    leverage scores are the standard CUR selection rule and a real algorithm rather than a
    straw man: they are provably within a constant factor of the best rank-k approximation
    under sampling. Taking the top k deterministically, rather than sampling
    proportionally, is the stronger of the two standard variants.

    Its cost is one economy SVD per task, so the referee's own work stays flat in the task
    count and nothing here can run away. The searching reference solver that measures this
    competition's headroom lives in `tests/run_local.py`, where its budget is capped
    explicitly; it is deliberately not on the scoring path.
    """
    matrix = instance["matrix"]
    k = instance["k"]
    left, _, right_t = np.linalg.svd(matrix, full_matrices=False)
    column_leverage = np.einsum("ij,ij->j", right_t[:k, :], right_t[:k, :])
    row_leverage = np.einsum("ij,ij->i", left[:, :k], left[:, :k])
    columns = np.sort(np.argsort(-column_leverage, kind="stable")[:k]).astype(np.int64)
    rows = np.sort(np.argsort(-row_leverage, kind="stable")[:k]).astype(np.int64)
    return columns, rows


def observation_for(instance: dict[str, Any]) -> dict[str, Any]:
    """What the player is given: the matrix and the budget. Nothing else.

    Built field by field rather than by handing over the instance, so the spectral
    parameters, the planted subspaces and the spiked column positions cannot leak.
    """
    return {
        "matrix": instance["matrix"].tolist(),
        "k": instance["k"],
        "m": instance["m"],
        "n": instance["n"],
    }


def write_record(index: int, record: dict[str, Any]) -> None:
    """Persist one task's record. Best-effort: a failed write never changes a score."""
    try:
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        (HISTORY_DIR / f"task-{index:04d}.json").write_text(json.dumps(record, indent=2))
    except Exception as exc:  # noqa: BLE001
        print(f"record write failed for task {index}: {exc}", file=sys.stderr)


CONDITION_KEYS = ("m", "n", "k", "alpha", "noise", "spikes")


class CURDecompositionReferee(Referee):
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
            reference_error = relative_error(instance, *reference_selection(instance))

            try:
                action = player.act(observation=observation_for(instance), deadline_ms=DEADLINE_MS)
                fault = ""
            except PlayerError as exc:
                action, fault = None, f"player fault: {exc}"
            except Exception as exc:  # noqa: BLE001
                # Anything the transport can raise -- a malformed body, a reset
                # connection, a decode failure -- resolves to a scored zero for this task.
                # An exception escaping here would be a referee failure charged to the
                # competition rather than to the submission, which would make crashing the
                # scorer pay better than answering badly.
                action, fault = None, f"player fault: {type(exc).__name__}"

            outcome = normalise_selection(instance, action) if not fault else fault
            if isinstance(outcome, str):
                reason, error, ratio = (fault or outcome), 0.0, 0.0
            else:
                reason = "scored"
                error = relative_error(instance, outcome[0], outcome[1])
                # Lower error is better, so the ratio inverts. Bounded above so one task
                # cannot carry the mean, and every task is required: a rejected task
                # contributes 0.0 rather than dropping out of the denominator.
                ratio = min(MAX_RATIO, reference_error / error) if error > 0.0 else MAX_RATIO
                solved += 1

            ratios.append(ratio)
            row = {
                "format": RECORD_FORMAT,
                "task": task.get("task_name", f"task-{index}"),
                "conditions": conditions,
                "terminal_reason": reason,
                "reference_error": reference_error,
                "submitted_error": error,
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
    CURDecompositionReferee().run()
