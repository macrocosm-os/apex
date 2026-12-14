"""sparse_regression_decoys gym_v1 REFEREE (the scorer sandbox, run by convention at /app/referee.py).

Holds everything the submission must not see: the design generator, the true coefficient
vector, the held-out split, the reference solver and the scoring rule. Drives the player
over the per-job network and writes /data/result.json plus one record per task.

The task: pick at most `k` of the `p` available features. The referee refits ordinary
least squares on the *training* split using only those features and measures mean squared
error on a large held-out split drawn from the same distribution. Lower error is better,
so the reported ratio is the reference's error over the submission's.

The held-out split is the whole point. Scored on the training split, the winning move is
to spend the budget on whichever `k` columns absorb the most training noise, which rewards
overfitting and teaches nothing about feature selection. Scored out of sample, the budget
has to be spent on features that genuinely carry signal, which is the classical best-subset
problem.

Regime: every signal feature ships with a near-duplicate decoy column -- same direction, a little extra noise, no coefficient of its own. Plenty of training rows and a clean signal, so the whole difficulty is telling twins apart.

Provenance: best-subset selection in linear regression (Beale, Kendall & Mann 1967;
Hocking & Leslie 1967; Hastie, Tibshirani & Friedman, ESL ch. 3). The instance family --
blockwise correlated Gaussian design, sparse coefficients, controlled SNR -- is the
standard synthetic design for that literature and is ours rather than any published
benchmark's. The objective is out-of-sample mean squared error; no third party's scoring
is reproduced.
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
RECORD_FORMAT = "sparse_regression_decoys/1"

#: The correlation structure this competition is fixed to. It is a property of the
#: competition, not of a task, so it is not read from the round input.
REGIME = "decoys"

#: Per-task wall clock the player gets to answer. A boundary, not a quantity: it decides
#: whether a response counted at all, never how much it was worth. Nothing in raw_score is
#: measured in wall-clock time, so a throttled host changes nothing about the result.
DEADLINE_MS = 3000

#: Ratio ceiling, so no single task can carry the mean.
MAX_RATIO = 5.0


def _task_rng(seed: int, index: int, label: str) -> np.random.Generator:
    """Deterministic per-task, per-structure randomness.

    Everything derives from the platform's injected SEED and the task index, so the same
    round regenerates identically in the referee no matter where it runs. Separate labels
    keep the design stable when the coefficient sampling changes, and nothing a miner can
    observe narrows a future round's draw.
    """
    payload = f"apex-sparsereg-{REGIME}-v1|{seed}|{index}|{label}".encode()
    digest = hashlib.blake2b(payload, digest_size=32).digest()
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(int.from_bytes(digest, "little"))))


# ----------------------------------------------------------------------- instances


def _block_cholesky(p: int, block_size: int, rho: float) -> np.ndarray:
    """Cholesky factor of a block-diagonal AR(1) covariance.

    Within a block, corr(i, j) = rho^|i-j|; across blocks, zero. Built once per instance
    and reused for both splits so train and holdout share a distribution.
    """
    chol = np.zeros((p, p), dtype=np.float64)
    for start in range(0, p, block_size):
        stop = min(start + block_size, p)
        size = stop - start
        idx = np.arange(size)
        cov = rho ** np.abs(idx[:, None] - idx[None, :])
        chol[start:stop, start:stop] = np.linalg.cholesky(cov)
    return chol


def _choose_support(rng: np.random.Generator, p: int, block_size: int, support_size: int) -> np.ndarray:
    """Place the true non-zero coefficients.

    In the `blocks` regime the support is packed into as few correlated blocks as
    possible, which is the configuration greedy forward selection handles worst: the first
    feature it takes drags in its whole block's correlation structure. Elsewhere the
    support is spread, so the difficulty comes from the dimension or from the decoys
    rather than from collinearity.
    """
    if REGIME == "blocks":
        n_blocks = max(1, p // block_size)
        chosen: list[int] = []
        for block in rng.permutation(n_blocks):
            start = int(block) * block_size
            stop = min(start + block_size, p)
            room = min(stop - start, support_size - len(chosen))
            picks = rng.choice(np.arange(start, stop), size=room, replace=False)
            chosen.extend(int(i) for i in picks)
            if len(chosen) >= support_size:
                break
        return np.sort(np.array(chosen[:support_size], dtype=np.int64))
    return np.sort(rng.choice(p, size=support_size, replace=False).astype(np.int64))


def _decoy_map(rng: np.random.Generator, p: int, support: np.ndarray) -> dict[int, int]:
    """Assign each signal feature an unused column to act as its near-duplicate."""
    taken = {int(s) for s in support}
    free = [i for i in range(p) if i not in taken]
    order = rng.permutation(len(free))
    mapping: dict[int, int] = {}
    for rank, signal_col in enumerate(int(s) for s in support):
        if rank >= len(free):
            break
        mapping[signal_col] = int(free[int(order[rank])])
    return mapping


def build_instance(seed: int, index: int, conditions: dict[str, Any]) -> dict[str, Any]:
    """Build one instance from the round seed and the task's conditions."""
    p = int(conditions["p"])
    n_train = int(conditions["n_train"])
    n_holdout = int(conditions["n_holdout"])
    k = int(conditions["k"])
    block_size = int(conditions["block_size"])
    rho = float(conditions["rho"])
    support_size = int(conditions["support_size"])
    snr = float(conditions["snr"])

    design_rng = _task_rng(seed, index, "design")
    beta_rng = _task_rng(seed, index, "beta")
    train_rng = _task_rng(seed, index, "train")
    hold_rng = _task_rng(seed, index, "holdout")

    chol = _block_cholesky(p, block_size, rho)

    beta = np.zeros(p, dtype=np.float64)
    support = _choose_support(beta_rng, p, block_size, support_size)
    magnitudes = beta_rng.uniform(0.8, 1.6, size=support.size)
    signs = np.where(np.arange(support.size) % 2 == 0, 1.0, -1.0)
    beta[support] = magnitudes * signs

    decoy_of: dict[int, int] = _decoy_map(design_rng, p, support) if REGIME == "decoys" else {}

    def draw(rng: np.random.Generator, rows: int) -> np.ndarray:
        raw = rng.standard_normal((rows, p))
        design = raw @ chol.T
        for signal_col, decoy_col in decoy_of.items():
            # A twin of a signal column: same direction, a little extra noise, and no
            # coefficient of its own. Indistinguishable by marginal correlation.
            design[:, decoy_col] = design[:, signal_col] + 0.35 * rng.standard_normal(rows)
        return design

    x_train = draw(train_rng, n_train)
    x_hold = draw(hold_rng, n_holdout)

    signal_power = float(np.var(x_hold @ beta))
    noise_sd = float(np.sqrt(max(signal_power, 1e-12) / snr))

    y_train = x_train @ beta + noise_sd * train_rng.standard_normal(n_train)
    y_hold = x_hold @ beta + noise_sd * hold_rng.standard_normal(n_holdout)

    return {
        "X": x_train,
        "y": y_train,
        "X_holdout": x_hold,
        "y_holdout": y_hold,
        "k": k,
        "p": p,
    }


# -------------------------------------------------------------------------- scoring


def _ols_fit(design: np.ndarray, response: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """Least-squares coefficients on a subset of columns, tolerant of rank deficiency."""
    if columns.size == 0:
        return np.zeros(0, dtype=np.float64)
    coef, *_ = np.linalg.lstsq(design[:, columns], response, rcond=None)
    return coef


def holdout_mse(instance: dict[str, Any], columns: np.ndarray) -> float:
    """Held-out mean squared error of OLS refit on the training split.

    Coefficients come from the training split only; the error is measured on a holdout the
    fit never saw and the player was never shown.
    """
    null_error = float(np.mean(instance["y_holdout"] ** 2))
    if columns.size == 0:
        return null_error
    coef = _ols_fit(instance["X"], instance["y"], columns)
    residual = instance["y_holdout"] - instance["X_holdout"][:, columns] @ coef
    value = float(np.mean(residual**2))
    if not np.isfinite(value):
        # A pathological selection can make lstsq blow up. Report a large finite error
        # rather than an inf that would poison the round's mean.
        return null_error * 1e3
    return value


def normalise_columns(instance: dict[str, Any], action: Any) -> np.ndarray | str:
    """Turn a player response into sorted unique column indices, or a rejection reason.

    Every response is attacker-controlled input. Anything malformed resolves to a reason
    string the caller turns into a deliberate zero -- never an exception, never a default
    that carries credit.
    """
    p = instance["p"]
    k = instance["k"]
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
        return "selection is empty; choose between 1 and k features"
    if array.dtype.kind == "f" and not np.all(np.isfinite(array)):
        return "action contains NaN or infinity"

    unique = np.unique(array)
    if array.size == p and np.all(np.isin(unique, (0, 1))):
        indices = np.flatnonzero(array.astype(np.int64)).astype(np.int64)
        if indices.size == 0:
            return "selection is empty; choose between 1 and k features"
        if indices.size > k:
            return f"over budget: {indices.size} features > k={k}"
        return indices

    if not np.all(array == np.floor(array)):
        return "index list must contain whole numbers"
    # Range-check before astype: a uint64 near its maximum wraps silently into a valid
    # index, and a float beyond int64 range is undefined behaviour on cast.
    if array.min() < 0 or array.max() >= p:
        return f"index outside [0, {p})"
    indices = array.astype(np.int64)
    if indices.size != np.unique(indices).size:
        return "index list contains duplicates"
    if indices.size > k:
        return f"over budget: {indices.size} features > k={k}"
    return np.sort(indices)


def reference_selection(instance: dict[str, Any]) -> np.ndarray:
    """Forward stepwise selection -- the textbook greedy, done properly.

    This is the yardstick every task is scored against, not a bar to clear. At each step
    the candidate columns are orthogonalised against everything already selected and the
    column giving the largest reduction in training residual sum of squares is taken. It
    is the standard algorithm rather than a straw man: on uncorrelated designs it is close
    to optimal. It loses on correlated designs because it never reconsiders an early pick.
    """
    design, response, k = instance["X"], instance["y"], instance["k"]
    n, p = design.shape
    usable = np.linalg.norm(design, axis=0) > 1e-12

    selected: list[int] = []
    basis = np.zeros((n, 0), dtype=np.float64)
    residual = response.astype(np.float64).copy()

    for _ in range(min(k, p)):
        candidates = design.copy()
        if basis.shape[1]:
            candidates = candidates - basis @ (basis.T @ candidates)
        norm2 = np.einsum("ij,ij->j", candidates, candidates)
        live = usable & (norm2 > 1e-10)
        if not np.any(live):
            break
        gain = np.zeros(p, dtype=np.float64)
        projection = candidates.T @ residual
        gain[live] = projection[live] ** 2 / norm2[live]
        gain[selected] = -np.inf
        best = int(np.argmax(gain))
        if not np.isfinite(gain[best]) or gain[best] <= 0.0:
            break
        direction = candidates[:, best] / np.sqrt(norm2[best])
        basis = np.column_stack([basis, direction])
        residual = residual - direction * float(direction @ residual)
        selected.append(best)

    return np.array(sorted(selected), dtype=np.int64)


def observation_for(instance: dict[str, Any]) -> dict[str, Any]:
    """What the player is given: the training split and the budget. Nothing else.

    Built field by field rather than by handing over the instance, so the holdout, the
    true support and the noise level cannot leak by accident.
    """
    return {
        "X": instance["X"].tolist(),
        "y": instance["y"].tolist(),
        "k": instance["k"],
        "p": instance["p"],
    }


def write_record(index: int, record: dict[str, Any]) -> None:
    """Persist one task's record. Best-effort: a failed write never changes a score."""
    try:
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        (HISTORY_DIR / f"task-{index:04d}.json").write_text(json.dumps(record, indent=2))
    except Exception as exc:  # noqa: BLE001
        print(f"record write failed for task {index}: {exc}", file=sys.stderr)


CONDITION_KEYS = ("p", "n_train", "n_holdout", "k", "block_size", "rho", "support_size", "snr")


class SparseRegressionReferee(Referee):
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
            reference_error = holdout_mse(instance, reference_selection(instance))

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

            outcome = normalise_columns(instance, action) if not fault else fault
            if isinstance(outcome, str):
                reason, error, ratio = (fault or outcome), 0.0, 0.0
            else:
                reason = "scored"
                error = holdout_mse(instance, outcome)
                # Lower error is better, so the ratio inverts. Bounded above so one task
                # cannot carry the mean, and every task is required: a rejected task
                # contributes 0.0 rather than dropping out of the denominator.
                if error > 0.0 and np.isfinite(error):
                    ratio = min(MAX_RATIO, reference_error / error)
                else:
                    ratio = MAX_RATIO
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
                "regime": REGIME,
                "tasks": len(tasks),
                "scored": solved,
                "mean_ratio_to_reference": raw,
                "per_task": summary,
                "eval_time_in_seconds": time.monotonic() - started,
            },
        )


if __name__ == "__main__":
    SparseRegressionReferee().run()
