"""Sparse regression — best-subset linear regression under a hard feature budget.

Pick at most `k` of the `p` available features. The referee refits ordinary least
squares on the *training* split using only those features, and then measures mean
squared error on a large **held-out** split drawn from the same distribution. Lower is
better.

The held-out split is the whole point. Scored on the training split, the winning move is
to spend the budget on whichever `k` columns happen to absorb the most training noise,
which rewards overfitting and teaches nothing about feature selection. Scored out of
sample, the budget has to be spent on features that genuinely carry signal, which is the
classical best-subset problem.

Provenance: best-subset selection in linear regression — the classical model-selection
problem (Beale, Kendall & Mann 1967; Hocking & Leslie 1967; textbook treatment in
Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning*, ch. 3). Instances
use the standard synthetic design for this literature: a Gaussian design with blockwise
correlated features, a sparse coefficient vector, and additive Gaussian noise at a
controlled signal-to-noise ratio. No third party's scoring is reproduced here; the
objective is out-of-sample mean squared error, which is the standard way the problem is
evaluated.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..openkit import Challenge, Track, Verdict
from ..openkit.rng import derive, generator


@dataclass
class SparseRegressionInstance:
    """One regression instance.

    `X` / `y` are the training split and the only data the referee fits on. `X_holdout`
    / `y_holdout` are the scoring split, drawn independently from the same distribution
    from a separate sub-seed of the instance seed.

    The holdout is deliberately large (far larger than the training split), so its mean
    squared error is a low-variance estimate of population risk rather than a second
    small sample a solver could overfit. It is readable from the instance — in-process
    scoring makes real hiding impossible — and that is fine: a solver that selects
    against it is doing population-risk minimisation under a cardinality constraint,
    which is exactly the search this competition is paying for. What the holdout rules
    out is the degenerate alternative of chasing training residuals.
    """

    X: np.ndarray  # (n_train, p) float64
    y: np.ndarray  # (n_train,) float64
    X_holdout: np.ndarray  # (n_holdout, p) float64
    y_holdout: np.ndarray  # (n_holdout,) float64
    k: int
    noise_variance: float = 0.0
    support: tuple[int, ...] = field(default=())

    @property
    def p(self) -> int:
        return int(self.X.shape[1])

    @property
    def n_train(self) -> int:
        return int(self.X.shape[0])


def _ols_fit(X: np.ndarray, y: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """Least-squares coefficients on a subset of columns, tolerant of rank deficiency."""
    if columns.size == 0:
        return np.zeros(0, dtype=np.float64)
    sub = X[:, columns]
    coef, *_ = np.linalg.lstsq(sub, y, rcond=None)
    return coef


class SparseRegression(Challenge):
    name = "sparse_regression"
    summary = "Best-subset linear regression under a feature budget"
    provenance = (
        "Best-subset selection in linear regression (Beale, Kendall & Mann 1967; "
        "Hocking & Leslie 1967; Hastie, Tibshirani & Friedman, ESL ch. 3). Instances "
        "follow the standard synthetic design for this literature — blockwise correlated "
        "Gaussian features, sparse coefficients, controlled SNR — and are ours rather "
        "than any published benchmark's. Scoring is out-of-sample mean squared error on "
        "an independently drawn holdout; no third party's scoring is reproduced."
    )
    higher_is_better = False

    @property
    def tracks(self) -> list[Track]:
        return [
            Track(
                name="decoys-p80-k10",
                params={
                    "p": 80,
                    "n_train": 200,
                    "n_holdout": 2000,
                    "k": 10,
                    "block_size": 8,
                    "rho": 0.5,
                    "support_size": 10,
                    "snr": 8.0,
                    "regime": "decoys",
                },
                description=(
                    "Every signal feature ships with a near-duplicate decoy: same "
                    "direction, a little extra noise, no coefficient of its own. Plenty "
                    "of training rows and a clean signal, so the whole difficulty is "
                    "telling twins apart. The warm-up tier."
                ),
            ),
            Track(
                name="blocks-p150-k10",
                params={
                    "p": 150,
                    "n_train": 70,
                    "n_holdout": 2000,
                    "k": 10,
                    "block_size": 12,
                    "rho": 0.92,
                    "support_size": 10,
                    "snr": 10.0,
                    "regime": "blocks",
                },
                description=(
                    "Severe collinearity: blocks of twelve at rho=0.92, the true support "
                    "packed inside as few blocks as possible, and only seventy training "
                    "rows. Greedy forward selection commits early and cannot take it back."
                ),
            ),
            Track(
                name="wide-p400-k12",
                params={
                    "p": 400,
                    "n_train": 120,
                    "n_holdout": 2000,
                    "k": 12,
                    "block_size": 10,
                    "rho": 0.6,
                    "support_size": 12,
                    "snr": 6.0,
                    "regime": "wide",
                },
                description=(
                    "p far greater than n: 400 features, 120 training rows, blocks of "
                    "ten at moderate correlation. A screening regime, where the enemy "
                    "is the false positive that happens to track the noise. The hard tier."
                ),
            ),
        ]

    # ------------------------------------------------------------------ instances

    def generate_instance(self, seed: bytes, track: Track) -> SparseRegressionInstance:
        p = int(track.params["p"])
        n_train = int(track.params["n_train"])
        n_holdout = int(track.params["n_holdout"])
        k = int(track.params["k"])
        block_size = int(track.params["block_size"])
        rho = float(track.params["rho"])
        support_size = int(track.params["support_size"])
        snr = float(track.params["snr"])
        regime = str(track.params["regime"])

        # Independent sub-seeds, so changing how one structure is drawn does not move
        # every other structure of every historical instance.
        design_rng = generator(derive(seed, "design"))
        beta_rng = generator(derive(seed, "beta"))
        train_rng = generator(derive(seed, "train"))
        hold_rng = generator(derive(seed, "holdout"))

        chol = self._block_cholesky(p, block_size, rho)

        beta = np.zeros(p, dtype=np.float64)
        support = self._choose_support(beta_rng, p, block_size, support_size, regime)
        magnitudes = beta_rng.uniform(0.8, 1.6, size=support.size)
        signs = np.where(np.arange(support.size) % 2 == 0, 1.0, -1.0)
        beta[support] = magnitudes * signs

        decoy_of: dict[int, int] = {}
        if regime == "decoys":
            decoy_of = self._decoy_map(design_rng, p, support)

        def draw(rng: np.random.Generator, rows: int) -> np.ndarray:
            raw = rng.standard_normal((rows, p))
            X = raw @ chol.T
            for signal_col, decoy_col in decoy_of.items():
                # A twin of a signal column: same direction, a little extra noise, and
                # no coefficient of its own. Indistinguishable by marginal correlation.
                X[:, decoy_col] = X[:, signal_col] + 0.35 * rng.standard_normal(rows)
            return X

        X_train = draw(train_rng, n_train)
        X_hold = draw(hold_rng, n_holdout)

        signal_power = float(np.var(X_hold @ beta))
        noise_sd = float(np.sqrt(max(signal_power, 1e-12) / snr))

        y_train = X_train @ beta + noise_sd * train_rng.standard_normal(n_train)
        y_hold = X_hold @ beta + noise_sd * hold_rng.standard_normal(n_holdout)

        return SparseRegressionInstance(
            X=X_train,
            y=y_train,
            X_holdout=X_hold,
            y_holdout=y_hold,
            k=k,
            noise_variance=noise_sd**2,
            support=tuple(int(i) for i in support),
        )

    @staticmethod
    def _block_cholesky(p: int, block_size: int, rho: float) -> np.ndarray:
        """Cholesky factor of a block-diagonal AR(1) covariance.

        Within a block, corr(i, j) = rho^|i-j|; across blocks, zero. Built once per
        instance and reused for both splits so train and holdout share a distribution.
        """
        chol = np.zeros((p, p), dtype=np.float64)
        for start in range(0, p, block_size):
            stop = min(start + block_size, p)
            size = stop - start
            idx = np.arange(size)
            cov = rho ** np.abs(idx[:, None] - idx[None, :])
            chol[start:stop, start:stop] = np.linalg.cholesky(cov)
        return chol

    @staticmethod
    def _choose_support(
        rng: np.random.Generator, p: int, block_size: int, support_size: int, regime: str
    ) -> np.ndarray:
        """Place the true non-zero coefficients.

        In the `blocks` regime the support is packed into as few correlated blocks as
        possible, which is the configuration greedy forward selection handles worst: the
        first feature it takes drags in its whole block's correlation structure.
        Elsewhere the support is spread, so the difficulty comes from the dimension
        rather than from collinearity.
        """
        if regime == "blocks":
            n_blocks = max(1, p // block_size)
            chosen: list[int] = []
            block_order = rng.permutation(n_blocks)
            for block in block_order:
                start = int(block) * block_size
                stop = min(start + block_size, p)
                room = min(stop - start, support_size - len(chosen))
                picks = rng.choice(np.arange(start, stop), size=room, replace=False)
                chosen.extend(int(i) for i in picks)
                if len(chosen) >= support_size:
                    break
            return np.sort(np.array(chosen[:support_size], dtype=np.int64))
        return np.sort(rng.choice(p, size=support_size, replace=False).astype(np.int64))

    @staticmethod
    def _decoy_map(rng: np.random.Generator, p: int, support: np.ndarray) -> dict[int, int]:
        """Assign each signal feature an unused column to act as its near-duplicate."""
        free = [i for i in range(p) if i not in set(int(s) for s in support)]
        order = rng.permutation(len(free))
        mapping: dict[int, int] = {}
        for rank, signal_col in enumerate(int(s) for s in support):
            if rank >= len(free):
                break
            mapping[signal_col] = int(free[int(order[rank])])
        return mapping

    # ------------------------------------------------------------------ contract

    def verify(self, instance: SparseRegressionInstance, solution) -> Verdict:
        """Accept a list of feature indices or a 0/1 mask of length p. Never raises."""
        try:
            columns = self._as_columns(instance, solution)
        except ValueError as exc:
            return Verdict.reject(str(exc))
        except Exception as exc:  # noqa: BLE001 - submissions are hostile
            return Verdict.reject(f"unreadable solution: {type(exc).__name__}: {exc}")
        if columns.size > instance.k:
            return Verdict.reject(f"over budget: {columns.size} features > k={instance.k}")
        return Verdict.ok()

    def score(self, instance: SparseRegressionInstance, solution) -> float:
        """Held-out mean squared error of OLS refit on the training split.

        Coefficients come from the training split only. The error is measured on the
        holdout, which the fit never saw.
        """
        columns = self._as_columns(instance, solution)
        if columns.size == 0:
            return float(np.mean(instance.y_holdout**2))
        coef = _ols_fit(instance.X, instance.y, columns)
        residual = instance.y_holdout - instance.X_holdout[:, columns] @ coef
        value = float(np.mean(residual**2))
        if not np.isfinite(value):
            # A pathological selection can make lstsq blow up; report a large finite
            # error rather than an inf that would poison the round's mean.
            return float(np.mean(instance.y_holdout**2)) * 1e3
        return value

    def baseline(self, instance: SparseRegressionInstance) -> np.ndarray:
        """Forward stepwise selection — the textbook greedy, done properly.

        At each step the candidate columns are orthogonalised against everything already
        selected, and the column giving the largest reduction in training residual sum of
        squares is taken. That is the standard algorithm, not a straw man: it is what a
        competent practitioner reaches for, and on uncorrelated designs it is close to
        optimal. It loses on correlated designs because it never reconsiders an early
        pick.
        """
        X, y, k = instance.X, instance.y, instance.k
        n, p = X.shape
        norms = np.linalg.norm(X, axis=0)
        usable = norms > 1e-12

        selected: list[int] = []
        basis = np.zeros((n, 0), dtype=np.float64)
        residual = y.astype(np.float64).copy()

        for _ in range(min(k, p)):
            candidates = X.copy()
            if basis.shape[1]:
                candidates = candidates - basis @ (basis.T @ candidates)
            cand_norm2 = np.einsum("ij,ij->j", candidates, candidates)
            gain = np.zeros(p, dtype=np.float64)
            live = usable & (cand_norm2 > 1e-10)
            if not np.any(live):
                break
            proj = candidates.T @ residual
            gain[live] = proj[live] ** 2 / cand_norm2[live]
            gain[selected] = -np.inf
            best = int(np.argmax(gain))
            if not np.isfinite(gain[best]) or gain[best] <= 0.0:
                break
            direction = candidates[:, best] / np.sqrt(cand_norm2[best])
            basis = np.column_stack([basis, direction])
            residual = residual - direction * float(direction @ residual)
            selected.append(best)

        return np.array(sorted(selected), dtype=np.int64)

    def describe_instance(self, instance: SparseRegressionInstance) -> dict:
        return {
            "p": instance.p,
            "n_train": instance.n_train,
            "n_holdout": int(instance.X_holdout.shape[0]),
            "k": instance.k,
            "noise_variance": round(instance.noise_variance, 6),
        }

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _as_columns(instance: SparseRegressionInstance, solution) -> np.ndarray:
        """Normalise a submission into a sorted array of unique column indices."""
        if solution is None:
            raise ValueError("solution is None")
        if isinstance(solution, (str, bytes, bytearray, int, float, bool, dict, set)):
            raise ValueError(f"solution must be a sequence of indices, got {type(solution).__name__}")

        array = np.asarray(solution)
        if array.dtype == object:
            raise ValueError("solution must be a flat numeric sequence")
        if array.ndim != 1:
            raise ValueError(f"solution must be 1-D, got shape {array.shape}")
        if array.size == 0:
            return np.array([], dtype=np.int64)
        if not np.issubdtype(array.dtype, np.number) or np.issubdtype(array.dtype, np.complexfloating):
            raise ValueError(f"solution must be real-numeric, got dtype {array.dtype}")
        if not np.all(np.isfinite(array)):
            raise ValueError("solution contains NaN or infinity")

        unique = np.unique(array)
        if array.size == instance.p and np.all(np.isin(unique, (0, 1))):
            return np.flatnonzero(array.astype(np.int64)).astype(np.int64)

        if not np.all(array == np.floor(array)):
            raise ValueError("index list must contain integers")
        indices = array.astype(np.int64)
        if indices.size != np.unique(indices).size:
            raise ValueError("index list contains duplicates")
        if int(indices.min()) < 0 or int(indices.max()) >= instance.p:
            raise ValueError(f"index out of range [0, {instance.p})")
        return np.sort(indices)


#: Hard caps on the reference solver's search. The audit runs it over five instances,
#: so an unbounded local search here is how an audit ends up hanging for ten minutes.
STRONGER_FOLDS = 5
STRONGER_MAX_PASSES = 4
STRONGER_MAX_CANDIDATES = 50


def stronger_solver(instance: SparseRegressionInstance) -> np.ndarray:
    """Forward stepwise, then cross-validated swap local search — the headroom proof.

    Not shipped to miners. Two things the baseline cannot do:

    * it reconsiders early picks, offering every selected feature against the most
      promising unselected ones and taking any swap that helps;
    * it judges a swap by five-fold cross-validation *inside the training split*, not by
      training residual sum of squares. That distinction is load-bearing. Training RSS
      falls monotonically as the fit chases noise, so a swap search driven by it is an
      overfitting machine and loses on the holdout as often as it wins. Cross-validation
      estimates out-of-sample error, which is what the referee actually measures.

    The holdout is never read here. A reference solver that tuned against the scoring
    split would prove nothing about whether the competition has real headroom in it.
    """
    challenge = SparseRegression()
    X, y, k = instance.X, instance.y, instance.k
    selected = [int(i) for i in challenge.baseline(instance)]
    if not selected:
        return np.array([], dtype=np.int64)

    n = X.shape[0]
    indices = np.arange(n)
    folds = [np.asarray(part) for part in np.array_split(indices, STRONGER_FOLDS)]

    def cv_error(columns: list[int]) -> float:
        cols = np.array(sorted(columns), dtype=np.int64)
        total = 0.0
        for test in folds:
            train = np.setdiff1d(indices, test, assume_unique=True)
            coef = _ols_fit(X[train], y[train], cols)
            resid = y[test] - X[test][:, cols] @ coef
            total += float(resid @ resid)
        return total

    def candidate_pool() -> list[int]:
        """The unselected columns most correlated with the current residual.

        Recomputed each pass: once a swap lands, what the remaining budget should be
        spent on changes, and a pool frozen at the greedy solution goes stale.
        """
        coef = _ols_fit(X, y, np.array(sorted(selected), dtype=np.int64))
        residual = y - X[:, sorted(selected)] @ coef
        strength = np.abs(X.T @ residual)
        strength[selected] = -np.inf
        return [int(i) for i in np.argsort(-strength)[:STRONGER_MAX_CANDIDATES]]

    current = cv_error(selected)
    pool = candidate_pool()

    for _ in range(STRONGER_MAX_PASSES):
        improved = False
        for position in range(len(selected)):
            out = selected[position]
            best_in, best_error = None, current
            for cand in pool:
                if cand in selected:
                    continue
                trial = list(selected)
                trial[position] = cand
                value = cv_error(trial)
                if value < best_error - 1e-9:
                    best_in, best_error = cand, value
            if best_in is not None:
                selected[position] = best_in
                current = best_error
                improved = True
                if out not in pool:
                    pool.append(out)
        pool = candidate_pool()
        if not improved:
            break

    return np.array(sorted(set(selected))[:k], dtype=np.int64)
