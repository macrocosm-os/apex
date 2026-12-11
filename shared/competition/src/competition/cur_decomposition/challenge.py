"""CUR decomposition — pick k actual columns and k actual rows of a matrix.

A CUR decomposition approximates a matrix by a product of three factors, two of which
are made of *actual columns and rows of the original matrix* rather than abstract
singular vectors. That interpretability is the whole point: the factors keep the units
and the sparsity of the data. The cost is that CUR is strictly worse than the truncated
SVD at the same rank, and how much worse depends entirely on which columns and rows you
pick. Picking them is the competition.

Given the selection, the optimal middle factor is known in closed form
(``U = C^+ A R^+``), so the objective collapses to a pure subset-selection problem:

    error(cols, rows) = || A - P_C A P_R ||_F / || A ||_F

where ``P_C`` projects onto the span of the chosen columns and ``P_R`` onto the span of
the chosen rows. Lower is better.

Instances are generated with controlled spectral decay and a noise floor, so
leverage-score sampling — the standard algorithm — is genuinely good, and genuinely
beatable. A pure low-rank instance would be won by anything that finds the right rank;
a pure noise instance would make every selection equivalent. The interesting regime is
in between and that is where these instances sit.

Provenance: CUR matrix decomposition (Mahoney & Drineas, "CUR matrix decompositions for
improved data analysis", PNAS 2009); featured as a challenge on The Innovation Game
(tig-foundation/tig-monorepo, challenge c009, MIT licensed). The instance generator and
the relative-Frobenius objective here are the standard formulation, written from the
published problem statement rather than copied from TIG's generator or scoring code.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import qr

from ..openkit import Challenge, Track, Verdict
from ..openkit.rng import derive, generator

#: Hard ceiling on the swap trials `stronger_solver` may spend on one instance.
#: The audit scores it over five instances, so an unbudgeted search reads as a hang.
MAX_SWAP_EVALUATIONS = 1200


@dataclass(frozen=True)
class CURInstance:
    matrix: np.ndarray  # (m, n) float64
    k: int  # columns to select, and rows to select
    frobenius: float  # ||A||_F, cached so score() never recomputes it

    @property
    def m(self) -> int:
        return int(self.matrix.shape[0])

    @property
    def n(self) -> int:
        return int(self.matrix.shape[1])


def _orthonormal(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    """A deterministic orthonormal basis of `cols` directions in R^rows."""
    gaussian = rng.standard_normal((rows, cols))
    q, r = np.linalg.qr(gaussian)
    # Fix the sign convention so the basis is a function of the draw alone and not of
    # LAPACK's internal choices, which are not guaranteed stable across builds.
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1.0
    return q * signs


def _column_space(block: np.ndarray) -> np.ndarray:
    """Orthonormal basis for the column space of `block`, rank-deficiency tolerated."""
    q, r = np.linalg.qr(block)
    diag = np.abs(np.diag(r))
    if diag.size == 0:
        return q[:, :0]
    keep = diag > max(block.shape) * np.finfo(np.float64).eps * diag.max()
    return q[:, keep]


class CURDecomposition(Challenge):
    name = "cur_decomposition"
    summary = "CUR decomposition: choose k columns and k rows minimising reconstruction error"
    provenance = (
        "CUR matrix decomposition (Mahoney & Drineas, PNAS 2009); featured as TIG "
        "challenge c009 (tig-foundation/tig-monorepo, MIT). Standard relative-Frobenius "
        "formulation with our own spectral-decay instance generator — not a faithful "
        "reproduction of TIG's scoring."
    )
    higher_is_better = False

    @property
    def tracks(self) -> list[Track]:
        return [
            Track(
                name="fast-decay-120x160",
                params={"m": 120, "n": 160, "k": 10, "alpha": 0.9, "noise": 0.03, "spikes": 6},
                description=(
                    "A small matrix with a clean low-rank core, a few spiked columns, "
                    "and only ten picks on each axis. Small enough to search hard, so "
                    "the margin here is in how well a solver trades coverage against "
                    "redundancy rather than in how much compute it can spend."
                ),
            ),
            Track(
                name="coherent-250x300",
                params={"m": 250, "n": 300, "k": 20, "alpha": 0.8, "noise": 0.03, "spikes": 6},
                description=(
                    "Mid-size, slower decay, and a handful of spiked columns that carry "
                    "outsized leverage without carrying outsized information. Scoring by "
                    "leverage alone wastes picks on the spikes."
                ),
            ),
            Track(
                name="heavy-tail-400x500",
                params={"m": 400, "n": 500, "k": 30, "alpha": 0.45, "noise": 0.05, "spikes": 12},
                description=(
                    "Large, heavy-tailed spectrum with a high noise floor: no rank-30 "
                    "subspace explains much, so the selection has to trade coverage "
                    "against redundancy across both axes at once. The hard tier."
                ),
            ),
        ]

    def generate_instance(self, seed: bytes, track: Track) -> CURInstance:
        m = int(track.params["m"])
        n = int(track.params["n"])
        k = int(track.params["k"])
        alpha = float(track.params["alpha"])
        noise = float(track.params["noise"])
        spikes = int(track.params["spikes"])

        # Independent sub-seeds per structure: changing how the noise is drawn must not
        # also change the signal subspace of every historical instance.
        u_rng = generator(derive(seed, "left-basis"))
        v_rng = generator(derive(seed, "right-basis"))
        n_rng = generator(derive(seed, "noise"))
        s_rng = generator(derive(seed, "spikes"))

        rank = min(m, n)
        left = _orthonormal(u_rng, m, rank)
        right = _orthonormal(v_rng, n, rank)
        spectrum = (np.arange(1, rank + 1, dtype=np.float64)) ** (-alpha)

        matrix = (left * spectrum) @ right.T
        matrix += noise * spectrum[0] * n_rng.standard_normal((m, n))

        # Spiked columns: large norm, little shared structure. They dominate the
        # leverage scores of a truncated SVD while explaining almost nothing of the
        # rest of the matrix, which is exactly the trap a good selection has to avoid.
        if spikes > 0:
            targets = s_rng.choice(n, size=min(spikes, n), replace=False)
            scale = 3.0 * spectrum[0]
            matrix[:, targets] += scale * n_rng.standard_normal((m, targets.size))

        frobenius = float(np.linalg.norm(matrix, "fro"))
        return CURInstance(matrix=matrix, k=k, frobenius=frobenius)

    def verify(self, instance: CURInstance, solution) -> Verdict:
        try:
            self._as_selection(instance, solution)
        except ValueError as exc:
            return Verdict.reject(str(exc))
        return Verdict.ok()

    def score(self, instance: CURInstance, solution) -> float:
        cols, rows = self._as_selection(instance, solution)
        matrix = instance.matrix

        qc = _column_space(matrix[:, cols])
        qr_basis = _column_space(matrix[rows, :].T)

        # ||A - P_C A P_R||_F, formed without ever materialising an m-by-m projector.
        projected = qc @ (qc.T @ matrix) if qc.shape[1] else np.zeros_like(matrix)
        projected = (projected @ qr_basis) @ qr_basis.T if qr_basis.shape[1] else np.zeros_like(matrix)
        residual = float(np.linalg.norm(matrix - projected, "fro"))
        denominator = instance.frobenius if instance.frobenius > 0 else 1.0
        return residual / denominator

    def baseline(self, instance: CURInstance) -> dict:
        """Deterministic top-k leverage-score selection — the textbook algorithm.

        Rank-k leverage scores are the standard CUR selection rule and they are a real
        algorithm, not a straw man: they are provably within a constant factor of the
        best rank-k approximation under sampling. Taking the top k deterministically,
        rather than sampling proportionally, is the stronger of the two standard
        variants, so the bar a miner has to clear is the better textbook answer.
        """
        matrix = instance.matrix
        k = instance.k
        # Economy SVD truncated to k: the leverage scores only need the top-k subspaces.
        left, _, right_t = np.linalg.svd(matrix, full_matrices=False)
        left_k = left[:, :k]
        right_k = right_t[:k, :]

        column_leverage = np.einsum("ij,ij->j", right_k, right_k)
        row_leverage = np.einsum("ij,ij->i", left_k, left_k)

        cols = np.sort(np.argsort(-column_leverage, kind="stable")[:k])
        rows = np.sort(np.argsort(-row_leverage, kind="stable")[:k])
        return {"columns": cols.astype(np.int64), "rows": rows.astype(np.int64)}

    def describe_instance(self, instance: CURInstance) -> dict:
        return {"m": instance.m, "n": instance.n, "k": instance.k}

    @staticmethod
    def _as_selection(instance: CURInstance, solution) -> tuple[np.ndarray, np.ndarray]:
        """Normalise a submission into (column indices, row indices).

        Accepts a mapping with ``columns``/``rows`` keys, or any two-element sequence
        holding the two index lists in that order. Both forms are natural to write and
        rejecting a correct answer over its encoding would waste a submission fee.
        """
        if isinstance(solution, dict):
            missing = {"columns", "rows"} - set(solution.keys())
            if missing:
                raise ValueError(f"missing key(s): {sorted(missing)}")
            raw_cols, raw_rows = solution["columns"], solution["rows"]
        elif isinstance(solution, (str, bytes, int, float, bool, np.generic)) or solution is None:
            raise ValueError(f"solution must be a mapping or a pair, got {type(solution).__name__}")
        else:
            try:
                parts = list(solution)
            except TypeError as exc:
                raise ValueError(f"solution is not iterable: {exc}") from exc
            if len(parts) != 2:
                raise ValueError(f"solution must hold exactly two index lists, got {len(parts)}")
            raw_cols, raw_rows = parts[0], parts[1]

        cols = CURDecomposition._as_indices(raw_cols, instance.n, instance.k, "columns")
        rows = CURDecomposition._as_indices(raw_rows, instance.m, instance.k, "rows")
        return cols, rows

    @staticmethod
    def _as_indices(raw, upper: int, k: int, label: str) -> np.ndarray:
        if raw is None:
            raise ValueError(f"{label} is None")
        if isinstance(raw, (str, bytes, dict)):
            raise ValueError(f"{label} must be a sequence of indices, got {type(raw).__name__}")
        try:
            array = np.asarray(raw)
        except Exception as exc:  # noqa: BLE001 - ragged input raises assorted types
            raise ValueError(f"{label} is not array-like: {exc}") from exc
        if array.dtype == object:
            raise ValueError(f"{label} is ragged or non-numeric")
        if array.ndim != 1:
            raise ValueError(f"{label} must be 1-D, got shape {array.shape}")
        if not np.issubdtype(array.dtype, np.number) or np.issubdtype(array.dtype, np.complexfloating):
            raise ValueError(f"{label} must be real numeric, got dtype {array.dtype}")
        if array.size == 0:
            raise ValueError(f"{label} is empty; select between 1 and {k} indices")
        if array.size > k:
            raise ValueError(f"{label} holds {array.size} indices, over the budget of {k}")
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{label} contains NaN or infinity")
        if not np.all(array == np.floor(array)):
            raise ValueError(f"{label} must contain integers")
        indices = array.astype(np.int64)
        if np.unique(indices).size != indices.size:
            raise ValueError(f"{label} contains duplicate indices")
        if indices.min() < 0 or indices.max() >= upper:
            raise ValueError(f"{label} index out of range [0, {upper})")
        return np.sort(indices)


def stronger_solver(instance: CURInstance) -> dict:
    """Pivoted-QR selection, then greedy swap refinement on both axes.

    Not shipped to miners. Rank-revealing QR picks columns that are mutually
    well-conditioned rather than individually energetic, which is precisely the
    weakness of top-k leverage scores; the swap pass then buys back the interaction
    between the two axes, which neither rule sees on its own. It exists so `audit` can
    show the baseline has room above it.

    The swap pass is budgeted explicitly. Each trial costs a pair of QRs over the whole
    matrix, so an unbudgeted sweep is quadratic in `k` times the pool size and the hard
    track alone ran for half a minute per instance — multiplied by the five instances
    the audit's headroom check scores, that is the difference between an audit that
    returns and one that looks hung. `MAX_SWAP_EVALUATIONS` caps the trials; the pivot
    order already ranks the candidates, so the budget is spent on the ones that matter
    and truncating the tail costs very little quality.
    """
    challenge = CURDecomposition()
    matrix = instance.matrix
    k = instance.k

    _, _, col_pivots = qr(matrix, mode="economic", pivoting=True)
    _, _, row_pivots = qr(matrix.T, mode="economic", pivoting=True)
    cols = [int(i) for i in col_pivots[:k]]
    rows = [int(i) for i in row_pivots[:k]]

    evaluations = 0

    def value(c: list[int], r: list[int]) -> float:
        nonlocal evaluations
        evaluations += 1
        return challenge.score(
            instance,
            {"columns": np.array(sorted(c), dtype=np.int64), "rows": np.array(sorted(r), dtype=np.int64)},
        )

    best = value(cols, rows)

    # Candidate pool kept to the next few pivots: a full sweep over every column is
    # quadratic in n and buys little, since the pivot order already ranks them. The
    # pool shrinks as k grows so the per-pass cost stays roughly flat across tracks.
    pool_depth = max(1, min(3 * k, MAX_SWAP_EVALUATIONS // max(1, 4 * k)))
    col_pool = [int(i) for i in col_pivots[k : min(len(col_pivots), k + pool_depth)]]
    row_pool = [int(i) for i in row_pivots[k : min(len(row_pivots), k + pool_depth)]]

    for _ in range(2):
        improved = False
        for position in range(k):
            if evaluations >= MAX_SWAP_EVALUATIONS:
                break
            for candidate in col_pool:
                if candidate in cols or evaluations >= MAX_SWAP_EVALUATIONS:
                    continue
                trial = list(cols)
                trial[position] = candidate
                score = value(trial, rows)
                if score < best - 1e-12:
                    best, cols = score, trial
                    improved = True
        for position in range(k):
            if evaluations >= MAX_SWAP_EVALUATIONS:
                break
            for candidate in row_pool:
                if candidate in rows or evaluations >= MAX_SWAP_EVALUATIONS:
                    continue
                trial = list(rows)
                trial[position] = candidate
                score = value(cols, trial)
                if score < best - 1e-12:
                    best, rows = score, trial
                    improved = True
        if not improved or evaluations >= MAX_SWAP_EVALUATIONS:
            break

    return {
        "columns": np.array(sorted(cols), dtype=np.int64),
        "rows": np.array(sorted(rows), dtype=np.int64),
    }
