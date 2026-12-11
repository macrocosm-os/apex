"""Lattice reduction — find a short vector in a random lattice.

A lattice is the set of all integer combinations of a basis. The Shortest Vector
Problem asks for a nonzero lattice vector of minimal Euclidean norm; it is NP-hard
under randomised reductions, it is the hardness assumption underneath most
post-quantum cryptography, and the practical algorithms for it — LLL, BKZ, sieving —
are an active research area rather than a settled one.

This competition uses **q-ary knapsack lattices**, the family the SVP challenge calls
random lattices (Goldstein & Mayer). For a modulus `q` and multipliers
`a_1, ..., a_{n-1}` drawn uniformly from `[1, q)`, the basis is

    b_0 = (q, 0, 0, ..., 0)
    b_i = (a_i, 0, ..., 1, ..., 0)      the 1 in position i

so the lattice has determinant exactly `q`, and membership has a closed form:

    v is in L   <=>   v_0  ==  sum_{i>=1} v_i * a_i   (mod q)

which is what `verify` checks, in exact Python integer arithmetic. That closed form is
the reason this family was chosen: the verifier can reject a vector that is merely
short without being in the lattice, in microseconds and without a linear solve.

Scores are normalised by the **Gaussian heuristic**

    GH(L) = sqrt(n / (2*pi*e)) * det(L)^(1/n)

the expected length of the shortest vector in a random lattice of that determinant.
Reporting `||v|| / GH` rather than `||v||` makes tracks of different dimension
comparable and keeps the number interpretable: around 1.0 is as good as the lattice
is likely to allow, and LLL typically lands above it. **Lower is better.**

Provenance: the reduction algorithm the baseline implements is LLL — A. K. Lenstra,
H. W. Lenstra Jr. and L. Lovasz, "Factoring polynomials with rational coefficients",
Mathematische Annalen 261 (1982), 515-534. The instance family follows Goldstein &
Mayer, "On the equidistribution of Hecke points" (2003), as used by the TU Darmstadt
SVP Challenge. The baseline's exact integer stage follows de Weger's integral
formulation of LLL. No third party's code is reproduced.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..openkit import Challenge, Track, Verdict
from ..openkit.rng import derive, generator

#: Largest absolute entry a submitted vector may contain. Bounds the work in the
#: membership check and keeps the squared norm representable as a float. It sits well
#: above the largest modulus any track uses, so every row of the supplied basis is
#: itself admissible; any genuinely short vector is many orders of magnitude inside it.
MAX_ENTRY = 1 << 160

#: Iteration caps. Both stages of the baseline converge far below these; the caps exist
#: so that a pathological instance cannot turn into an unbounded loop in the referee.
FLOAT_LLL_MAX_STEPS = 100_000
EXACT_LLL_MAX_STEPS = 400_000

#: Reference-solver budget. Named, and small enough that the audit's headroom check
#: finishes inside the per-instance limit on two cores.
STRONGER_SAMPLE_ROUNDS = 6
STRONGER_SAMPLE_WIDTH = 10
STRONGER_RESTARTS = 4

_LLL_DELTA_NUM = 99
_LLL_DELTA_DEN = 100


@dataclass(frozen=True)
class LatticeInstance:
    """A q-ary knapsack lattice.

    Stored as plain Python integers rather than numpy arrays: `q` reaches 2**88 on the
    hardest track, and every arithmetic step in the verifier must be exact.
    """

    n: int
    q: int
    multipliers: tuple[int, ...]  # a_1 .. a_{n-1}
    basis: tuple[tuple[int, ...], ...]  # (n, n)
    gaussian_heuristic: float


def _gaussian_heuristic(n: int, determinant: int) -> float:
    return math.sqrt(n / (2.0 * math.pi * math.e)) * math.exp(math.log(determinant) / n)


def _norm(vector) -> float:
    return math.sqrt(float(sum(int(x) * int(x) for x in vector)))


# --------------------------------------------------------------------------------------
# LLL, in two stages.
# --------------------------------------------------------------------------------------


def _float_lll(basis: list[list[int]], delta: float = 0.99) -> list[list[int]]:
    """Floating-point LLL: fast, and used only to pull the magnitudes down.

    The starting basis has entries of size `q`, which on the harder tracks is far past
    what a float64 Gram-Schmidt can represent accurately, so this stage is **not**
    trusted to produce an LLL-reduced basis. It is trusted only to produce a basis with
    small entries, which it does reliably, and which makes the exact stage below cheap:
    the integral LLL's intermediate quantities are determinants of Gram matrices, and
    running it on the raw basis would mean arithmetic on numbers thousands of bits wide.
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
    genuinely LLL-reduced basis with delta = 99/100 — no floating-point Gram-Schmidt,
    no silent loss of reducedness in high dimension. Run after `_float_lll` it is cheap,
    because the entries it sees are already small.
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

    def reduce_against(k: int, l: int) -> None:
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
            for l in range(k - 2, -1, -1):
                reduce_against(k, l)
            k += 1
    return work


def _reduce(basis) -> list[list[int]]:
    return _exact_lll(_float_lll([list(row) for row in basis]))


def _shortest_row(rows: list[list[int]]) -> list[int]:
    best, best_norm = None, math.inf
    for row in rows:
        if not any(row):
            continue
        length = _norm(row)
        if length < best_norm:
            best, best_norm = row, length
    # A basis of a full-rank lattice always has a nonzero row, so `best` is never None.
    return list(best) if best is not None else [0] * len(rows)


class LatticeReduction(Challenge):
    name = "lattice_reduction"
    summary = "Short vectors in random q-ary lattices, scored against the Gaussian heuristic"
    provenance = (
        "LLL — Lenstra, Lenstra & Lovasz, Math. Ann. 261 (1982), 515-534. Instance "
        "family: q-ary knapsack (Goldstein & Mayer 2003) random lattices, as used by "
        "the TU Darmstadt SVP Challenge. Exact stage follows de Weger's integral LLL. "
        "No third party's code is reproduced."
    )
    higher_is_better = False

    @property
    def tracks(self) -> list[Track]:
        return [
            Track(
                name="n40-q2e64",
                params={"n": 40, "q_bits": 64},
                description=(
                    "Dimension 40 at only 1.6 bits of modulus per dimension: a dense "
                    "lattice, where short vectors are plentiful and have small entries. "
                    "The warm-up tier, and the one where exhaustive methods over a "
                    "reduced basis are most affordable."
                ),
            ),
            Track(
                name="n44-q2e92",
                params={"n": 44, "q_bits": 92},
                description=(
                    "Dimension 44 at 2.1 bits of modulus per dimension — sparse rather "
                    "than merely bigger. The determinant per dimension is far larger, "
                    "so short vectors are rare and have large entries, and the methods "
                    "that pay off differ from the dense track. That is why it is its "
                    "own board rather than a second size of the first."
                ),
            ),
            Track(
                name="n58-q2e116",
                params={"n": 58, "q_bits": 116},
                description=(
                    "Dimension 58, modulus near 2^116. LLL's approximation factor grows "
                    "exponentially in the dimension, so the gap between a reduced basis "
                    "and a genuinely short vector is widest here — and the cost of "
                    "closing it bites hardest. The research tier."
                ),
            ),
        ]

    def generate_instance(self, seed: bytes, track: Track) -> LatticeInstance:
        n = int(track.params["n"])
        q_bits = int(track.params["q_bits"])

        q_rng = generator(derive(seed, "modulus"))
        a_rng = generator(derive(seed, "multipliers"))

        # An odd modulus near 2^q_bits. Drawn rather than fixed so two tracks of the
        # same dimension would still be different competitions, and so a miner cannot
        # precompute against one modulus.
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

        return LatticeInstance(
            n=n,
            q=q,
            multipliers=tuple(multipliers),
            basis=tuple(tuple(row) for row in basis),
            gaussian_heuristic=_gaussian_heuristic(n, q),
        )

    def verify(self, instance: LatticeInstance, solution) -> Verdict:
        try:
            vector = self._as_vector(instance, solution)
        except ValueError as exc:
            return Verdict.reject(str(exc))

        if not any(vector):
            return Verdict.reject("the zero vector is not a solution: a lattice vector must be nonzero")

        # Membership. v is in L exactly when v_0 == sum_{i>=1} v_i * a_i (mod q), which
        # is the defining congruence of this basis. Python integers, so this is exact
        # for any entry the range check above admits.
        residue = 0
        for coefficient, multiplier in zip(vector[1:], instance.multipliers):
            residue += coefficient * multiplier
        if (vector[0] - residue) % instance.q != 0:
            return Verdict.reject(
                "vector is not in the lattice: "
                "v[0] - sum(v[i] * a[i]) is not divisible by q"
            )
        return Verdict.ok()

    def score(self, instance: LatticeInstance, solution) -> float:
        """Euclidean norm, divided by the Gaussian heuristic. Lower is better."""
        vector = self._as_vector(instance, solution)
        return _norm(vector) / instance.gaussian_heuristic

    def baseline(self, instance: LatticeInstance):
        """LLL, run in two stages, returning the shortest row of the reduced basis.

        Not a straw man: LLL is the algorithm every lattice toolkit starts from, it is
        run here to its genuine fixed point with delta = 99/100 under exact integer
        arithmetic, and it reports the best of all `n` reduced rows rather than only
        `b_0`. Beating it means doing something LLL does not do — block reduction,
        enumeration, or sampling — not running LLL harder, because LLL has converged.
        """
        return _shortest_row(_reduce(instance.basis))

    def describe_instance(self, instance: LatticeInstance) -> dict:
        return {
            "n": instance.n,
            "q_bits": instance.q.bit_length(),
            "gaussian_heuristic": instance.gaussian_heuristic,
        }

    @staticmethod
    def _as_vector(instance: LatticeInstance, solution) -> list[int]:
        """Normalise a submission into a list of `n` exact Python integers."""
        if solution is None:
            raise ValueError("solution is None")
        if isinstance(solution, (str, bytes, int, float, bool)):
            raise ValueError(f"solution must be a sequence of {instance.n} integers")

        if isinstance(solution, (list, tuple)) and all(isinstance(x, int) for x in solution):
            # The natural Python form, and the only one that survives entries beyond
            # 2**63 without going through a numpy integer type that cannot hold them.
            values = [int(x) for x in solution]
            if len(values) != instance.n:
                raise ValueError(f"solution must have {instance.n} entries, got {len(values)}")
            if any(abs(x) > MAX_ENTRY for x in values):
                raise ValueError("entries must lie in [-2**160, 2**160]")
            return values

        try:
            array = np.asarray(solution)
        except Exception as exc:  # noqa: BLE001 - attacker-controlled input
            raise ValueError(f"solution could not be read as an array: {exc}") from None

        # dtype.kind, not np.issubdtype(..., np.number): timedelta64 is a subclass of
        # signedinteger and would pass that test, then raise below.
        if array.dtype.kind not in "biuf":
            raise ValueError(f"solution must be numeric, got dtype {array.dtype}")
        if array.ndim != 1:
            raise ValueError(f"solution must be 1-D, got shape {array.shape}")
        if array.size != instance.n:
            raise ValueError(f"solution must have {instance.n} entries, got {array.size}")
        if array.dtype.kind == "f" and not np.all(np.isfinite(array)):
            raise ValueError("solution contains NaN or infinity")
        if not np.all(array == np.floor(array)):
            raise ValueError("solution entries must be integers")
        # Range-checked before any conversion: a uint64 near its maximum would otherwise
        # wrap into a small-looking signed value.
        if array.min() < -MAX_ENTRY or array.max() > MAX_ENTRY:
            raise ValueError("entries must lie in [-2**160, 2**160]")
        return [int(x) for x in array.tolist()]




def _gram_schmidt(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Float64 Gram-Schmidt of an already-reduced basis.

    Safe in float here, unlike on the raw basis: by the time this runs the entries are
    small, and the result is used only to *propose* candidate vectors. Every candidate
    is rebuilt and scored in exact integer arithmetic before it is returned.
    """
    n = rows.shape[0]
    ortho = np.zeros((n, n), dtype=np.float64)
    norms = np.zeros(n, dtype=np.float64)
    for i in range(n):
        residual = rows[i].copy()
        for j in range(i):
            if norms[j] > 0.0:
                residual = residual - (float(rows[i] @ ortho[j]) / norms[j]) * ortho[j]
        ortho[i] = residual
        norms[i] = float(residual @ residual)
    return ortho, norms


def _sampling_round(reduced: list[list[int]], indices: list[int]) -> list[int] | None:
    """One round of sampling reduction (Schnorr's random sampling, Babai-corrected).

    Take every nonzero combination in {-1, 0, 1} over the `w` chosen basis vectors,
    then run Babai's nearest-plane algorithm on each candidate against the *other*
    basis vectors to pull it back towards the origin. Returning the shortest.

    This is the step that distinguishes the reference solver from the baseline, and it
    is not LLL with a larger budget — LLL has converged. Raw combinations of a reduced
    basis are long and useless (measured: zero improvement); it is the nearest-plane
    correction afterwards that makes them short. The whole batch is carried through the
    correction as one float64 matrix, which is what makes it affordable on two cores.
    """
    n = len(reduced)
    width = len(indices)
    rows = np.array([[float(x) for x in row] for row in reduced], dtype=np.float64)
    ortho, norms = _gram_schmidt(rows)

    exponents = np.arange(width)
    grid = ((np.arange(3**width)[:, None] // (3**exponents)) % 3) - 1
    grid = grid[np.abs(grid).sum(axis=1) > 0]

    coefficients = np.zeros((grid.shape[0], n), dtype=np.float64)
    coefficients[:, indices] = grid
    candidates = coefficients @ rows

    chosen = set(indices)
    for i in range(n - 1, -1, -1):
        if i in chosen or norms[i] <= 0.0:
            continue
        step = np.round((candidates @ ortho[i]) / norms[i])
        candidates -= step[:, None] * rows[i]
        coefficients[:, i] -= step

    lengths = (candidates * candidates).sum(axis=1)
    lengths[lengths == 0.0] = math.inf
    winner = int(np.argmin(lengths))
    if not math.isfinite(lengths[winner]):
        return None

    # Rebuilt exactly. The float search only proposes; integers decide.
    exact = [0] * n
    for coefficient, row in zip(coefficients[winner], reduced):
        coefficient = int(coefficient)
        if coefficient:
            for t in range(n):
                exact[t] += coefficient * row[t]
    return exact if any(exact) else None


def _random_unimodular_mix(rows: list[list[int]], rng) -> list[list[int]]:
    """Shear a basis by a random unimodular transform. The lattice is unchanged."""
    n = len(rows)
    order = [int(i) for i in rng.permutation(n)]
    mixed = [rows[i][:] for i in order]
    pairs = rng.integers(0, n, size=(n, 2))
    coefficients = rng.integers(-1, 2, size=n)
    for (i, j), coefficient in zip(pairs, coefficients):
        i, j, coefficient = int(i), int(j), int(coefficient)
        if i == j or coefficient == 0:
            continue
        target, source = mixed[i], mixed[j]
        for t in range(n):
            target[t] += coefficient * source[t]
    return mixed


def stronger_solver(instance: LatticeInstance) -> list[int]:
    """LLL, then sampling reduction, then a few randomised re-reductions.

    Not shipped to miners: this is the audit's evidence that LLL leaves room, and the
    evidence that the room is algorithmic rather than budgetary. The ordering matters:

    * **Sampling reduction** (`_sampling_round`) does the work, and does it on the
      baseline's own converged basis without reducing anything again. Measured alone,
      with zero restarts, it accounts for most of the margin on every track. LLL cannot
      reach these vectors however long it runs, because it has already stopped.
    * **Randomised restarts** add the rest. These *are* budget — the same reduction from
      a different corner of the lattice — and they are kept small and reported
      separately for exactly that reason.

    Both are capped by the named constants above, so the cost is fixed.
    """
    n = instance.n
    rng = generator(derive(instance.q.to_bytes(32, "little", signed=False), "stronger"))

    reduced = _reduce(instance.basis)
    best = _shortest_row(reduced)
    best_norm = _norm(best)

    def consider(candidate) -> None:
        nonlocal best, best_norm
        if candidate is None:
            return
        length = _norm(candidate)
        if 0.0 < length < best_norm:
            best, best_norm = list(candidate), length

    def sample_over(basis_rows: list[list[int]]) -> None:
        width = min(STRONGER_SAMPLE_WIDTH, len(basis_rows))
        tail = list(range(len(basis_rows) - width, len(basis_rows)))
        consider(_sampling_round(basis_rows, tail))
        for _ in range(STRONGER_SAMPLE_ROUNDS - 1):
            # Later rounds pick a random window from the back two thirds of the basis,
            # where the Gram-Schmidt norms are large and the correction has most to do.
            low = max(1, len(basis_rows) // 3)
            picked = rng.choice(np.arange(low, len(basis_rows)), size=width, replace=False)
            consider(_sampling_round(basis_rows, sorted(int(i) for i in picked)))

    sample_over(reduced)
    current = reduced
    for _ in range(STRONGER_RESTARTS):
        rerun = _exact_lll(_random_unimodular_mix(current, rng))
        consider(_shortest_row(rerun))
        if _norm(_shortest_row(rerun)) <= _norm(_shortest_row(current)):
            current = rerun
    return best
