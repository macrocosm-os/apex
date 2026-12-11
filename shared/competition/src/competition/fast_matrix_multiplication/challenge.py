"""Fast matrix multiplication — find a bilinear algorithm with fewer multiplications.

Multiplying an `a x b` matrix by a `b x c` matrix the schoolbook way costs `a*b*c`
scalar multiplications. Strassen's 1969 result showed that 2x2 needs only 7 rather than
8, and that the saving compounds when applied recursively — which is why the exact
minimum number of multiplications for small shapes is still an open research problem,
and why the AlphaTensor / AlphaEvolve line of work attacks it with search.

The object being searched for is a **rank decomposition of the matrix multiplication
tensor**. Fix the shape `(a, b, c)`. The tensor `T` has one axis per operand:

    T[(i,j), (j',k), (i',k')] = 1  if  i == i' and j == j' and k == k'
                              = 0  otherwise

An algorithm with `R` multiplications is `R` triples `(u_r, v_r, w_r)` of integer
vectors, of lengths `a*b`, `b*c` and `a*c`, such that

    sum_r  u_r (x) v_r (x) w_r  ==  T                     (exactly)

which is the same as saying: form `m_r = (u_r . vec(A)) * (v_r . vec(B))` for each `r`,
then read off `vec(C)[s] = sum_r w_r[s] * m_r`, and you get `C = A @ B` for every `A`
and `B`. Only the `R` products `m_r` count; additions are free in this model.

Scoring is `R`, and **lower is better**.

Verification is exact integer arithmetic on the reconstructed tensor. It is never a
floating-point comparison with a tolerance: a near-miss decomposition is not a slower
algorithm, it is a wrong one, and a tolerance would admit schemes that compute something
other than the matrix product.

Provenance: Strassen, "Gaussian elimination is not optimal" (Numer. Math. 13, 1969), and
the line of work it opened — Laderman's 23-multiplication 3x3 scheme (Bull. AMS 82,
1976), Hopcroft & Kerr's rectangular results, and more recently AlphaTensor
(Fawzi et al., Nature 610, 2022). Listed as an open challenge on openchallengelist.com.
The formulation here is the standard tensor-rank formulation of the problem, which is
public and uncontested; no third party's scoring code is reproduced.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..openkit import Challenge, Track, Verdict

#: Largest number of rank-1 terms a submission may contain. Four times schoolbook is
#: already absurd as an algorithm; the cap exists so a hostile submission cannot make
#: the referee allocate an enormous tensor during reconstruction.
MAX_RANK_FACTOR = 4

#: Largest absolute value allowed in a factor entry. Known schemes use entries in
#: {-1, 0, 1}; the slack is for search methods that pass through larger coefficients.
#: Range-checked *before* any cast, so a uint64 near its maximum cannot wrap into range.
MAX_COEFF = 64


@dataclass(frozen=True)
class FMMInstance:
    """One matrix multiplication shape and its tensor."""

    a: int
    b: int
    c: int
    tensor: np.ndarray  # (a*b, b*c, a*c) int64, the matmul tensor for this shape

    @property
    def naive_rank(self) -> int:
        return self.a * self.b * self.c

    @property
    def factor_length(self) -> int:
        """Length of one packed row: u, then v, then w."""
        return self.a * self.b + self.b * self.c + self.a * self.c


def matmul_tensor(a: int, b: int, c: int) -> np.ndarray:
    """The matrix multiplication tensor for `(a, b, c)`, row-major vectorisation."""
    tensor = np.zeros((a * b, b * c, a * c), dtype=np.int64)
    for i in range(a):
        for j in range(b):
            for k in range(c):
                tensor[i * b + j, j * c + k, i * c + k] = 1
    return tensor


class FastMatrixMultiplication(Challenge):
    name = "fast_matrix_multiplication"
    summary = "Bilinear algorithms for small matrix products, scored by multiplication count"
    provenance = (
        "Strassen 1969 (Numer. Math. 13) and the line it opened: Laderman 1976 "
        "(Bull. AMS 82) for 3x3 in 23 multiplications, Hopcroft & Kerr for rectangular "
        "shapes, AlphaTensor (Fawzi et al., Nature 610, 2022). Listed on "
        "openchallengelist.com. Standard tensor-rank formulation; no third party's "
        "scoring code is reproduced."
    )
    higher_is_better = False

    @property
    def tracks(self) -> list[Track]:
        return [
            Track(
                name="2x2x2",
                params={"a": 2, "b": 2, "c": 2},
                description=(
                    "Square 2x2. Schoolbook is 8; Strassen's 7 is known to be optimal "
                    "over any ring, so this track is the calibration tier — the target "
                    "is known and the only question is whether you can find it."
                ),
            ),
            Track(
                name="3x3x3",
                params={"a": 3, "b": 3, "c": 3},
                description=(
                    "Square 3x3. Schoolbook is 27, Laderman's 23 has stood since 1976, "
                    "and whether 22 or fewer is possible over the integers is open. "
                    "This is the research tier."
                ),
            ),
            Track(
                name="2x3-by-3x2",
                params={"a": 2, "b": 3, "c": 2},
                description=(
                    "Rectangular (2x3) by (3x2). Schoolbook is 12; the rank of this "
                    "shape is 11. Rectangular shapes behave differently from square "
                    "ones and reward a different search, which is why this is its own "
                    "leaderboard rather than a third size of the same thing."
                ),
            ),
        ]

    def generate_instance(self, seed: bytes, track: Track) -> FMMInstance:
        """Build the tensor for this track's shape.

        The instance is a pure function of the track and carries no randomness: the
        matrix multiplication tensor is a fixed mathematical object, so every instance
        in a round is the same object and the seed is unused. That is unusual for an
        Apex competition and is stated plainly in the README — the competition is a
        search over algorithms, not over instances, so a round is a re-measurement of
        the same question rather than a sample from a distribution.
        """
        del seed  # the tensor is determined by the shape alone
        a = int(track.params["a"])
        b = int(track.params["b"])
        c = int(track.params["c"])
        return FMMInstance(a=a, b=b, c=c, tensor=matmul_tensor(a, b, c))

    def verify(self, instance: FMMInstance, solution) -> Verdict:
        try:
            factors = self._as_factors(instance, solution)
        except ValueError as exc:
            return Verdict.reject(str(exc))

        rank = factors.shape[0]
        ab, bc = instance.a * instance.b, instance.b * instance.c
        u = factors[:, :ab]
        v = factors[:, ab : ab + bc]
        w = factors[:, ab + bc :]

        # Exact integer reconstruction. Entries are bounded by MAX_COEFF and the rank by
        # MAX_RANK_FACTOR * naive, so the largest possible partial sum is
        # 4 * 27 * 64^3 ~ 2.8e7 — nowhere near an int64 overflow.
        reconstructed = np.einsum("rp,rq,rs->pqs", u, v, w, optimize=True)
        if not np.array_equal(reconstructed, instance.tensor):
            wrong = int(np.count_nonzero(reconstructed != instance.tensor))
            return Verdict.reject(
                f"decomposition does not reproduce the matrix multiplication tensor: "
                f"{wrong} of {instance.tensor.size} entries differ"
            )
        return Verdict.ok()

    def score(self, instance: FMMInstance, solution) -> float:
        """Number of scalar multiplications, i.e. the number of rank-1 terms."""
        return float(self._as_factors(instance, solution).shape[0])

    def baseline(self, instance: FMMInstance) -> np.ndarray:
        """The schoolbook algorithm: one multiplication per (i, j, k).

        This is the honest floor for the problem. There is no "competent heuristic"
        between schoolbook and a genuine rank decomposition — the whole content of the
        problem is finding any scheme below `a*b*c`, so schoolbook is the right baseline
        and beating it by even one multiplication is a real result.
        """
        triples = []
        for i in range(instance.a):
            for j in range(instance.b):
                for k in range(instance.c):
                    u = np.zeros(instance.a * instance.b, dtype=np.int64)
                    v = np.zeros(instance.b * instance.c, dtype=np.int64)
                    w = np.zeros(instance.a * instance.c, dtype=np.int64)
                    u[i * instance.b + j] = 1
                    v[j * instance.c + k] = 1
                    w[i * instance.c + k] = 1
                    triples.append(np.concatenate([u, v, w]))
        return np.stack(triples).astype(np.int64)

    def describe_instance(self, instance: FMMInstance) -> dict:
        return {
            "shape": f"{instance.a}x{instance.b}-by-{instance.b}x{instance.c}",
            "naive_rank": instance.naive_rank,
            "factor_length": instance.factor_length,
        }

    @staticmethod
    def _as_factors(instance: FMMInstance, solution) -> np.ndarray:
        """Normalise a submission into an `(R, factor_length)` int64 array."""
        if solution is None:
            raise ValueError("solution is None")
        if isinstance(solution, (str, bytes, int, float, bool)):
            raise ValueError(f"solution must be a 2-D array, got {type(solution).__name__}")

        # np.asarray raises on ragged nested lists and silently makes a 0-d object array
        # from a generator, so the conversion itself is guarded.
        try:
            array = np.asarray(solution)
        except Exception as exc:  # noqa: BLE001 - attacker-controlled input
            raise ValueError(f"solution could not be read as an array: {exc}") from None

        # dtype.kind, not np.issubdtype(..., np.number): timedelta64 is a subclass of
        # signedinteger and would pass that test, then raise on the integrality check
        # below. "biuf" is bool, signed, unsigned, float.
        if array.dtype.kind not in "biuf":
            raise ValueError(f"solution must be numeric, got dtype {array.dtype}")
        if array.ndim != 2:
            raise ValueError(
                f"solution must be a 2-D array of shape (R, {instance.factor_length}), "
                f"got shape {array.shape}"
            )
        rank, width = array.shape
        if width != instance.factor_length:
            raise ValueError(
                f"each row must hold {instance.factor_length} coefficients "
                f"(u|v|w), got {width}"
            )
        max_rank = MAX_RANK_FACTOR * instance.naive_rank
        if rank < 1:
            raise ValueError("solution must contain at least one rank-1 term")
        if rank > max_rank:
            raise ValueError(f"rank {rank} exceeds the cap of {max_rank}")
        if array.dtype.kind == "f" and not np.all(np.isfinite(array)):
            raise ValueError("solution contains NaN or infinity")
        if not np.all(array == np.floor(array)):
            raise ValueError("factor entries must be integers")
        # Range-checked before the cast, not after: a uint64 near its maximum wraps
        # silently into a small-looking int64.
        if array.min() < -MAX_COEFF or array.max() > MAX_COEFF:
            raise ValueError(f"factor entries must lie in [-{MAX_COEFF}, {MAX_COEFF}]")
        return array.astype(np.int64)


# --------------------------------------------------------------------------------------
# Known decompositions, used only by the reference solver below.
# --------------------------------------------------------------------------------------

#: Strassen's 7 products for 2x2, as (A-combination, B-combination, C-contribution).
#: Keys are (row, col) in the respective matrix; values are integer coefficients.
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
    (
        {(0, 0): 1, (0, 1): 1, (0, 2): -1, (1, 1): -1, (1, 2): 1, (2, 0): 1, (2, 1): 1},
        {(1, 2): 1},
    ),
    (
        {(2, 1): 1},
        {(0, 0): -1, (0, 2): 1, (1, 0): 1, (1, 1): -1, (1, 2): -1, (2, 0): -1, (2, 1): 1},
    ),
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

    `A @ B` where A is 2x3 and B is 3x2 equals `A[:, :2] @ B[:2, :]` — a 2x2 product,
    seven multiplications by Strassen — plus the outer product of A's last column with
    B's last row, which is four more. Eleven, against schoolbook's twelve. Known to be
    optimal: the rank of this shape is 11 (Hopcroft & Kerr).
    """
    triples = list(_STRASSEN)  # indices already live in the top-left 2x2 of A and B
    for i in range(2):
        for k in range(2):
            triples.append(({(i, 2): 1}, {(2, k): 1}, {(i, k): 1}))
    return triples


def stronger_solver(instance: FMMInstance) -> np.ndarray:
    """Return the best decomposition known for this shape.

    Not shipped to miners: it is the audit's evidence that schoolbook is beatable on
    every track. It is a lookup, not a search — which is the honest description. The
    competition asks miners to rediscover these by search, and on the 3x3 track to go
    past them, which nobody has done over the integers since 1976.

    Constant time by construction, so there is no search budget to cap.
    """
    shape = (instance.a, instance.b, instance.c)
    if shape == (2, 2, 2):
        triples = _STRASSEN
    elif shape == (3, 3, 3):
        triples = _laderman_triples()
    elif shape == (2, 3, 2):
        triples = _rectangular_2x3x2()
    else:  # pragma: no cover - no other track exists
        return FastMatrixMultiplication().baseline(instance)
    return _pack(triples, instance.a, instance.b, instance.c)
