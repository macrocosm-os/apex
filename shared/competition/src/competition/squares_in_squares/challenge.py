"""Squares in squares — pack n unit squares, at any rotation, as tightly as possible.

Place n axis-free unit squares so that no two overlap, and the smallest axis-aligned
square containing all of them is as small as possible. **Lower is better.**

The whole problem lives in rotation. Without it the answer is settled: the best packing
of n unit squares into an axis-aligned square has side `ceil(sqrt(n))`, you cannot do
better by any amount of rearranging, and that is exactly what the shipped baseline
returns. Erich Friedman's tables exist because tilting squares beats that bound for
almost every n that is not a perfect square, and nobody knows the optimal side for most
n — the best known values are records, not proofs.

Scoring on the *axis-aligned* bounding square loses nothing. A packing and its rotation
are the same packing, so a submission whose natural container sits at an angle can
simply rotate the whole layout before returning it.

Provenance: Erich Friedman, "Packing Unit Squares in Squares: A Survey and New Results"
(Electronic Journal of Combinatorics, Dynamic Survey DS7), and the long-running open
challenge of the same name listed on openchallengelist.com. The instance family (n of
the form m^2 + 1) and the scoring here are the standard formulation of that problem;
this is not a reproduction of any particular site's harness or its scoring.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..openkit import Challenge, Track, Verdict

#: Permitted interpenetration between two squares, in units of a square's side.
#:
#: Dense packings are full of exact contacts — in the reference construction below a
#: tilted square touches four of its neighbours with zero clearance — and those contacts
#: are computed through sines and cosines, so they land a few ulps either side of zero.
#: Rejecting at exactly zero would reject every good packing; this tolerance is a
#: million times larger than that numerical noise and still eight orders of magnitude
#: below any overlap that could buy a submission a measurably smaller container.
OVERLAP_EPS = 1e-9

#: Coordinates beyond this are rejected outright, before any arithmetic that could
#: overflow or lose all precision. A legitimate packing lives inside [0, ~sqrt(n)+1].
MAX_COORD = 1e6

#: Hard cap on the reference solver's work. It is a closed-form construction plus a
#: bounded polish, so it cannot run away; the constant exists so that it still cannot if
#: someone extends the polish later.
STRONGER_MAX_POLISH_SWEEPS = 200


@dataclass(frozen=True)
class SquarePackingInstance:
    """One packing problem: how many unit squares, and a seed the solver may use."""

    num_squares: int
    seed: bytes

    @property
    def n(self) -> int:
        return self.num_squares


def _axes_and_extents(placements: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return each square's two unit edge directions, shape (k, 2, 2)."""
    cos = np.cos(placements[:, 2])
    sin = np.sin(placements[:, 2])
    u = np.stack([cos, sin], axis=1)
    v = np.stack([-sin, cos], axis=1)
    return np.stack([u, v], axis=1), np.column_stack([cos, sin])


def pairwise_penetration(placements: np.ndarray) -> np.ndarray:
    """Separating-axis penetration depth for every pair of squares.

    Two convex polygons are disjoint exactly when some axis separates their projections.
    For two squares only four axes can ever be the separating one — the two edge normals
    of each — and a square's half-width along an axis `a` is `0.5 * (|a.u| + |a.v|)`
    for its own edge directions `u`, `v`.

    The returned value for a pair is `min_a (half_i(a) + half_j(a) - |d.a|)`: positive
    means the squares interpenetrate by that depth, zero means they touch, negative
    means they are apart. Returns an empty array when there is fewer than one pair.
    """
    n = placements.shape[0]
    if n < 2:
        return np.zeros(0, dtype=np.float64)
    i, j = np.triu_indices(n, 1)
    edges, _ = _axes_and_extents(placements)
    delta = placements[i, :2] - placements[j, :2]

    depth = None
    for owner, which in ((i, 0), (i, 1), (j, 0), (j, 1)):
        axis = edges[owner, which]  # (p, 2)
        half_i = 0.5 * (
            np.abs(np.einsum("pk,pk->p", axis, edges[i, 0]))
            + np.abs(np.einsum("pk,pk->p", axis, edges[i, 1]))
        )
        half_j = 0.5 * (
            np.abs(np.einsum("pk,pk->p", axis, edges[j, 0]))
            + np.abs(np.einsum("pk,pk->p", axis, edges[j, 1]))
        )
        overlap = half_i + half_j - np.abs(np.einsum("pk,pk->p", delta, axis))
        depth = overlap if depth is None else np.minimum(depth, overlap)
    return depth


def bounding_side(placements: np.ndarray) -> float:
    """Side of the smallest axis-aligned square containing every placed square."""
    half = 0.5 * (np.abs(np.cos(placements[:, 2])) + np.abs(np.sin(placements[:, 2])))
    width = float((placements[:, 0] + half).max() - (placements[:, 0] - half).min())
    height = float((placements[:, 1] + half).max() - (placements[:, 1] - half).min())
    return max(width, height)


class SquaresInSquares(Challenge):
    name = "squares_in_squares"
    summary = "Pack n unit squares at free rotations into the smallest enclosing square"
    provenance = (
        "Packing unit squares in a square — Erich Friedman, Electronic Journal of "
        "Combinatorics Dynamic Survey DS7, and the open challenge of the same name "
        "listed on openchallengelist.com. Standard formulation (minimise the side of "
        "the enclosing square); not a reproduction of any site's own harness or scoring."
    )
    higher_is_better = False

    @property
    def tracks(self) -> list[Track]:
        # Every track uses n = m^2 + 1. That family is chosen deliberately: one square
        # more than a perfect square is where the axis-aligned bound is weakest, since
        # a single extra unit forces the whole grid up to side m+1 while a tilted
        # arrangement needs only m + 1/sqrt(2). The gap closes as m grows — 9.8% at
        # m=2, 5.9% at m=4, under 5% by m=5 — which also sets where the tracks stop.
        return [
            Track(
                name="n5",
                params={"num_squares": 5},
                description=(
                    "Five squares. The smallest case where rotation pays, and the one "
                    "whose optimum is actually proved: 2 + 1/sqrt(2)."
                ),
            ),
            Track(
                name="n10",
                params={"num_squares": 10},
                description=(
                    "Ten squares. Still small enough to reason about by hand, large "
                    "enough that the search space has real local optima."
                ),
            ),
            Track(
                name="n17",
                params={"num_squares": 17},
                description=(
                    "Seventeen squares. The hard tier: the best known packing is not a "
                    "single tilted square in a grid but a mixed arrangement, and the "
                    "record (about 4.675) sits below the obvious 4 + 1/sqrt(2) "
                    "construction, so there is room left above any constructive answer."
                ),
            ),
        ]

    def generate_instance(self, seed: bytes, track: Track) -> SquarePackingInstance:
        # This is a fixed-instance competition: the instance *is* the number of squares,
        # exactly as the open problem states it. The seed is carried so a submission has
        # a legitimate, round-specific source of randomness; nothing in the problem
        # depends on it.
        return SquarePackingInstance(num_squares=int(track.params["num_squares"]), seed=seed)

    def verify(self, instance: SquarePackingInstance, solution) -> Verdict:
        try:
            placements = self._as_placements(instance, solution)
        except ValueError as exc:
            return Verdict.reject(str(exc))

        depth = pairwise_penetration(placements)
        if depth.size:
            worst = float(depth.max())
            if worst > OVERLAP_EPS:
                where = int(np.argmax(depth))
                i, j = np.triu_indices(instance.n, 1)
                return Verdict.reject(
                    f"squares {int(i[where])} and {int(j[where])} overlap by "
                    f"{worst:.3e} (tolerance {OVERLAP_EPS:.0e})"
                )
        return Verdict.ok()

    def score(self, instance: SquarePackingInstance, solution) -> float:
        placements = self._as_placements(instance, solution)
        return bounding_side(placements)

    def baseline(self, instance: SquarePackingInstance) -> np.ndarray:
        """The optimal axis-aligned packing: a ceil(sqrt(n)) grid.

        Not a straw man — it is provably the best that can be done without tilting a
        single square, which is why the survey literature quotes `ceil(sqrt(n))` as the
        number any new record has to beat. Everything a submission can gain here comes
        from rotation, and nothing comes from rearranging axis-aligned squares.
        """
        n = instance.n
        side = int(math.ceil(math.sqrt(n)))
        idx = np.arange(n)
        return np.column_stack(
            [
                (idx % side).astype(np.float64) + 0.5,
                (idx // side).astype(np.float64) + 0.5,
                np.zeros(n, dtype=np.float64),
            ]
        )

    def describe_instance(self, instance: SquarePackingInstance) -> dict:
        return {
            "num_squares": instance.n,
            "grid_side": int(math.ceil(math.sqrt(instance.n))),
        }

    @staticmethod
    def _as_placements(instance: SquarePackingInstance, solution) -> np.ndarray:
        """Normalise a submission into an (n, 3) float array of (x, y, theta).

        Hostile input is the norm, and a geometry verifier is where hostile input
        usually turns into a crash: NaN, infinities, complex numbers, object arrays,
        ragged lists, 0-d arrays, exotic datetime dtypes. Every one of those is a
        rejection with a reason, never an exception.
        """
        if solution is None:
            raise ValueError("solution is None")
        if isinstance(solution, (str, bytes, int, float, bool)):
            raise ValueError(f"solution must be an (n, 3) array, got {type(solution).__name__}")

        try:
            array = np.asarray(solution)
        except Exception as exc:  # noqa: BLE001 - attacker-controlled input
            raise ValueError(f"solution could not be read as an array: {exc}") from None

        # dtype.kind, not np.issubdtype(..., np.number): timedelta64 subclasses
        # signedinteger and passes that test, then raises on the first float operation.
        # "biuf" is bool, signed int, unsigned int, float — everything legitimate here.
        if array.dtype.kind not in "biuf":
            raise ValueError(f"solution must be numeric, got dtype {array.dtype}")
        if array.ndim != 2:
            raise ValueError(f"solution must be 2-D, got shape {array.shape}")
        if array.shape != (instance.n, 3):
            raise ValueError(f"solution must have shape ({instance.n}, 3), got {array.shape}")

        placements = array.astype(np.float64)
        if not np.all(np.isfinite(placements)):
            raise ValueError("solution contains NaN or infinity")
        # Range-check before anything trigonometric. Enormous angles lose all precision
        # in `np.cos`, and enormous coordinates make the bounding box meaningless.
        if np.any(np.abs(placements) > MAX_COORD):
            raise ValueError(f"coordinates must lie within +/-{MAX_COORD:g}")
        return placements


def _cross_gap_construction(m: int) -> np.ndarray:
    """The packing of m^2 + 1 unit squares into a square of side m + 1/sqrt(2).

    Take the m-by-m grid and cut it with one horizontal and one vertical gap of width
    1/sqrt(2), splitting it into four blocks. The four blocks still hold m^2 squares.
    The cross-shaped gap left behind is exactly wide enough for one more square turned
    45 degrees: its four corners run out along the four arms of the cross, and it meets
    each of the four nearest grid squares edge-to-edge with zero clearance.

    For m = 2 this is the proved optimum for five squares, 2 + 1/sqrt(2).
    """
    gap = 1.0 / math.sqrt(2.0)
    split_col = m // 2
    split_row = m // 2

    cols = np.arange(m, dtype=np.float64) + np.where(np.arange(m) >= split_col, gap, 0.0)
    rows = np.arange(m, dtype=np.float64) + np.where(np.arange(m) >= split_row, gap, 0.0)

    xs, ys = np.meshgrid(cols + 0.5, rows + 0.5, indexing="xy")
    grid = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(m * m)])

    tilted = np.array([[split_col + gap / 2.0, split_row + gap / 2.0, math.pi / 4.0]])
    return np.vstack([grid, tilted])


def stronger_solver(instance: SquarePackingInstance) -> np.ndarray:
    """Reference solver: construction, not search.

    Deliberately constructive. A search-based reference would prove only that more CPU
    beats less CPU, and the first thing a reviewer should ask of a packing competition
    is whether its headroom survives giving the baseline more time. Here the baseline is
    a closed-form grid with no search budget at all, and this solver is a closed-form
    construction, so the margin between them is geometric and cannot be bought.

    Not shipped to miners.
    """
    n = instance.n
    challenge = SquaresInSquares()
    m = int(round(math.sqrt(n - 1)))
    if m >= 2 and m * m + 1 == n:
        placements = _cross_gap_construction(m)
        # Belt and braces: if floating point ever made the construction infeasible we
        # would rather return the baseline than an illegal packing.
        if challenge.verify(instance, placements).feasible:
            return placements
    return challenge.baseline(instance)
