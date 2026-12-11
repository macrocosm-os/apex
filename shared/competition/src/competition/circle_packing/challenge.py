"""Circle packing — fit n unit circles into the smallest enclosing circle.

Place the centres of n circles of radius 1 so that no two overlap, and the smallest
circle containing all of them is as small as possible. **Lower is better.**

The baseline is the best hexagonal-lattice packing: hexagonal is the densest packing of
equal circles in the plane, so for large n it is very nearly the answer. For small n it
is not, because the boundary dominates — the optimal arrangements of 13, 20 or 21
circles are irregular, with a rattler or an off-lattice shell, and no lattice finds
them. That gap is the whole competition, and it is narrow: between about 5% and 6% on
these tracks, which is also roughly the distance from the baseline to the published
optimum. This is a competition with a known ceiling.

Provenance: packing equal circles in a circle, the classical problem studied by Graham,
Lubachevsky, Nurmela, Ostergard and others (see R. L. Graham, B. D. Lubachevsky, K. J.
Nurmela, P. R. J. Ostergard, "Dense packings of congruent circles in a circle",
Discrete Mathematics 181 (1998) 139-154, and Packomania for the maintained tables of
best known radii). The standard formulation is implemented here — minimise the radius
of the enclosing circle for congruent unit circles — not any particular paper's or
site's harness, scoring or data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..openkit import Challenge, Track, Verdict

#: Permitted interpenetration between two unit circles, measured on the centre
#: distance: a pair is accepted when `|c_i - c_j| >= 2 - 1e-9`.
#:
#: A dense packing is held together by exact contacts, and those contacts come out of a
#: square root, so they land a few ulps either side of 2. Rejecting at exactly 2 would
#: reject every packing worth submitting. In the other direction, 1e-9 of slack per
#: contact cannot buy a measurably smaller enclosing circle: it is six orders of
#: magnitude below the difference between the best known radii and the next ones down.
CONTACT_EPS = 1e-9

#: Coordinates beyond this are rejected before any arithmetic that could lose precision.
MAX_COORD = 1e6

#: Hard caps on the reference solver. Wall-clock budgets would make it non-deterministic;
#: these are iteration counts, so the reference result is a fixed number per track.
STRONGER_RESTARTS = 320
STRONGER_SWEEPS = 900
STRONGER_CHAIN = 70

#: The reference solver's RNG is seeded from this constant rather than from the round's
#: instance seed. Every track's instance is the same every round (the instance *is* n),
#: so drawing the reference's randomness from the round seed would add variance to a
#: headroom measurement without adding information. With a fixed seed the reference
#: produces one packing per track, every time, and that packing is a certificate: it is
#: verified feasible by the competition's own verifier before it is returned.
STRONGER_SEED = 3

#: Candidate lattice offsets the baseline scans, per axis.
BASELINE_OFFSETS = 7


@dataclass(frozen=True)
class CirclePackingInstance:
    """One packing problem: how many unit circles, and a seed the solver may use."""

    num_circles: int
    seed: bytes

    @property
    def n(self) -> int:
        return self.num_circles


def minimum_enclosing_radius(points: np.ndarray) -> float:
    """Exact smallest enclosing circle of a point set, by incremental construction.

    Welzl's algorithm without the random shuffle. The shuffle only buys expected linear
    time; correctness holds for any insertion order, and dropping it removes a source of
    randomness from a function that has to be a pure, reproducible part of scoring. At
    these sizes the worst case is a few thousand operations.
    """
    pts = np.asarray(points, dtype=np.float64)
    n = pts.shape[0]
    if n == 0:
        return 0.0
    if n == 1:
        return 0.0

    def from_two(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float]:
        centre = (a + b) / 2.0
        return centre, float(np.hypot(*(a - centre)))

    def from_three(a, b, c):  # noqa: ANN001
        det = 2.0 * (
            a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1])
        )
        if abs(det) < 1e-14:
            # Collinear: the circle through the farthest pair contains the third.
            best = None
            for x, y in ((a, b), (a, c), (b, c)):
                centre, radius = from_two(x, y)
                if best is None or radius > best[1]:
                    best = (centre, radius)
            return best
        aa, bb, cc = a @ a, b @ b, c @ c
        ux = (aa * (b[1] - c[1]) + bb * (c[1] - a[1]) + cc * (a[1] - b[1])) / det
        uy = (aa * (c[0] - b[0]) + bb * (a[0] - c[0]) + cc * (b[0] - a[0])) / det
        centre = np.array([ux, uy])
        return centre, float(np.hypot(*(a - centre)))

    eps = 1e-12
    centre = pts[0].copy()
    radius = 0.0
    for i in range(n):
        if float(np.hypot(*(pts[i] - centre))) <= radius + eps:
            continue
        centre, radius = pts[i].copy(), 0.0
        for j in range(i):
            if float(np.hypot(*(pts[j] - centre))) <= radius + eps:
                continue
            centre, radius = from_two(pts[i], pts[j])
            for k in range(j):
                if float(np.hypot(*(pts[k] - centre))) <= radius + eps:
                    continue
                centre, radius = from_three(pts[i], pts[j], pts[k])
    return radius


def _hex_lattice(n: int) -> np.ndarray:
    """Hexagonal lattice points with nearest-neighbour spacing 2, big enough for n."""
    reach = int(math.ceil(math.sqrt(n))) + 3
    i = np.arange(-reach, reach + 1)
    ii, jj = np.meshgrid(i, i, indexing="ij")
    xs = 2.0 * ii + jj
    ys = math.sqrt(3.0) * jj
    return np.column_stack([xs.ravel(), ys.ravel()])


class CirclePacking(Challenge):
    name = "circle_packing"
    summary = "Pack n unit circles into the smallest enclosing circle"
    provenance = (
        "Packing congruent circles in a circle — Graham, Lubachevsky, Nurmela & "
        "Ostergard, 'Dense packings of congruent circles in a circle', Discrete "
        "Mathematics 181 (1998); best known radii maintained at Packomania. Standard "
        "formulation (minimise the enclosing radius for unit circles); not a "
        "reproduction of any paper's or site's harness, scoring or data."
    )
    higher_is_better = False

    @property
    def tracks(self) -> list[Track]:
        # Track sizes were chosen by measurement, not by taste. Across n = 10..33 the
        # hexagonal-lattice baseline is within a few percent of the best known packing
        # almost everywhere; only a handful of n have a gap worth competing over, and
        # these three are the ones where it exceeds 5%.
        return [
            Track(
                name="n14",
                params={"num_circles": 14},
                description=(
                    "Fourteen circles. The widest gap in the small range: the lattice "
                    "wastes a whole boundary cell and the best known packing is "
                    "irregular."
                ),
            ),
            Track(
                name="n20",
                params={"num_circles": 20},
                description=(
                    "Twenty circles. A lattice choice that looks efficient and is not — "
                    "the shells do not line up with the boundary."
                ),
            ),
            Track(
                name="n21",
                params={"num_circles": 21},
                description=(
                    "Twenty-one circles. The hard tier: one more circle than a tidy "
                    "shell structure, so the good arrangements have a loose circle in "
                    "them and local search has to tolerate a rattler to find them."
                ),
            ),
        ]

    def generate_instance(self, seed: bytes, track: Track) -> CirclePackingInstance:
        # Fixed-instance competition: the instance *is* the number of circles, as the
        # classical problem states it. The seed is carried so a submission has a
        # legitimate, round-specific source of randomness.
        return CirclePackingInstance(num_circles=int(track.params["num_circles"]), seed=seed)

    def verify(self, instance: CirclePackingInstance, solution) -> Verdict:
        try:
            centres = self._as_centres(instance, solution)
        except ValueError as exc:
            return Verdict.reject(str(exc))

        if instance.n >= 2:
            i, j = np.triu_indices(instance.n, 1)
            delta = centres[i] - centres[j]
            distances = np.sqrt(np.einsum("pk,pk->p", delta, delta))
            worst = int(np.argmin(distances))
            closest = float(distances[worst])
            if closest < 2.0 - CONTACT_EPS:
                return Verdict.reject(
                    f"circles {int(i[worst])} and {int(j[worst])} are {closest:.12f} "
                    f"apart, need at least {2.0 - CONTACT_EPS:.12f}"
                )
        return Verdict.ok()

    def score(self, instance: CirclePackingInstance, solution) -> float:
        centres = self._as_centres(instance, solution)
        return minimum_enclosing_radius(centres) + 1.0

    def baseline(self, instance: CirclePackingInstance) -> np.ndarray:
        """Best hexagonal-lattice packing, over a scan of lattice offsets.

        Hexagonal is the densest packing of equal circles in the plane, so this is the
        competent answer rather than a straw man — for large n it is within a hair of
        optimal, and even at these sizes it beats every single-ring or concentric-ring
        construction. It is also the reason this competition has a ceiling: what a
        submission can win is exactly the boundary effect the lattice cannot see.
        """
        n = instance.n
        lattice = _hex_lattice(n)
        best_radius = math.inf
        best_points = lattice[:n]
        for ox in np.linspace(-1.0, 1.0, BASELINE_OFFSETS):
            for oy in np.linspace(-math.sqrt(3.0) / 2.0, math.sqrt(3.0) / 2.0, BASELINE_OFFSETS):
                origin = np.array([ox, oy])
                delta = lattice - origin
                order = np.argsort(np.einsum("pk,pk->p", delta, delta), kind="stable")
                chosen = lattice[order[:n]]
                radius = minimum_enclosing_radius(chosen)
                if radius < best_radius - 1e-12:
                    best_radius, best_points = radius, chosen
        return np.array(best_points, dtype=np.float64)

    def describe_instance(self, instance: CirclePackingInstance) -> dict:
        return {"num_circles": instance.n}

    @staticmethod
    def _as_centres(instance: CirclePackingInstance, solution) -> np.ndarray:
        """Normalise a submission into an (n, 2) float array of circle centres.

        Submissions are hostile. A geometry verifier is the usual place that turns into
        a crash — NaN, infinities, complex numbers, object arrays, ragged lists, 0-d
        arrays, timedelta64 — so every one of those leaves here as a rejection reason,
        never as an exception.
        """
        if solution is None:
            raise ValueError("solution is None")
        if isinstance(solution, (str, bytes, int, float, bool)):
            raise ValueError(f"solution must be an (n, 2) array, got {type(solution).__name__}")

        try:
            array = np.asarray(solution)
        except Exception as exc:  # noqa: BLE001 - attacker-controlled input
            raise ValueError(f"solution could not be read as an array: {exc}") from None

        # dtype.kind rather than np.issubdtype(..., np.number): timedelta64 subclasses
        # signedinteger, passes that test, and then raises on the first float operation.
        if array.dtype.kind not in "biuf":
            raise ValueError(f"solution must be numeric, got dtype {array.dtype}")
        if array.ndim != 2:
            raise ValueError(f"solution must be 2-D, got shape {array.shape}")
        if array.shape != (instance.n, 2):
            raise ValueError(f"solution must have shape ({instance.n}, 2), got {array.shape}")

        centres = array.astype(np.float64)
        if not np.all(np.isfinite(centres)):
            raise ValueError("solution contains NaN or infinity")
        if np.any(np.abs(centres) > MAX_COORD):
            raise ValueError(f"coordinates must lie within +/-{MAX_COORD:g}")
        return centres


def _relax(points: np.ndarray, i: np.ndarray, j: np.ndarray, radius: float, sweeps: int) -> bool:
    """Push overlapping pairs apart inside a disc of the given radius.

    The classical separation sweep: every overlapping pair moves apart along the line
    between its centres by half the overlap each, then anything outside the container is
    projected back onto its boundary. Returns True when no pair overlaps.
    """
    n = points.shape[0]
    tol = 1e-12
    for _ in range(sweeps):
        delta = points[i] - points[j]
        distance = np.maximum(np.sqrt(np.einsum("pk,pk->p", delta, delta)), 1e-12)
        overlap = 2.0 - distance
        active = overlap > tol
        if not active.any():
            return True
        push = (overlap[active] * 0.5 / distance[active])[:, None] * delta[active]
        move = np.zeros((n, 2))
        np.add.at(move, i[active], push)
        np.add.at(move, j[active], -push)
        points += move * 0.95
        norms = np.sqrt(np.einsum("pk,pk->p", points, points))
        outside = norms > radius - 1.0
        if outside.any():
            points[outside] *= ((radius - 1.0) / norms[outside])[:, None]
    delta = points[i] - points[j]
    return bool((2.0 - np.sqrt(np.einsum("pk,pk->p", delta, delta))).max() <= tol)


def stronger_solver(instance: CirclePackingInstance) -> np.ndarray:
    """Reference solver: multi-start separation with a shrink continuation.

    Not shipped to miners. Its only job is to certify that a packing materially better
    than the baseline exists and is reachable — the layout it returns is checked by the
    competition's own verifier before it is returned, so the margin it reports is a
    certificate rather than a claim.

    Every bound is an iteration count, never a wall clock, so the result is a fixed
    number per track rather than a function of how loaded the machine was.
    """
    from ..openkit.rng import generator, instance_seed

    challenge = CirclePacking()
    n = instance.n
    rng = generator(instance_seed(STRONGER_SEED, "circle-packing-reference", n))

    i, j = np.triu_indices(n, 1)
    best_points = challenge.baseline(instance)
    best_points = best_points - best_points.mean(axis=0)
    best_radius = minimum_enclosing_radius(best_points) + 1.0

    for restart in range(STRONGER_RESTARTS):
        if restart == 0:
            points, radius = best_points.copy(), best_radius
        elif rng.random() < 0.5:
            radius = best_radius * (1.0 - rng.uniform(0.001, 0.01))
            points = best_points.copy()
            scale = max(float(np.sqrt(np.einsum("pk,pk->p", points, points)).max()), 1e-9)
            points *= (radius - 1.0) / scale
            points += rng.normal(0.0, 0.05, (n, 2))
        else:
            radius = best_radius * (1.0 - rng.uniform(0.0, 0.03))
            angle = rng.uniform(0.0, 2.0 * math.pi, n)
            reach = (radius - 1.0) * np.sqrt(rng.random(n))
            points = np.column_stack([reach * np.cos(angle), reach * np.sin(angle)])

        if not _relax(points, i, j, radius, STRONGER_SWEEPS):
            continue

        # Continuation: once a feasible layout exists, squeeze it rather than throwing
        # it away. Each step shrinks the container and re-relaxes; failures halve the
        # step until it stops paying.
        step = 0.01
        for _ in range(STRONGER_CHAIN):
            achieved = minimum_enclosing_radius(points) + 1.0
            if achieved < best_radius - 1e-12:
                best_radius, best_points = achieved, points.copy()
            target = min(radius, achieved) * (1.0 - step)
            trial = points.copy()
            scale = max(float(np.sqrt(np.einsum("pk,pk->p", trial, trial)).max()), 1e-9)
            trial *= (target - 1.0) / scale
            if _relax(trial, i, j, target, STRONGER_SWEEPS):
                points, radius = trial, target
            else:
                step *= 0.5
                if step < 1e-4:
                    break

    if not challenge.verify(instance, best_points).feasible:
        return challenge.baseline(instance)
    return best_points
