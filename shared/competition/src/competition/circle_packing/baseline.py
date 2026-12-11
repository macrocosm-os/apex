"""Starter submission for `circle_packing`.

Copy this file, improve `solve`, submit it. The referee imports your file and calls
`solve(instance)` once per instance, so the module must define a callable named `solve`.

What you get:

    instance.num_circles  int    how many unit circles to place (also `instance.n`)
    instance.seed         bytes  32 bytes, fresh each round; use it if you want
                                 randomness that is reproducible for the validator

What you return: an `(n, 2)` float array of circle centres. Every circle has radius 1.
Two centres must be at least `2 - 1e-9` apart. Your score is the radius of the smallest
circle containing all of them — the enclosing circle's own radius, computed exactly from
your centres and then plus 1. **Lower is better.**

You never declare the container. It is derived from your layout, so translating the
whole packing is free and you do not have to centre anything on the origin.

This starter is the shipped baseline: the best hexagonal-lattice packing, scanned over
lattice offsets. Read it before replacing it. Hexagonal is the densest packing of equal
circles in the plane, so this is not a straw man — it is within a hair of optimal for
large n, and it beats every ring construction at these sizes.

Where the room is, and how much of it there is:

  * The gap is a boundary effect. The lattice is right in the middle and wrong at the
    edge, where the best known packings put circles off-lattice, and sometimes leave one
    circle entirely loose — a "rattler" that touches nothing and can be moved by hand.
    A local search that insists every circle be in contact will not find those.
  * The practical method is continuous and old: fix a container radius, scatter the
    centres inside it, then repeatedly push every overlapping pair apart along the line
    between them and project anything that escapes back onto the boundary. If nothing
    overlaps, shrink the container and do it again. Restart often; the basins are deep.
  * Be honest about the ceiling. The best known radii for these n are published and were
    not improved for years. The baseline sits roughly 5-6% above them, so that is the
    whole prize, and the last tenth of a percent is where the real work is.
  * Exact contacts are the point. Aim for zero clearance, but stay inside the 1e-9
    tolerance — a packing that overlaps by more scores nothing for that instance.
"""

from __future__ import annotations

import math

import numpy as np


def _minimum_enclosing_radius(points: np.ndarray) -> float:
    """Smallest enclosing circle of a point set (incremental Welzl, no shuffle)."""
    pts = np.asarray(points, dtype=np.float64)
    n = pts.shape[0]
    if n <= 1:
        return 0.0

    def from_two(a, b):  # noqa: ANN001
        centre = (a + b) / 2.0
        return centre, float(np.hypot(*(a - centre)))

    def from_three(a, b, c):  # noqa: ANN001
        det = 2.0 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]))
        if abs(det) < 1e-14:
            return max((from_two(x, y) for x, y in ((a, b), (a, c), (b, c))), key=lambda r: r[1])
        aa, bb, cc = a @ a, b @ b, c @ c
        ux = (aa * (b[1] - c[1]) + bb * (c[1] - a[1]) + cc * (a[1] - b[1])) / det
        uy = (aa * (c[0] - b[0]) + bb * (a[0] - c[0]) + cc * (b[0] - a[0])) / det
        centre = np.array([ux, uy])
        return centre, float(np.hypot(*(a - centre)))

    eps = 1e-12
    centre, radius = pts[0].copy(), 0.0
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


def solve(instance) -> np.ndarray:
    """Pick the n hexagonal-lattice points with the smallest enclosing circle."""
    n = int(instance.num_circles)
    reach = int(math.ceil(math.sqrt(n))) + 3
    i = np.arange(-reach, reach + 1)
    ii, jj = np.meshgrid(i, i, indexing="ij")
    lattice = np.column_stack([(2.0 * ii + jj).ravel(), (math.sqrt(3.0) * jj).ravel()])

    best_radius, best_points = math.inf, lattice[:n]
    for ox in np.linspace(-1.0, 1.0, 7):
        for oy in np.linspace(-math.sqrt(3.0) / 2.0, math.sqrt(3.0) / 2.0, 7):
            delta = lattice - np.array([ox, oy])
            order = np.argsort(np.einsum("pk,pk->p", delta, delta), kind="stable")
            chosen = lattice[order[:n]]
            radius = _minimum_enclosing_radius(chosen)
            if radius < best_radius - 1e-12:
                best_radius, best_points = radius, chosen
    return np.array(best_points, dtype=np.float64)
