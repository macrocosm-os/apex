"""Baseline submission for circle_packing_n21.

The best hexagonal-lattice packing, over a scan of lattice offsets. Hexagonal is the
densest packing of equal circles in the plane, so this is a competent answer rather than
a straw man — but it cannot see the boundary, and at this n the optimal arrangement is
irregular. The gap between this and the best known packing is the whole competition.

Copy this file, beat it locally, then submit.
"""

from __future__ import annotations

import math

import numpy as np

OFFSETS = 7


def _enclosing_radius(points: np.ndarray) -> float:
    """Radius of the smallest circle centred at the point set's circumcentre estimate.

    A cheap stand-in for the exact smallest enclosing circle, good enough to rank lattice
    offsets against each other. The referee uses an exact construction; if you are
    optimising seriously, write one.
    """
    centre = (points.max(axis=0) + points.min(axis=0)) / 2.0
    return float(np.sqrt(((points - centre) ** 2).sum(axis=1)).max())


def solve(observation: dict) -> list[list[float]]:
    """Return the centres of `num_circles` unit circles.

    observation:
        num_circles        how many unit circles to place
        contact_tolerance  how much interpenetration is tolerated on the centre distance
        max_coord          coordinates must lie within +/- this
        restart            which restart this is, 0-based
        nonce              a round-specific integer you may seed your own RNG from

    Return an (n, 2) list of centres. No two centres may be closer than 2. The score is
    the radius of the smallest circle enclosing every unit circle, which the referee
    measures from your centres — you do not state it — and lower is better.
    """
    n = int(observation["num_circles"])
    reach = int(math.ceil(math.sqrt(n))) + 3
    i = np.arange(-reach, reach + 1)
    ii, jj = np.meshgrid(i, i, indexing="ij")
    lattice = np.column_stack([(2.0 * ii + jj).ravel(), (math.sqrt(3.0) * jj).ravel()])

    best_radius, best = math.inf, lattice[:n]
    for ox in np.linspace(-1.0, 1.0, OFFSETS):
        for oy in np.linspace(-math.sqrt(3.0) / 2.0, math.sqrt(3.0) / 2.0, OFFSETS):
            delta = lattice - np.array([ox, oy])
            order = np.argsort((delta**2).sum(axis=1), kind="stable")
            chosen = lattice[order[:n]]
            radius = _enclosing_radius(chosen)
            if radius < best_radius - 1e-12:
                best_radius, best = radius, chosen
    return np.asarray(best, dtype=np.float64).tolist()
