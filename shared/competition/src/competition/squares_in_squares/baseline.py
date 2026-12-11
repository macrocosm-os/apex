"""Starter submission for `squares_in_squares`.

Copy this file, improve `solve`, submit it. The referee imports your file and calls
`solve(instance)` once per instance, so the module must define a callable named `solve`.

What you get:

    instance.num_squares  int    how many unit squares to place (also `instance.n`)
    instance.seed         bytes  32 bytes, fresh each round; use it if you want
                                 randomness that is reproducible for the validator

What you return: an `(n, 3)` float array. Row `i` is `(x, y, theta)` — the centre of
square `i` and its rotation in radians. Every square has side exactly 1. No two squares
may overlap by more than 1e-9. Your score is the side of the smallest axis-aligned
square containing all of them. **Lower is better.**

You never declare a container. The container is whatever your layout needs, so you can
translate the whole packing anywhere and rotate it as a block without changing anything
— if your arrangement wants a container at 30 degrees, rotate every square by -30
degrees and submit that instead.

This starter is the shipped baseline: the `ceil(sqrt(n))` grid. Read it and then
understand why it is hard to beat by accident — it is the *optimal* packing if you
refuse to rotate anything. Rearranging axis-aligned squares cannot gain you a single
unit. Every improvement on this board comes from tilting.

Where the room is:

  * One tilted square is often enough. Split the grid with a horizontal and a vertical
    gap of width 1/sqrt(2), and the cross-shaped hole left behind takes one more square
    turned 45 degrees. That alone takes n = m^2 + 1 from side m+1 down to m + 1/sqrt(2).
  * Past that, the records are irregular. The best known packing for 17 squares is not
    a grid with a hole in it, and no construction anybody has published is known to be
    optimal for most n.
  * The practical method is continuous: fix a candidate side s, drop the squares in at
    random, then repeatedly push overlapping pairs apart along the shallowest separating
    axis and let them rotate, until either nothing overlaps (shrink s and repeat) or you
    give up and restart. Rotations matter as much as translations; a solver that only
    moves centres will not beat this baseline at all.
  * Exact contacts are normal in a good packing. Aim for zero clearance, not for a
    safety margin — but stay inside the 1e-9 overlap tolerance, because a packing that
    overlaps by more than that scores nothing at all.
"""

from __future__ import annotations

import math

import numpy as np


def solve(instance) -> np.ndarray:
    """Place `n` unit squares in a `ceil(sqrt(n))` grid, all axis-aligned."""
    n = int(instance.num_squares)
    side = int(math.ceil(math.sqrt(n)))
    idx = np.arange(n)
    return np.column_stack(
        [
            (idx % side).astype(np.float64) + 0.5,
            (idx // side).astype(np.float64) + 0.5,
            np.zeros(n, dtype=np.float64),
        ]
    )
