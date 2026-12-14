"""Baseline submission for squares_in_squares_n10.

The axis-aligned grid of side ceil(sqrt(n)). Provably the best that can be done without
tilting a single square, which is why the survey literature quotes it as the number any
new record has to beat. Everything you can gain here comes from rotation.

Copy this file, beat it locally, then submit.
"""

from __future__ import annotations

import math


def solve(observation: dict) -> list[list[float]]:
    """Return `num_squares` placements of unit squares.

    observation:
        num_squares        how many unit squares to place
        overlap_tolerance  how much interpenetration is tolerated
        max_coord          centres must lie within +/- this
        max_angle          angles must lie within +/- this, in radians
        restart            which restart this is, 0-based
        nonce              a round-specific integer you may seed your own RNG from

    Return an (n, 3) list of `(x, y, theta)`: the centre of each unit square and its
    rotation in radians. No two squares may overlap. The score is the side of the
    smallest axis-aligned square containing them all, which the referee measures from
    your placements — you do not state it — and lower is better.

    Scoring on the axis-aligned bounding square costs you nothing: if your packing's
    natural container sits at an angle, rotate the whole layout before returning it.
    """
    n = int(observation["num_squares"])
    side = int(math.ceil(math.sqrt(n)))
    return [[(i % side) + 0.5, (i // side) + 0.5, 0.0] for i in range(n)]
