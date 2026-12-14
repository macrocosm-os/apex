"""Baseline submission for error_correcting_codes.

Random restarts with plateau-accepting hill climbing on single bit flips, on a small
budget. It is a working, scoring submission and a starting point -- not a strong one.

Copy this file, beat it locally against the fixture, then submit.

observation:
    n           int               block length
    k           int               dimension: your generator matrix has exactly k rows
    fixed_rows  list[list[int]]   an (r, n) binary matrix your code's row space must
                                  contain

Return `{"generator": G, "distance": d}` where G is a (k, n) matrix of 0s and 1s and d is
its minimum distance. The referee checks that G has full rank k over GF(2), that every
fixed row lies in G's row space, and that d is **exactly** the minimum distance of the
code G generates -- an overclaim and an underclaim are both rejected. Higher distance
wins, and the score is your distance over the reference's.

The easiest way to satisfy the containment constraint is to use the fixed rows verbatim as
your first r rows, which is what this baseline does. You do not have to.

The reference solver you are scored against is this same climb with 3 restarts of 200
moves each, counted in candidate codes evaluated rather than in wall-clock. This file
spends less than that, so beating it is the first rung and not the competition.

Where the gains are:
  * Minimum distance alone is a nearly flat objective. Ranking a candidate by
    `(distance, -how many codewords achieve it)` gives a climb something to follow; this
    baseline already does that, and it is worth understanding why before changing it.
  * Random bit flips waste most of their moves. Find a minimum-weight codeword, work out
    which rows XOR to it, and flip a bit of one of those rows in a position where the
    codeword is zero -- that is the flip that lengthens the word holding your distance
    down.
  * Local search is not the state of the art here, and more restarts run out well short.
    These are small, classical parameters: shortened and punctured constructions, cyclic
    and quasi-cyclic codes, and the tables of best known codes all say far more is
    possible at these lengths than any hill climber finds. The fixed rows of every
    instance are drawn from a code that is known to be good for its (n, k), so a
    completion reaching the best known distance for those parameters provably exists --
    8 for [24, 10] and [24, 12], and 12 for [32, 11]. That is what you are aiming at.
"""

from __future__ import annotations

import numpy as np

RESTARTS = 2
MOVES_PER_RESTART = 150


def _rows_to_masks(matrix) -> list[int]:
    masks = []
    for row in np.asarray(matrix).astype(np.int64):
        mask = 0
        for position, bit in enumerate(row.tolist()):
            if bit:
                mask |= 1 << position
        masks.append(mask)
    return masks


def _masks_to_rows(masks: list[int], n: int) -> list[list[int]]:
    return [[(mask >> position) & 1 for position in range(n)] for mask in masks]


def _rank(masks: list[int]) -> int:
    basis: list[int] = []
    for mask in masks:
        current = mask
        for pivot in basis:
            current = min(current, current ^ pivot)
        if current:
            basis.append(current)
            basis.sort(reverse=True)
    return len(basis)


def weight_profile(masks: list[int]) -> tuple[int, int]:
    """Minimum weight of the code and how many codewords achieve it, by Gray code."""
    k = len(masks)
    best, count, codeword = 1 << 62, 0, 0
    for index in range(1, 1 << k):
        codeword ^= masks[(index & -index).bit_length() - 1]
        weight = codeword.bit_count()
        if weight == 0:
            return 0, 1
        if weight < best:
            best, count = weight, 1
        elif weight == best:
            count += 1
    return best, count


def solve(observation: dict) -> dict:
    """Random restarts, plateau-accepting hill climbing on single bit flips."""
    n, k = int(observation["n"]), int(observation["k"])
    fixed = _rows_to_masks(observation["fixed_rows"])
    free_count = k - len(fixed)
    full_mask = (1 << n) - 1
    rng = np.random.default_rng(0)

    best_masks, best_distance = list(fixed), -1
    for _ in range(RESTARTS):
        masks = list(fixed)
        for _ in range(free_count):
            for _ in range(64):
                mask = 0
                for position in rng.choice(n, size=max(1, n // 2), replace=False).tolist():
                    mask |= 1 << int(position)
                if mask and _rank(masks + [mask]) == len(masks) + 1:
                    masks.append(mask)
                    break
            else:
                masks.append(1 << len(masks))

        distance, count = weight_profile(masks)
        for _ in range(MOVES_PER_RESTART):
            if not free_count:
                break
            candidate = list(masks)
            row = len(fixed) + int(rng.integers(0, free_count))
            candidate[row] ^= 1 << int(rng.integers(0, n))
            if candidate[row] == 0 or candidate[row] > full_mask:
                continue
            if _rank(candidate) != k:
                continue
            new_distance, new_count = weight_profile(candidate)
            if (new_distance, -new_count) >= (distance, -count):
                masks, distance, count = candidate, new_distance, new_count

        if distance > best_distance:
            best_masks, best_distance = list(masks), distance

    return {"generator": _masks_to_rows(best_masks, n), "distance": int(best_distance)}
