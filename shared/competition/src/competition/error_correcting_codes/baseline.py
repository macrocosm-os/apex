"""Miner-facing starter for the error-correcting codes competition.

Submit a file that defines `solve(instance)` and returns a generator matrix plus the
minimum distance you are claiming for it. This file is a working submission exactly as
it stands: it mirrors `ErrorCorrectingCodes.baseline`, which is the score you have to
beat.

Run it locally with:

    cd shared/competition/src
    python -m competition.error_correcting_codes.harness evaluate \\
        --submission competition/error_correcting_codes/baseline.py --seed 1

What you are given per instance:

    instance.n           block length
    instance.k           dimension: your generator matrix has exactly k rows
    instance.fixed_rows  (r, n) binary matrix your code's row space must contain
    instance.seed        the instance seed, if you want deterministic randomness

What you return:

    {"generator": G, "distance": d}      G is (k, n), 0/1; d is its minimum distance

`verify` checks that G has full rank k over GF(2), that every fixed row lies in G's row
space, and that `d` is **exactly** the minimum distance of the code G generates — an
overclaim and an underclaim are both rejected. Higher distance wins.

The easiest way to satisfy the containment constraint is to use the fixed rows verbatim
as your first r rows, which is what this baseline does. You do not have to.

The baseline's budget is `3` restarts of `200` moves each, counted in candidate codes
evaluated. You have the whole per-instance time limit.

Where the gains are:
  * Minimum distance alone is a nearly flat objective. Ranking by
    `(distance, -how many codewords achieve it)` gives a climb something to follow.
  * Random bit flips waste most of their moves. Find a minimum-weight codeword, work out
    which rows XOR to it, and flip a bit of one of those rows in a position where the
    codeword is zero — that is the flip that lengthens the word holding your distance
    down.
  * Local search is not the state of the art here. These are small, classical
    parameters: shortened and punctured constructions, cyclic and quasi-cyclic codes,
    and the tables of best known codes all say far more is possible at these lengths
    than any hill climber finds. The fixed subcode is random, so your instance's own
    ceiling may be below the published record — but it is a long way above this.
"""

from __future__ import annotations

import numpy as np


def _rows_to_masks(matrix) -> list[int]:
    masks = []
    for row in np.asarray(matrix).astype(np.int64):
        mask = 0
        for position, bit in enumerate(row.tolist()):
            if bit:
                mask |= 1 << position
        masks.append(mask)
    return masks


def _masks_to_rows(masks: list[int], n: int) -> np.ndarray:
    matrix = np.zeros((len(masks), n), dtype=np.int64)
    for index, mask in enumerate(masks):
        for position in range(n):
            if (mask >> position) & 1:
                matrix[index, position] = 1
    return matrix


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


RESTARTS = 3
MOVES_PER_RESTART = 200


def solve(instance) -> dict:
    """Random restarts, plateau-accepting hill climbing on single bit flips."""
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(
        int.from_bytes(bytes(instance.seed) or b"\x01", "little")
    )))
    n, k = int(instance.n), int(instance.k)
    fixed = _rows_to_masks(instance.fixed_rows)
    free_count = k - len(fixed)
    full_mask = (1 << n) - 1

    best_masks, best_distance = None, -1
    for _ in range(RESTARTS):
        masks = list(fixed)
        while len(masks) < k:
            positions = rng.choice(n, size=max(1, n // 2), replace=False)
            mask = 0
            for position in positions.tolist():
                mask |= 1 << int(position)
            if mask and _rank(masks + [mask]) == len(masks) + 1:
                masks.append(mask)
        distance, count = weight_profile(masks)

        for _ in range(MOVES_PER_RESTART):
            if not free_count:
                break
            row = len(fixed) + int(rng.integers(0, free_count))
            bit = int(rng.integers(0, n))
            candidate = list(masks)
            candidate[row] ^= 1 << bit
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
