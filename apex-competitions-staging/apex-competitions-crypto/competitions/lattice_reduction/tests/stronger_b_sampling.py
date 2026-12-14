"""Headroom probe, rung two: LLL, then sampling reduction, then randomised re-reductions.
Not shipped to miners.

This is the evidence that LLL leaves room, and that the room is algorithmic rather than
budgetary. The ordering matters:

* Sampling reduction (Schnorr's random sampling, Babai-corrected) does the work, on the
  baseline's own converged basis, without reducing anything again. LLL cannot reach these
  vectors however long it runs, because it has already stopped.
* Randomised restarts add the rest. These ARE budget — the same reduction from a different
  corner of the lattice — and they are kept small and reported separately for that reason.

Raw combinations of a reduced basis are long and useless; it is the nearest-plane correction
afterwards that makes them short. The whole batch is carried through the correction as one
float64 matrix, which is what makes it affordable on two cores.
"""

import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "player"))
from submission import _exact_lll, _float_lll  # noqa: E402

SAMPLE_ROUNDS = 6
SAMPLE_WIDTH = 10
RESTARTS = 4


def _norm(vector):
    return math.sqrt(float(sum(int(x) * int(x) for x in vector)))


def _shortest_row(rows):
    best, best_sq = None, None
    for row in rows:
        if not any(row):
            continue
        sq = sum(int(x) * int(x) for x in row)
        if best_sq is None or sq < best_sq:
            best, best_sq = row, sq
    return list(best) if best is not None else [0] * len(rows)


def _gram_schmidt(rows):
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


def _sampling_round(reduced, indices):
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


def _random_unimodular_mix(rows, rng):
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


def solve(observation):
    rng = np.random.default_rng(observation["q"] % (1 << 62))
    reduced = _exact_lll(_float_lll([list(r) for r in observation["basis"]]))
    best = _shortest_row(reduced)
    best_norm = _norm(best)

    def consider(candidate):
        nonlocal best, best_norm
        if candidate is None:
            return
        length = _norm(candidate)
        if 0.0 < length < best_norm:
            best, best_norm = list(candidate), length

    def sample_over(rows):
        width = min(SAMPLE_WIDTH, len(rows))
        consider(_sampling_round(rows, list(range(len(rows) - width, len(rows)))))
        for _ in range(SAMPLE_ROUNDS - 1):
            low = max(1, len(rows) // 3)
            picked = rng.choice(np.arange(low, len(rows)), size=width, replace=False)
            consider(_sampling_round(rows, sorted(int(i) for i in picked)))

    sample_over(reduced)
    current = reduced
    for _ in range(RESTARTS):
        rerun = _exact_lll(_random_unimodular_mix(current, rng))
        consider(_shortest_row(rerun))
        if _norm(_shortest_row(rerun)) <= _norm(_shortest_row(current)):
            current = rerun
    return [int(x) for x in best]
