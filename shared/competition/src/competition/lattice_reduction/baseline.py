"""Starter submission for `lattice_reduction`.

Copy this file, improve `solve`, submit it. The referee imports your file and calls
`solve(instance)` once per instance, so the module must define a callable named `solve`.

What you get:

    instance.n                   dimension
    instance.q                   the modulus, an exact Python int (up to ~2**116)
    instance.multipliers         (n-1,) tuple of Python ints: a_1 .. a_{n-1}
    instance.basis               (n, n) tuple of tuples of Python ints
    instance.gaussian_heuristic  float, the normaliser your score is divided by

The lattice is the set of integer combinations of the rows of `instance.basis`:

    b_0 = (q, 0, ..., 0)
    b_i = (a_i, 0, ..., 1, ..., 0)      the 1 in position i

What you return: **one nonzero lattice vector**, as a sequence of `n` integers. A list
of Python ints is the safest form — entries beyond 2**63 do not survive a numpy integer
array — but a 1-D numpy integer array is accepted too.

Your score is `||v||_2 / gaussian_heuristic`. **Lower is better.**

Two ways to be rejected, both checked in exact integer arithmetic:

  * **the zero vector**, which is in every lattice and is not an answer;
  * **a vector that is not in the lattice.** Membership for this basis is the
    congruence `v[0] == sum(v[i] * a[i] for i >= 1)  (mod q)`. Being short is not
    enough; a vector that fails this is rejected outright, not scored badly.

This starter is the shipped baseline: LLL, run in two stages. A floating-point pass
pulls the entries down from the size of `q` to something small, then an exact integral
pass (de Weger's formulation, all Python integers) reduces the result properly with
delta = 99/100. It returns the shortest of all `n` rows of the reduced basis, not just
the first. That is the number you have to beat.

Where the room is:

  * **LLL has converged.** Running the baseline longer changes nothing — it stops at a
    fixed point. So the room is in doing something else, not more.
  * **Block reduction.** BKZ with a modest block size is the standard next step:
    enumerate the shortest vector in each projected block of the Gram-Schmidt basis and
    insert it. Block size trades quality against cost steeply.
  * **Sampling.** Take combinations of a few reduced basis vectors and then run Babai's
    nearest-plane algorithm on each against the remaining vectors. Raw combinations of
    a reduced basis are long and useless; it is the nearest-plane correction that makes
    them short.
  * **Randomised re-reduction.** Shear the basis by a random unimodular transform and
    reduce again. This works, but be aware you are buying quality with compute rather
    than with algorithm.
  * **Watch your precision.** A float64 Gram-Schmidt on the raw basis is wrong in these
    dimensions, silently. Reduce the entries first, or work in exact integers.

Whatever you write must finish inside the per-instance time limit on the competition
page; an answer that arrives late scores the same as no answer at all.
"""

from __future__ import annotations

import math

import numpy as np

#: Iteration caps, so that a pathological instance cannot become an unbounded loop.
FLOAT_LLL_MAX_STEPS = 100_000
EXACT_LLL_MAX_STEPS = 400_000

_DELTA_NUM = 99
_DELTA_DEN = 100


def _float_lll(basis: list[list[int]], delta: float = 0.99) -> list[list[int]]:
    """Floating-point LLL. Trusted only to shrink the entries, not to reduce properly."""
    n = len(basis)
    work = [row[:] for row in basis]
    floats = np.array([[float(x) for x in row] for row in work], dtype=np.float64)
    ortho = np.zeros((n, n), dtype=np.float64)
    mu = np.zeros((n, n), dtype=np.float64)
    norms = np.zeros(n, dtype=np.float64)
    valid = -1

    def recompute(i: int) -> None:
        residual = floats[i].copy()
        for j in range(i):
            if norms[j] > 0.0:
                coefficient = float(floats[i] @ ortho[j]) / norms[j]
                mu[i, j] = coefficient
                residual = residual - coefficient * ortho[j]
        ortho[i] = residual
        norms[i] = float(residual @ residual)

    def ensure(i: int) -> None:
        nonlocal valid
        while valid < i:
            valid += 1
            recompute(valid)

    ensure(1)
    k, steps = 1, 0
    while k < n and steps < FLOAT_LLL_MAX_STEPS:
        steps += 1
        ensure(k)
        for j in range(k - 1, -1, -1):
            if not math.isfinite(mu[k, j]):
                continue
            rounded = int(round(mu[k, j]))
            if rounded:
                source, target = work[j], work[k]
                for t in range(n):
                    target[t] -= rounded * source[t]
                floats[k] = [float(x) for x in target]
                mu[k, :j] -= rounded * mu[j, :j]
                mu[k, j] -= rounded
        if norms[k] >= (delta - mu[k, k - 1] ** 2) * norms[k - 1]:
            k += 1
        else:
            work[k], work[k - 1] = work[k - 1], work[k]
            floats[[k, k - 1]] = floats[[k - 1, k]]
            valid = min(valid, k - 2)
            k = max(k - 1, 1)
            ensure(k)
    return work


def _exact_lll(basis: list[list[int]]) -> list[list[int]]:
    """Integral LLL: exact Python-integer arithmetic, so the output really is reduced."""
    n = len(basis)
    work = [row[:] for row in basis]
    det = [0] * (n + 1)
    det[0] = 1
    lam = [[0] * n for _ in range(n)]

    def dot(x, y):
        return sum(p * r for p, r in zip(x, y))

    det[1] = dot(work[0], work[0])
    kmax = 0

    def reduce_against(k: int, l: int) -> None:
        if 2 * abs(lam[k][l]) <= det[l + 1]:
            return
        quotient = (2 * lam[k][l] + det[l + 1]) // (2 * det[l + 1])
        source, target = work[l], work[k]
        for t in range(n):
            target[t] -= quotient * source[t]
        lam[k][l] -= quotient * det[l + 1]
        for i in range(l):
            lam[k][i] -= quotient * lam[l][i]

    def swap(k: int) -> None:
        work[k], work[k - 1] = work[k - 1], work[k]
        for j in range(k - 1):
            lam[k][j], lam[k - 1][j] = lam[k - 1][j], lam[k][j]
        carried = lam[k][k - 1]
        replacement = (det[k - 1] * det[k + 1] + carried * carried) // det[k]
        for i in range(k + 1, kmax + 1):
            held = lam[i][k]
            lam[i][k] = (det[k + 1] * lam[i][k - 1] - carried * held) // det[k]
            lam[i][k - 1] = (replacement * held + carried * lam[i][k]) // det[k + 1]
        det[k] = replacement

    k, steps = 1, 0
    while k < n and steps < EXACT_LLL_MAX_STEPS:
        steps += 1
        if k > kmax:
            kmax = k
            for j in range(k + 1):
                value = dot(work[k], work[j])
                for i in range(j):
                    value = (det[i + 1] * value - lam[k][i] * lam[j][i]) // det[i]
                if j < k:
                    lam[k][j] = value
                else:
                    det[k + 1] = value
        reduce_against(k, k - 1)
        if (
            _DELTA_DEN * det[k + 1] * det[k - 1]
            < _DELTA_NUM * det[k] * det[k] - _DELTA_DEN * lam[k][k - 1] ** 2
        ):
            swap(k)
            k = max(1, k - 1)
        else:
            for l in range(k - 2, -1, -1):
                reduce_against(k, l)
            k += 1
    return work


def solve(instance) -> list[int]:
    """Two-stage LLL; return the shortest row of the reduced basis."""
    reduced = _exact_lll(_float_lll([list(row) for row in instance.basis]))
    best, best_norm = None, math.inf
    for row in reduced:
        if not any(row):
            continue
        length = math.sqrt(float(sum(x * x for x in row)))
        if length < best_norm:
            best, best_norm = row, length
    return list(best)
