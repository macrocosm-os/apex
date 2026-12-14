"""Baseline submission for lattice_reduction.

Two-stage LLL — a fast float pass to pull the entry magnitudes down, then an exact integral
pass (de Weger's formulation) run to its genuine fixed point with delta = 99/100 — and then
it returns **b_0, the first row of the reduced basis**.

That last choice is the whole gap. LLL guarantees b_0 is short; it does not guarantee b_0 is
the shortest row it produced. Scanning all n rows is free and strictly better. That is the
first thing to fix, and it will not be the last: beyond it, beating LLL means doing something
LLL does not do — block reduction, enumeration, or sampling — not running LLL harder, because
LLL has converged.

Copy this file, beat it locally against the fixture, then submit.
"""

from __future__ import annotations

import math

import numpy as np

FLOAT_LLL_MAX_STEPS = 100_000
EXACT_LLL_MAX_STEPS = 400_000
_LLL_DELTA_NUM = 99
_LLL_DELTA_DEN = 100


def _float_lll(basis: list[list[int]], delta: float = 0.99) -> list[list[int]]:
    """Floating-point LLL: fast, and used only to pull the magnitudes down.

    The starting basis has entries of size `q`, far past what a float64 Gram-Schmidt can
    represent accurately, so this stage is NOT trusted to produce an LLL-reduced basis. It is
    trusted only to produce a basis with small entries, which makes the exact stage cheap.
    """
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
    """Integral LLL (de Weger's formulation): exact, and the stage that is trusted.

    Every quantity is a Python integer and every division is exact, so the output is a
    genuinely LLL-reduced basis with delta = 99/100 — no floating-point Gram-Schmidt and no
    silent loss of reducedness in high dimension.
    """
    n = len(basis)
    work = [row[:] for row in basis]
    det = [0] * (n + 1)
    det[0] = 1
    lam = [[0] * n for _ in range(n)]

    def dot(x: list[int], y: list[int]) -> int:
        return sum(p * r for p, r in zip(x, y))

    det[1] = dot(work[0], work[0])
    kmax = 0

    def reduce_against(k: int, l: int) -> None:  # noqa: E741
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
            _LLL_DELTA_DEN * det[k + 1] * det[k - 1]
            < _LLL_DELTA_NUM * det[k] * det[k] - _LLL_DELTA_DEN * lam[k][k - 1] ** 2
        ):
            swap(k)
            k = max(1, k - 1)
        else:
            for l in range(k - 2, -1, -1):  # noqa: E741
                reduce_against(k, l)
            k += 1
    return work


def solve(observation: dict) -> list[int]:
    """Return one nonzero vector of the lattice, as n integers.

    observation:
        n               int              the dimension
        q               int              the modulus; the lattice determinant is exactly q
        multipliers     list[int]        a_1 .. a_{n-1}
        basis           list[list[int]]  the n x n generating basis
        max_entry_bits  int              entries must satisfy |v_i| <= 2**160

    A vector is in the lattice exactly when v[0] - sum(v[i] * a[i]) is divisible by q, which
    every integer combination of the basis rows satisfies by construction.

    Scoring is the reference reducer's norm divided by yours, averaged over tasks, higher is
    better. A vector that is not in the lattice, or is zero, scores zero for that task.
    """
    basis = [list(row) for row in observation["basis"]]
    reduced = _exact_lll(_float_lll(basis))
    return [int(x) for x in reduced[0]]
