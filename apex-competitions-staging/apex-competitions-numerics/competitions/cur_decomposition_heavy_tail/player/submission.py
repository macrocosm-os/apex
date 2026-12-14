"""Baseline submission for the CUR decomposition competitions.

Largest-norm selection: take the k columns with the biggest Euclidean norm and the k rows
with the biggest Euclidean norm. It is a real method -- norm sampling is the first thing
the CUR literature tried -- and a working, scoring submission. It is not a strong one: it
rewards a column for being large rather than for being *new*, so it spends picks on
columns that duplicate each other and on columns whose size is noise.

Copy this file, beat it locally against the fixture, then submit.

observation:
    matrix  list[list[float]]  the (m, n) matrix to approximate
    k       int                how many columns and how many rows you may select
    m, n    int                its shape

Return a dict with `columns` and `rows`, each holding between 1 and k unique indices. A
two-element sequence `(columns, rows)` is accepted too. The referee measures

    || A - P_C A P_R ||_F / || A ||_F

where P_C projects onto the span of your columns and P_R onto the span of your rows.
Lower error wins, and the score is the reference's error over yours.

Where the gains are:
  * Rank-k leverage scores are the textbook rule and the yardstick you are scored
    against. They are a real improvement on norms, and they are reachable in one SVD.
  * Leverage still rewards a column for being energetic rather than for being
    independent of the ones you already hold. A rank-revealing pivot order
    (`scipy.linalg.qr(..., pivoting=True)`, or your own Gram-Schmidt with pivoting) picks
    mutually well-conditioned columns instead.
  * The two axes interact, and both of the rules above choose each axis in isolation.
    Rows that only span what your columns already cover waste half the budget.
  * The objective is cheap to evaluate, so local search over swaps pays -- but budget it
    in evaluations, because each trial costs a pair of QRs over the whole matrix.
"""

from __future__ import annotations

import numpy as np


def solve(observation: dict) -> dict:
    """Top-k columns and top-k rows by Euclidean norm."""
    matrix = np.asarray(observation["matrix"], dtype=np.float64)
    budget = int(observation["k"])

    column_norms = np.einsum("ij,ij->j", matrix, matrix)
    row_norms = np.einsum("ij,ij->i", matrix, matrix)

    columns = np.sort(np.argsort(-column_norms, kind="stable")[:budget])
    rows = np.sort(np.argsort(-row_norms, kind="stable")[:budget])
    return {
        "columns": [int(i) for i in columns],
        "rows": [int(i) for i in rows],
    }
