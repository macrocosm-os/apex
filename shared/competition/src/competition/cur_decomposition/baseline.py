"""Miner-facing starter for the CUR decomposition competition.

Submit a file that defines `solve(instance)` and returns the columns and rows you want
the referee to use. This file is a working submission exactly as it stands: it mirrors
`CURDecomposition.baseline`, which is the score you have to beat.

Run it locally with:

    cd shared/competition/src
    python -m competition.cur_decomposition.harness evaluate \\
        --submission competition/cur_decomposition/baseline.py --seed 1

What you are given per instance:

    instance.matrix     (m, n) float64 — the matrix to approximate
    instance.k          how many columns and how many rows you may select
    instance.frobenius  ||A||_F, precomputed

What you return: a dict with `columns` and `rows`, each holding between 1 and k unique
integer indices. (A two-element sequence `(columns, rows)` is accepted too.) Lower
relative Frobenius error wins.

Where the easy gains are:
  * The two axes interact. Choosing rows that span what the chosen columns already
    cover wastes half your budget; the baseline picks each axis in isolation.
  * Leverage scores reward a column for being large, not for being *new*. A
    rank-revealing pivot order (scipy.linalg.qr(..., pivoting=True)) is a better start
    on instances with spiked columns.
  * The objective is cheap to evaluate, so local search over swaps pays.
"""

from __future__ import annotations

import numpy as np


def solve(instance) -> dict:
    """Top-k rank-k leverage scores on each axis, selected independently."""
    matrix = np.asarray(instance.matrix, dtype=np.float64)
    k = int(instance.k)

    left, _, right_t = np.linalg.svd(matrix, full_matrices=False)
    left_k = left[:, :k]
    right_k = right_t[:k, :]

    column_leverage = np.einsum("ij,ij->j", right_k, right_k)
    row_leverage = np.einsum("ij,ij->i", left_k, left_k)

    columns = np.sort(np.argsort(-column_leverage, kind="stable")[:k])
    rows = np.sort(np.argsort(-row_leverage, kind="stable")[:k])
    return {"columns": columns.astype(np.int64), "rows": rows.astype(np.int64)}
