"""Miner-facing starter for the sparse regression competition.

Submit a file that defines `solve(instance)` and returns the feature indices you want
the referee to fit on. This file is a working submission exactly as it stands: it
mirrors `SparseRegression.baseline`, which is the score you have to beat.

Run it locally with:

    cd shared/competition/src
    python -m competition.sparse_regression.harness evaluate \\
        --submission competition/sparse_regression/baseline.py --seed 1

What you are given per instance:

    instance.X          (n_train, p) float64 — the training design
    instance.y          (n_train,)   float64 — the training response
    instance.X_holdout  (n_holdout, p)       — the scoring split
    instance.y_holdout  (n_holdout,)         — the scoring split
    instance.k          how many features you may select, at most

What you return: at most `k` unique feature indices (a list, an array, or a 0/1 mask of
length p). You do **not** submit coefficients — the referee refits ordinary least
squares on the training split using your features and measures mean squared error on the
holdout. Lower wins.

Because the fit is always done on the training split, there is no way to win by writing
coefficients that memorise the holdout. What the holdout buys you is an honest estimate
of out-of-sample error; what it costs you is that a subset chosen to minimise *training*
error will usually lose.

Where the gains are:
  * Forward selection never takes back an early pick. Swapping a selected feature for an
    unselected one, repeatedly, is the cheapest real improvement.
  * Judge a swap by cross-validation inside the training split, not by training residual
    sum of squares. Training RSS only ever falls, so a search driven by it fits noise.
  * On the decoys track, two columns can look nearly identical and only one carries a
    coefficient. Which twin you keep is most of the score.
  * On the wide track most of the budget goes on false positives if you screen by
    marginal correlation alone.
"""

from __future__ import annotations

import numpy as np


def solve(instance) -> np.ndarray:
    """Forward stepwise selection: greedily add the column that most reduces train RSS."""
    X = np.asarray(instance.X, dtype=np.float64)
    y = np.asarray(instance.y, dtype=np.float64)
    k = int(instance.k)
    n, p = X.shape

    usable = np.linalg.norm(X, axis=0) > 1e-12
    selected: list[int] = []
    basis = np.zeros((n, 0), dtype=np.float64)
    residual = y.copy()

    for _ in range(min(k, p)):
        candidates = X.copy()
        if basis.shape[1]:
            candidates = candidates - basis @ (basis.T @ candidates)
        norm2 = np.einsum("ij,ij->j", candidates, candidates)
        live = usable & (norm2 > 1e-10)
        if not np.any(live):
            break
        gain = np.zeros(p, dtype=np.float64)
        proj = candidates.T @ residual
        gain[live] = proj[live] ** 2 / norm2[live]
        gain[selected] = -np.inf
        best = int(np.argmax(gain))
        if not np.isfinite(gain[best]) or gain[best] <= 0.0:
            break
        direction = candidates[:, best] / np.sqrt(norm2[best])
        basis = np.column_stack([basis, direction])
        residual = residual - direction * float(direction @ residual)
        selected.append(best)

    return np.array(sorted(selected), dtype=np.int64)
