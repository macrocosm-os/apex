"""Baseline submission for the sparse regression competitions.

Marginal screening: rank the features by how strongly they correlate with the response on
their own, take the top `k`. It is a real method -- sure independence screening -- and a
working, scoring submission. It is not a strong one: it judges every feature in isolation,
so it cannot tell a feature that carries signal from one that merely tracks a feature that
does, and it never reconsiders a pick.

Copy this file, beat it locally against the fixture, then submit.

observation:
    X  list[list[float]]  the (n_train, p) training design
    y  list[float]        the (n_train,) training response
    k  int                how many features you may select, at most
    p  int                how many features there are

Return between 1 and k unique column indices, as a list, an array, or a 0/1 mask of
length p. You do not submit coefficients: the referee refits ordinary least squares on the
training split using your features and measures mean squared error on a held-out split
drawn from the same distribution, which you never see. Lower error wins, and the score is
the reference's error over yours.

Where the gains are:
  * Forward stepwise selection -- orthogonalise the remaining columns against what you
    have already taken, then add the one that explains the most of what is left -- beats
    marginal screening outright, and is the yardstick you are scored against.
  * Nothing stops you reconsidering. Swapping a selected feature for an unselected one,
    repeatedly, is the cheapest real improvement on top of that.
  * Judge a swap by cross-validation inside the training split, not by training residual
    sum of squares. Training RSS only ever falls, so a search driven by it fits noise and
    loses out of sample.
"""

from __future__ import annotations

import numpy as np


def solve(observation: dict) -> list[int]:
    """Top-k features by absolute marginal correlation with the response."""
    design = np.asarray(observation["X"], dtype=np.float64)
    response = np.asarray(observation["y"], dtype=np.float64)
    budget = int(observation["k"])

    centred = design - design.mean(axis=0, keepdims=True)
    scale = np.linalg.norm(centred, axis=0)
    scale[scale < 1e-12] = np.inf
    strength = np.abs(centred.T @ (response - response.mean())) / scale

    order = np.argsort(-strength, kind="stable")[:budget]
    return sorted(int(i) for i in order)
