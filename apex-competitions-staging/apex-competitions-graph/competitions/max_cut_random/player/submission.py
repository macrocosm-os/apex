"""Baseline submission for the Max-Cut boards.

Heaviest-first greedy construction, then a single improving sweep. Visit the vertices in
order of total incident weight, put each on whichever side its already-placed neighbours
argue against, then make one pass flipping vertices that are obviously on the wrong side.

It is a working, scoring submission and a starting point - not a strong one. One sweep does
not reach a local optimum, and a local optimum is itself only the beginning on Max-Cut:
single-vertex flips cannot climb out of a basin.

Copy this file, beat it locally against the fixture, then submit.
"""

from __future__ import annotations

import numpy as np


def solve(observation: dict) -> list[int]:
    """Assign each vertex to side 0 or side 1.

    observation:
        n        int              number of vertices, labelled 0..n-1
        edges    list[list[int]]  undirected edges as [u, v] pairs, u < v
        weights  list[int]        weight of each edge, in the same order as `edges`

    Returns a list of n labels, each 0 or 1, in vertex order. An edge pays its weight when
    its endpoints end up on opposite sides; more cut weight is better. Every 0/1 assignment
    is feasible, so there is nothing to satisfy - only something to maximise.
    """
    n = int(observation["n"])
    edges = np.asarray(observation["edges"], dtype=np.int64).reshape(-1, 2)
    weights = np.asarray(observation["weights"], dtype=np.int64)

    strength = np.zeros(n, dtype=np.int64)
    np.add.at(strength, edges[:, 0], weights)
    np.add.at(strength, edges[:, 1], weights)

    # CSR adjacency, so "what do my neighbours say?" costs one slice.
    sources = np.concatenate([edges[:, 0], edges[:, 1]])
    targets = np.concatenate([edges[:, 1], edges[:, 0]])
    doubled = np.concatenate([weights, weights])
    order = np.argsort(sources, kind="stable")
    adj_nodes, adj_weights = targets[order], doubled[order]
    adj_ptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(sources, minlength=n).astype(np.int64), out=adj_ptr[1:])

    sides = np.full(n, -1, dtype=np.int64)
    for vertex in np.argsort(-strength, kind="stable"):
        v = int(vertex)
        lo, hi = int(adj_ptr[v]), int(adj_ptr[v + 1])
        placed = sides[adj_nodes[lo:hi]]
        nweights = adj_weights[lo:hi]
        on_zero = int(nweights[placed == 0].sum())
        on_one = int(nweights[placed == 1].sum())
        sides[v] = 1 if on_zero >= on_one else 0

    # One improving sweep. Gains for every vertex in one vectorised pass, then the flips are
    # applied one at a time so later vertices see earlier ones.
    agree = np.zeros(n, dtype=np.int64)
    same_side = sides[edges[:, 0]] == sides[edges[:, 1]]
    if np.any(same_side):
        np.add.at(agree, edges[same_side, 0], weights[same_side])
        np.add.at(agree, edges[same_side, 1], weights[same_side])
    for vertex in np.flatnonzero(2 * agree - strength > 0):
        v = int(vertex)
        lo, hi = int(adj_ptr[v]), int(adj_ptr[v + 1])
        neighbours = adj_nodes[lo:hi]
        same = int(adj_weights[lo:hi][sides[neighbours] == sides[v]].sum())
        if 2 * same - int(strength[v]) > 0:
            sides[v] = 1 - sides[v]

    return sides.tolist()
