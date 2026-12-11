"""Starter submission for `max_cut`.

Copy this file, improve `solve`, submit it. The referee imports your file and calls
`solve(instance)` once per instance, so the module must define a callable named `solve`.

What you get:

    instance.num_vertices  int        n
    instance.edges         (m, 2) int64, u < v, no self-loops, no duplicates
    instance.weights       (m,)   int64, strictly positive
    instance.adj_ptr       (n+1,) int64  CSR offsets into the two arrays below
    instance.adj_nodes     (2m,)  int64  neighbours of vertex v at adj_ptr[v]:adj_ptr[v+1]
    instance.adj_weights   (2m,)  int64  the matching edge weights
    instance.num_edges     int
    instance.total_weight  int

What you return: an `(n,)` array of 0/1 side labels, one per vertex. Booleans are fine.
An edge pays its weight when its endpoints end up on opposite sides, and the total of
those payments is your score. **Higher is better.**

Every well-formed 0/1 vector is feasible — Max-Cut has no side constraints — so the only
way to be rejected is to return the wrong shape, a non-integer, a NaN, or a label that
is not 0 or 1. All the work is in the score.

This starter is the shipped baseline: degree-ordered greedy construction followed by one
full sweep of improving flips. It is the number you have to beat, so read it before you
replace it. Where the room is:

  * One sweep is not convergence. Repeating the sweep until no vertex wants to move is
    the obvious first improvement, and it is not enough on its own — that is a 1-opt
    local optimum, and single flips cannot escape a basin.
  * What does work is perturbation: converge, break the solution by flipping a chunk of
    vertices, converge again, and keep the result only if it improved. Random restarts
    are worse than useless here, because a random assignment starts at half the total
    weight and climbs back to a *worse* optimum than greedy found.
  * Keep an incremental gain table instead of rescoring from scratch. A flip only
    changes the gains of the flipped vertex and its neighbours.
  * Weighted and unweighted tracks reward different orderings; do not assume one tuning
    transfers.

Whatever you write must finish inside the per-instance time limit on the competition
page; an answer that arrives late scores the same as no answer at all.
"""

from __future__ import annotations

import numpy as np


def solve(instance) -> np.ndarray:
    """Degree-ordered greedy construction, then one full sweep of improving flips."""
    n = instance.num_vertices
    edges, weights = instance.edges, instance.weights

    # Total incident weight per vertex: the order the construction below walks in.
    strength = np.zeros(n, dtype=np.int64)
    np.add.at(strength, edges[:, 0], weights)
    np.add.at(strength, edges[:, 1], weights)
    order = np.argsort(-strength, kind="stable")

    adj_ptr, adj_nodes, adj_weights = instance.adj_ptr, instance.adj_nodes, instance.adj_weights

    sides = np.full(n, -1, dtype=np.int64)
    for vertex in order:
        v = int(vertex)
        lo, hi = adj_ptr[v], adj_ptr[v + 1]
        neighbours = adj_nodes[lo:hi]
        nweights = adj_weights[lo:hi]
        placed = sides[neighbours]
        on_zero = int(nweights[placed == 0].sum())
        on_one = int(nweights[placed == 1].sum())
        # Join the lighter side, so the heavier side's weight becomes cut weight.
        sides[v] = 1 if on_zero >= on_one else 0

    # --- one local-search sweep ---------------------------------------------------
    # Gains for every vertex in one vectorised pass over the edges: flipping a vertex
    # converts the weight it shares with same-side neighbours into cut weight and gives
    # up the weight it currently cuts, so the gain is `2 * agree - strength`.
    agree = np.zeros(n, dtype=np.int64)
    same_side = sides[edges[:, 0]] == sides[edges[:, 1]]
    if np.any(same_side):
        np.add.at(agree, edges[same_side, 0], weights[same_side])
        np.add.at(agree, edges[same_side, 1], weights[same_side])
    candidates = np.flatnonzero(2 * agree - strength > 0)

    for vertex in candidates:
        v = int(vertex)
        lo, hi = adj_ptr[v], adj_ptr[v + 1]
        if lo == hi:
            continue
        neighbours = adj_nodes[lo:hi]
        nweights = adj_weights[lo:hi]
        same = int(nweights[sides[neighbours] == sides[v]].sum())
        # Re-checked against the live assignment: an earlier flip in this same sweep may
        # already have removed this vertex's reason to move. Applying the whole batch at
        # once instead lets two neighbours flip together and undo each other.
        if 2 * same - int(strength[v]) > 0:
            sides[v] = 1 - sides[v]

    return sides
