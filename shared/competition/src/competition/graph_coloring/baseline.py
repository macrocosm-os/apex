"""Starter submission for the graph colouring competition.

Copy this file, improve `solve`, submit it. A submission is a Python file defining a
callable `solve(instance)` that returns a colouring.

What you get
------------
`instance` has:

    instance.n           number of vertices
    instance.edges       (m, 2) int64 array of undirected edges, u < v
    instance.neighbours  tuple of n int64 arrays, the adjacency lists
    instance.family      "flat", "gnp" or "leighton"
    instance.planted_k   the planted colour count, or 0 when none was planted

What you return
---------------
A length-`n` sequence of non-negative integers: `colour[v]` is the colour of vertex
`v`. Labels do not have to be contiguous or start at zero — only the number of
*distinct* labels is scored. Every edge must join two different colours; a single
monochromatic edge makes the whole submission infeasible on that instance, which
scores zero, so check before you return.

Lower is better. Your score is measured against the DSATUR colouring below on the
same instance.

Where to go from here
---------------------
DSATUR is one pass and cannot undo a bad early choice. The usual next steps are
Kempe-chain recolouring, TabuCol (Hertz & de Werra, 1987), or a hybrid evolutionary
algorithm such as HEA (Galinier & Hao, 1999). On the planted families, remember that a
colouring with `planted_k` colours is known to exist.
"""

from __future__ import annotations

import numpy as np


def solve(instance) -> np.ndarray:
    """DSATUR: repeatedly colour the vertex with the most distinct coloured neighbours."""
    n = instance.n
    neighbours = instance.neighbours
    degree = np.array([nb.size for nb in neighbours], dtype=np.int64)

    used = np.zeros((n, n), dtype=bool)  # used[v, c]: a neighbour of v already has c
    saturation = np.zeros(n, dtype=np.int64)
    colours = np.full(n, -1, dtype=np.int64)
    uncoloured = np.ones(n, dtype=bool)

    for _ in range(n):
        candidates = np.flatnonzero(uncoloured)
        sat = saturation[candidates]
        best = candidates[sat == sat.max()]
        v = int(best[degree[best].argmax()])  # ties: highest degree, then lowest index

        colour = int(np.argmin(used[v]))  # smallest colour no neighbour is using
        colours[v] = colour
        uncoloured[v] = False

        nb = neighbours[v]
        if nb.size:
            fresh = nb[~used[nb, colour]]
            used[fresh, colour] = True
            saturation[fresh] += 1

    return colours
