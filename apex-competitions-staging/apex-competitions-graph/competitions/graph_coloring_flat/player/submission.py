"""Baseline submission for the graph-colouring boards.

Largest-degree-first greedy colouring: order the vertices by degree, highest first, and give
each one the lowest colour none of its already-coloured neighbours is using. It is a working,
scoring submission and a starting point - not a strong one. It commits to a vertex order up
front and never revisits a choice, which is exactly where the colours it wastes come from.

Copy this file, beat it locally against the fixture, then submit.
"""

from __future__ import annotations

import numpy as np


def solve(observation: dict) -> list[int]:
    """Colour every vertex so that no edge joins two vertices of the same colour.

    observation:
        n      int               number of vertices, labelled 0..n-1
        edges  list[list[int]]   undirected edges as [u, v] pairs, u < v

    Returns a list of n non-negative integer colour labels, one per vertex, in vertex
    order. Labels need not be contiguous; only the number of distinct labels is scored.
    Fewer colours is better.
    """
    n = int(observation["n"])
    edges = np.asarray(observation["edges"], dtype=np.int64).reshape(-1, 2)

    neighbours: list[list[int]] = [[] for _ in range(n)]
    for u, v in edges.tolist():
        neighbours[u].append(v)
        neighbours[v].append(u)

    degree = np.array([len(nb) for nb in neighbours], dtype=np.int64)
    order = np.argsort(-degree, kind="stable")

    colours = [-1] * n
    for vertex in order.tolist():
        taken = {colours[w] for w in neighbours[vertex] if colours[w] >= 0}
        colour = 0
        while colour in taken:
            colour += 1
        colours[vertex] = colour
    return colours
