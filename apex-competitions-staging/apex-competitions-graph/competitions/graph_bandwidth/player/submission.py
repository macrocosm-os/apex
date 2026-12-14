"""Baseline submission for graph_bandwidth.

A plain breadth-first ordering from vertex 0: visit the graph level by level and write the
vertices down in the order they are reached. It is a working, scoring submission and a
starting point — not a strong one. It takes the first start vertex it is given, keeps
neighbours in whatever order they happen to appear, and never revisits a placement.

Copy this file, beat it locally against the fixture, then submit.
"""

from __future__ import annotations

from collections import deque


def solve(observation: dict) -> list[int]:
    """Lay the vertices out in a line.

    observation:
        n      int                      number of vertices, labelled 0..n-1
        edges  list[[int, int]]         undirected edges, each listed once

    Returns an ordering: a permutation `order` of 0..n-1 where order[p] is the vertex that
    sits in position p. The cost, which is MINIMISED, is the bandwidth of that layout: the
    largest difference in position between the two ends of any edge.
    """
    n = observation["n"]
    neighbours: list[list[int]] = [[] for _ in range(n)]
    for u, v in observation["edges"]:
        neighbours[u].append(v)
        neighbours[v].append(u)

    seen = [False] * n
    order: list[int] = []
    for root in range(n):
        if seen[root]:
            continue
        seen[root] = True
        queue = deque([root])
        while queue:
            u = queue.popleft()
            order.append(u)
            for v in neighbours[u]:
                if not seen[v]:
                    seen[v] = True
                    queue.append(v)
    return order
