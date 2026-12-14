"""Baseline submission for maximum_clique.

One greedy pass in order of overall degree: walk the vertices from most connected to least,
keeping a vertex whenever it is adjacent to everything kept so far. It is a working, scoring
submission and a starting point — not a strong one. Overall degree is close to uninformative
on these graphs, and a single pass can never undo an early choice that blocks a much larger
clique later.

Copy this file, beat it locally against the fixture, then submit.
"""

from __future__ import annotations


def solve(observation: dict) -> list[int]:
    """Return the vertices of a clique: a set of vertices that are all pairwise adjacent.

    observation:
        n          int                   number of vertices, labelled 0..n-1
        adjacency  list[list[int]]       adjacency[v] is the sorted list of v's neighbours

    The score for a task is the size of the clique returned, relative to the size the
    competition's reference solver finds. A set of vertices that is not a clique scores
    zero for that task, so check before returning.
    """
    n = observation["n"]
    adjacency = observation["adjacency"]
    neighbours = [set(row) for row in adjacency]

    order = sorted(range(n), key=lambda v: -len(adjacency[v]))

    clique: list[int] = []
    for v in order:
        if all(v in neighbours[u] for u in clique):
            clique.append(v)
    return sorted(clique)
