"""Baseline submission for influence_max_weighted_cascade.

Top-out-degree: take the k nodes with the most outgoing edges. It is the obvious first
answer and it is a working, scoring submission — but it has no notion of *overlap*, so it
happily spends several seeds inside one neighbourhood that the first of them already
covers. Everything above it comes from reasoning about what a seed adds, not what it
reaches on its own.

Copy this file, beat it locally against the fixture, then submit.
"""

from __future__ import annotations


def solve(observation: dict) -> list[int]:
    """Choose up to k seed nodes.

    observation:
        num_nodes  int                  nodes are 0 .. num_nodes - 1
        k          int                  the most seeds you may return (fewer is allowed)
        edges      list[[int, int]]     directed edges, influence flows tail -> head
        probs      list[float]          probs[e] is the activation probability of edges[e]

    You are scored on the mean number of nodes activated by your seed set under the
    Independent Cascade model, over a set of draws fixed per task and not provided here.
    Estimate the spread yourself.

    Returns the chosen node indices (distinct, at most k of them).
    """
    n = observation["num_nodes"]
    k = observation["k"]

    out_degree = [0] * n
    for u, _v in observation["edges"]:
        out_degree[u] += 1

    order = sorted(range(n), key=lambda v: -out_degree[v])
    return sorted(order[:k])
