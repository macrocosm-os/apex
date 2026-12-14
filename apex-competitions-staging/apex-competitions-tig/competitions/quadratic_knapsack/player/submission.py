"""Baseline submission for quadratic_knapsack.

Greedy by value density, ignoring the interaction bonuses entirely. It is a working,
scoring submission and a starting point — not a strong one. The bonuses are where the
value is; this leaves them on the table.

Copy this file, beat it locally against the fixture, then submit.
"""

from __future__ import annotations


def solve(observation: dict) -> list[int]:
    """Choose item indices to put in the knapsack.

    observation:
        weights       list[int]        weight of each item
        values        list[int]        standalone value of each item
        interactions  list[list[int]]  symmetric; interactions[i][j] is the bonus paid
                                       when items i and j are both selected
        capacity      int              total weight allowed

    Returns the indices of the chosen items.
    """
    weights = observation["weights"]
    values = observation["values"]
    capacity = observation["capacity"]

    order = sorted(range(len(weights)), key=lambda i: -values[i] / weights[i])

    chosen: list[int] = []
    remaining = capacity
    for idx in order:
        if weights[idx] <= remaining:
            chosen.append(idx)
            remaining -= weights[idx]
    return sorted(chosen)
