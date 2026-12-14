"""Baseline submission for quadratic_assignment.

Rank matching: put the facility with the most total flow on the most central location, the
next busiest on the next most central, and so on. It is a working, scoring submission and a
starting point — not a strong one. It never looks at WHICH facilities talk to each other, only
at how much each one talks in total, so it misses the clustering completely.

Copy this file, beat it locally against the fixture, then submit.
"""

from __future__ import annotations


def solve(observation: dict) -> list[int]:
    """Assign each facility to a location.

    observation:
        n         int              number of facilities, and of locations
        flow      list[list[int]]  flow[i][j] is the traffic between facilities i and j
        distance  list[list[int]]  distance[a][b] is the distance between locations a and b

    Returns a permutation `perm` of 0..n-1: facility i is placed at location perm[i].
    Cost, which is MINIMISED, is sum over all pairs (i, j) of
    flow[i][j] * distance[perm[i]][perm[j]].
    """
    n = observation["n"]
    flow = observation["flow"]
    distance = observation["distance"]

    busiest = sorted(range(n), key=lambda i: -sum(flow[i]))
    central = sorted(range(n), key=lambda a: sum(distance[a]))

    perm = [0] * n
    for rank, facility in enumerate(busiest):
        perm[facility] = central[rank]
    return perm
