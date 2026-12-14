"""Baseline submission for bin_packing_triplet.

Conflict-aware first-fit-decreasing: sort the items largest first and drop each into the
first open bin that has room for it and holds nothing it conflicts with. It is a working,
scoring submission and a real algorithm — but it never asks whether a bin can be *closed
exactly*, and on these instances that is where the bins are.

Copy this file, beat it locally against the fixture, then submit.
"""

from __future__ import annotations


def solve(observation: dict) -> list[int]:
    """Assign every item to a bin.

    observation:
        sizes      list[int]              size of each item
        capacity   int                    capacity of every bin (all bins are identical)
        num_items  int                    len(sizes), for convenience
        conflicts  list[[int, int]]       undirected pairs that may NOT share a bin  (always empty here: this competition has no conflicts)

    Returns a list of length num_items: bin index for each item, in item order. Bin
    indices may be any integers in [0, num_items); only how many distinct ones you use
    matters, and fewer is better.
    """
    sizes = observation["sizes"]
    capacity = observation["capacity"]
    n = len(sizes)

    conflicts: list[set] = [set() for _ in range(n)]
    for u, v in observation["conflicts"]:
        conflicts[u].add(v)
        conflicts[v].add(u)

    assignment = [0] * n
    loads: list[int] = []
    members: list[set] = []

    for item in sorted(range(n), key=lambda i: -sizes[i]):
        for b in range(len(loads)):
            if loads[b] + sizes[item] <= capacity and not (conflicts[item] & members[b]):
                loads[b] += sizes[item]
                members[b].add(item)
                assignment[item] = b
                break
        else:
            loads.append(sizes[item])
            members.append({item})
            assignment[item] = len(loads) - 1

    return assignment
