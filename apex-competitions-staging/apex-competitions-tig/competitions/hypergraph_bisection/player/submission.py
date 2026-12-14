"""Baseline submission for hypergraph_bisection.

Breadth-first linear ordering, cut into k equal consecutive chunks. BFS from the
highest-degree vertex keeps a net's vertices adjacent in the ordering, so most nets land
inside one chunk and the planted structure is partly recovered.

It is a working, scoring submission and a starting point — not a strong one. It commits to
one ordering and never repairs it, so every vertex that happens to land near a chunk
boundary stays stranded there.

Copy this file, beat it locally against the fixture, then submit.
"""

from __future__ import annotations


def solve(observation: dict) -> list[int]:
    """Assign every vertex to a part.

    observation:
        num_vertices   int               vertices, labelled 0..num_vertices-1
        k              int               number of parts
        max_part_size  int               no part may hold more than this many vertices
        nets           list[list[int]]   each net is the list of vertices it joins

    The objective is the number of nets whose vertices do not all share one part — lower
    is better. A part over `max_part_size` makes the answer invalid.

    Returns a list of num_vertices part labels in [0, k), one per vertex, in vertex order.
    """
    n = int(observation["num_vertices"])
    k = int(observation["k"])
    nets = observation["nets"]

    incident: list[list[int]] = [[] for _ in range(n)]
    for net_id, net in enumerate(nets):
        for vertex in net:
            incident[vertex].append(net_id)

    start = max(range(n), key=lambda v: len(incident[v]))

    seen = [False] * n
    order: list[int] = []
    queue: list[int] = []
    head = 0
    next_unseen = 0

    while len(order) < n:
        if head >= len(queue):
            # New component (or the very first vertex): the first seed is the
            # highest-degree vertex, later ones the lowest unvisited index.
            if not order:
                root = start
            else:
                while next_unseen < n and seen[next_unseen]:
                    next_unseen += 1
                if next_unseen >= n:
                    break
                root = next_unseen
            seen[root] = True
            order.append(root)
            queue.append(root)
        vertex = queue[head]
        head += 1
        for net_id in incident[vertex]:
            for other in nets[net_id]:
                if not seen[other]:
                    seen[other] = True
                    order.append(other)
                    queue.append(other)

    parts = [0] * n
    for slot, vertex in enumerate(order):
        parts[vertex] = min(k - 1, slot * k // n)
    return parts
