"""Starter submission for `hypergraph_partitioning`.

Copy this file, improve `solve`, submit it. The referee imports your file and calls
`solve(instance)` once per instance, so the module must define a callable named `solve`.

What you get:

    instance.num_vertices  int        n
    instance.num_nets      int        m
    instance.net_ptr       (m+1,) int64  net i owns net_vertices[net_ptr[i]:net_ptr[i+1]]
    instance.net_vertices  (nnz,) int64  the pins, sorted within each net
    instance.vertex_ptr    (n+1,) int64  the transpose: vertex v is in nets
    instance.vertex_nets   (nnz,) int64    vertex_nets[vertex_ptr[v]:vertex_ptr[v+1]]
    instance.k             int        number of parts
    instance.epsilon       float      balance tolerance
    instance.max_part_size int        floor((1 + epsilon) * n / k) — a hard limit

What you return: an `(n,)` array of part labels in `[0, k)`, one per vertex. The number
of nets spanning more than one part is your score. **Lower is better.**

Balance is a **hard constraint, not a penalty**: no part may hold more than
`instance.max_part_size` vertices. Putting everything in part 0 cuts nothing and is
rejected, not scored. A rejected submission counts as a loss on that instance.

This starter is the shipped baseline: a breadth-first vertex ordering cut into k equal
consecutive chunks, then one boundary-refinement pass. It is the number you have to
beat, so read it before you replace it. Where the room is:

  * One refinement pass is not convergence. Running the pass until no improving move
    remains is the obvious first step — and it is only a first step, because a pass that
    accepts only strictly-improving moves cannot cross a barrier.
  * Fiduccia-Mattheyses proper does cross one: it moves the best-gain vertex even when
    the gain is negative, tracks the best prefix of the move sequence, and rolls back to
    it. That is the classic and it is worth implementing.
  * On the tight-balance track most single-vertex moves are blocked by the limit.
    **Swaps** — exchange a vertex in part A with one in part B — keep sizes fixed and
    are the only way to make progress there.
  * The real win is multilevel: coarsen the hypergraph by merging strongly-connected
    vertices, partition the small version well, then uncoarsen and refine at each level.
    That is what hMETIS does and it is why it beats a flat refiner.
  * The BFS ordering commits to one root. Trying several and keeping the best is cheap.

Whatever you write must finish inside the per-instance time limit on the competition
page; an answer that arrives late scores the same as no answer at all.
"""

from __future__ import annotations

import numpy as np


def solve(instance) -> np.ndarray:
    """BFS ordering, sliced into k chunks, then one boundary-refinement pass."""
    n = instance.num_vertices
    k = instance.k

    order = _bfs_order(instance)
    parts = np.empty(n, dtype=np.int64)
    # Chunk boundaries so no chunk exceeds ceil(n/k); with epsilon >= 0 that always
    # satisfies the balance constraint the verifier enforces.
    bounds = np.linspace(0, n, k + 1).astype(np.int64)
    for part in range(k):
        parts[order[bounds[part] : bounds[part + 1]]] = part
    return _refine(instance, parts, passes=1)


def _bfs_order(instance, start: int | None = None) -> np.ndarray:
    """A breadth-first vertex ordering over the net incidence.

    Deterministic: starts from the highest-degree vertex (ties broken by index) and
    expands nets and their vertices in stored order. No set iteration anywhere — a set's
    order is stable within a process but is not something to stake a leaderboard on.
    """
    n = instance.num_vertices
    degree = np.diff(instance.vertex_ptr)
    start = int(np.argmax(degree)) if start is None else int(start)

    seen = np.zeros(n, dtype=bool)
    order = np.empty(n, dtype=np.int64)
    filled = 0
    queue: list[int] = []
    head = 0
    next_unseen = 0

    while filled < n:
        if head >= len(queue):
            # A new component, or the very first vertex.
            if filled == 0:
                root = start
            else:
                while next_unseen < n and seen[next_unseen]:
                    next_unseen += 1
                if next_unseen >= n:
                    break
                root = next_unseen
            seen[root] = True
            order[filled] = root
            filled += 1
            queue.append(root)

        vertex = queue[head]
        head += 1
        nets = instance.vertex_nets[instance.vertex_ptr[vertex] : instance.vertex_ptr[vertex + 1]]
        for net in nets:
            lo, hi = instance.net_ptr[net], instance.net_ptr[net + 1]
            for other in instance.net_vertices[lo:hi]:
                o = int(other)
                if not seen[o]:
                    seen[o] = True
                    order[filled] = o
                    filled += 1
                    queue.append(o)

    if filled == n:
        return order
    return np.concatenate([order[:filled], np.flatnonzero(~seen)])


def _refine(instance, parts: np.ndarray, passes: int) -> np.ndarray:
    """Boundary refinement that respects the balance limit.

    Each pass walks the vertices sitting on a cut net and moves any whose relocation
    strictly reduces the cut count, skipping targets that would breach the limit. The
    (m, k) pin-count matrix is maintained incrementally; recomputing the cut after every
    candidate move would be correct and far too slow.
    """
    parts = np.asarray(parts, dtype=np.int64).copy()
    k = instance.k
    limit = instance.max_part_size

    owner = np.repeat(np.arange(instance.num_nets, dtype=np.int64), np.diff(instance.net_ptr))
    counts = np.zeros((instance.num_nets, k), dtype=np.int64)
    np.add.at(counts, (owner, parts[instance.net_vertices]), 1)
    nonzero = (counts > 0).sum(axis=1)  # distinct parts touched, per net
    sizes = np.bincount(parts, minlength=k).astype(np.int64)

    vertex_ptr, vertex_nets = instance.vertex_ptr, instance.vertex_nets
    net_ptr, net_vertices = instance.net_ptr, instance.net_vertices

    def move_gain(vertex: int, source: int, target: int) -> int:
        gain = 0
        for net in vertex_nets[vertex_ptr[vertex] : vertex_ptr[vertex + 1]]:
            touched = nonzero[net]
            after = (
                touched
                - (1 if counts[net, source] == 1 else 0)
                + (1 if counts[net, target] == 0 else 0)
            )
            gain += (1 if touched > 1 else 0) - (1 if after > 1 else 0)
        return gain

    def apply_move(vertex: int, source: int, target: int) -> None:
        for net in vertex_nets[vertex_ptr[vertex] : vertex_ptr[vertex + 1]]:
            if counts[net, source] == 1:
                nonzero[net] -= 1
            counts[net, source] -= 1
            if counts[net, target] == 0:
                nonzero[net] += 1
            counts[net, target] += 1
        parts[vertex] = target
        sizes[source] -= 1
        sizes[target] += 1

    for _ in range(max(0, passes)):
        cut_nets = np.flatnonzero(nonzero > 1)
        if cut_nets.size == 0:
            break
        # Only a vertex on a cut net can have positive gain, so the sweep is over the
        # boundary rather than over all n vertices.
        boundary = np.unique(
            np.concatenate([net_vertices[net_ptr[net] : net_ptr[net + 1]] for net in cut_nets])
        )

        moved = 0
        for vertex in boundary:
            v = int(vertex)
            source = int(parts[v])
            best_target, best_gain = -1, 0
            for target in range(k):
                if target == source or sizes[target] + 1 > limit:
                    continue
                gain = move_gain(v, source, target)
                if gain > best_gain:
                    best_target, best_gain = target, gain
            if best_target >= 0:
                apply_move(v, source, best_target)
                moved += 1
        if moved == 0:
            break

    return parts
