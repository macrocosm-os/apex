"""Starter submission for `keller_graph`.

Copy this file, improve `solve`, submit it. The referee imports your file and calls
`solve(instance)` once per instance, so the module must define a callable named `solve`.

What you get:

    instance.dim           int          d
    instance.symbols       int          s (always even)
    instance.num_vertices  int          V = s ** d
    instance.vertices      (V, d) int8  vertex i is the base-s digits of i, most
                                        significant first
    instance.adjacency     (V, W) uint64  packed bitset; bit j of row i is set iff
                                        vertex i is adjacent to vertex j, with bit j
                                        living in word j // 64 at position j % 64
    instance.degree        int          every vertex has this many neighbours
    instance.seed          bytes        32 bytes, fresh each round

The adjacency rule, should you want to recompute it: `u` and `v` are adjacent when they
differ in at least two coordinates **and** some coordinate differs by exactly
`symbols // 2`.

What you return: a 1-D array of vertex indices that are pairwise adjacent, or a 0/1
indicator vector of length `V`. Your score is how many vertices it contains. **Higher is
better.** A set that is not a clique is rejected and scores zero for that instance, so
check before you submit.

This starter is the shipped baseline: greedy construction from 64 evenly spaced starting
vertices, each time taking the candidate that keeps the most candidates alive. It is the
standard construction heuristic and it is the number you have to beat.

Where the room is:

  * Greedy cannot undo a choice. The single most valuable move is the opposite one:
    when the candidate set empties, drop a vertex or two from the clique you have and
    keep going. That lets the search walk sideways between equally large cliques and
    leave the basin greedy fell into, and it is most of the gap on these tracks.
  * Randomise the tie-break and restart often. Taking a random choice among the best few
    candidates, rather than always the single best, is cheap and already worth several
    vertices. Be aware that the organisers measured this: it recovers roughly half the
    gap between the baseline and a good local search, so it is the first thing everyone
    will do, not an edge.
  * Work in bitsets. `instance.adjacency` is already packed; `numpy.bitwise_count` on
    `adjacency[candidates] & mask` gives you every candidate's degree inside the
    candidate set in one vectorised call. A Python set-of-neighbours implementation will
    be too slow to search anything.
  * Know the ceiling before you tune. The clique numbers of `G(5, 4)` and `G(6, 4)` are
    28 and 60; they are published and they are hard. `G(5, 6)` has no published clique
    number, which makes it the track where a new number is actually possible.
"""

from __future__ import annotations

import numpy as np

BASELINE_STARTS = 64


def _members(mask: np.ndarray, num_vertices: int) -> np.ndarray:
    """Indices of the set bits in one packed bitset row."""
    return np.flatnonzero(np.unpackbits(mask.view(np.uint8), bitorder="little")[:num_vertices])


def solve(instance) -> np.ndarray:
    """Greedy clique construction from evenly spaced starting vertices."""
    adjacency = instance.adjacency
    num_vertices = int(instance.num_vertices)
    stride = max(1, num_vertices // BASELINE_STARTS)

    best: list[int] = []
    for start in range(0, num_vertices, stride):
        clique = [int(start)]
        candidates = adjacency[start].copy()
        while True:
            members = _members(candidates, num_vertices)
            if members.size == 0:
                break
            scores = np.bitwise_count(adjacency[members] & candidates).sum(axis=1)
            pick = int(members[int(np.argmax(scores))])
            clique.append(pick)
            candidates &= adjacency[pick]
        if len(clique) > len(best):
            best = clique
    return np.array(sorted(best), dtype=np.int64)
