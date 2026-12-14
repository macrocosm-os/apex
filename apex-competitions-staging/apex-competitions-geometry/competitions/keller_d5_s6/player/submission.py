"""Baseline submission for keller_d5_s6.

Repeated greedy clique construction from 64 evenly spaced starting vertices, always
taking the best-connected candidate. This is the standard construction heuristic for
maximum clique and what anyone would reach for first. What it cannot do is back out of a
bad early choice — that is the entire gap you have to work in.

The graph is rebuilt once and cached across tasks, because every task in a round is the
same graph.

Copy this file, beat it locally, then submit.
"""

from __future__ import annotations

import numpy as np

STARTS = 32
_CACHE: dict[tuple[int, int], np.ndarray] = {}
_ANSWER: dict[tuple[int, int], list[int]] = {}


def _adjacency(dim: int, symbols: int) -> np.ndarray:
    """Packed adjacency bitset of the Keller graph G(dim, symbols).

    Two vertices are adjacent when they differ in at least two coordinates and some
    coordinate differs by exactly symbols/2. Vertex i is the base-`symbols` digits of i.
    """
    key = (dim, symbols)
    if key in _CACHE:
        return _CACHE[key]

    half = symbols // 2
    num_vertices = symbols**dim
    vertices = np.empty((num_vertices, dim), dtype=np.int16)
    rest = np.arange(num_vertices, dtype=np.int64)
    for axis in range(dim - 1, -1, -1):
        vertices[:, axis] = (rest % symbols).astype(np.int16)
        rest //= symbols

    words = (num_vertices + 63) // 64
    adjacency = np.zeros((num_vertices, words), dtype=np.uint64)
    block = max(1, 2_000_000 // max(num_vertices, 1))
    for lo in range(0, num_vertices, block):
        hi = min(lo + block, num_vertices)
        differing = np.zeros((hi - lo, num_vertices), dtype=np.int8)
        has_half = np.zeros((hi - lo, num_vertices), dtype=bool)
        for axis in range(dim):
            delta = np.abs(vertices[lo:hi, axis][:, None] - vertices[None, :, axis])
            differing += (delta != 0).astype(np.int8)
            has_half |= delta == half
        packed = np.packbits((differing >= 2) & has_half, axis=1, bitorder="little")
        if packed.shape[1] % 8:
            packed = np.pad(packed, ((0, 0), (0, 8 - packed.shape[1] % 8)))
        adjacency[lo:hi] = packed.view(np.uint64)

    _CACHE[key] = adjacency
    return adjacency


def _members(mask: np.ndarray, num_vertices: int) -> np.ndarray:
    return np.flatnonzero(np.unpackbits(mask.view(np.uint8), bitorder="little")[:num_vertices])


def solve(observation: dict) -> list[int]:
    """Return a list of pairwise-adjacent vertex indices.

    observation:
        dim, symbols   the graph is G(dim, symbols)
        num_vertices   symbols ** dim
        degree         every vertex has this many neighbours
        restart        which restart this is, 0-based
        nonce          a round-specific integer you may seed your own RNG from

    Return the vertex indices of a clique, or a 0/1 indicator vector of length
    num_vertices. The score is how many vertices it has, and higher is better; a set that
    is not a clique scores zero.
    """
    dim, symbols = int(observation["dim"]), int(observation["symbols"])
    num_vertices = int(observation["num_vertices"])
    key = (dim, symbols)
    # Every task in a round is a restart against the SAME graph, and this construction is
    # deterministic, so there is nothing to gain by running it 200 times. The player
    # process lives for the whole evaluation, so caching across tasks is both legitimate
    # and what you should build on: spend each task's budget on search you have not done
    # yet, and keep the best clique you have found so far.
    if key in _ANSWER:
        return _ANSWER[key]
    adjacency = _adjacency(dim, symbols)

    stride = max(1, num_vertices // STARTS)
    best: list[int] = []
    for start in range(0, num_vertices, stride):
        clique = [start]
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
    _ANSWER[key] = sorted(best)
    return _ANSWER[key]
