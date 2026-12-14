"""A deliberately stronger Max-Cut solver, used only to measure headroom locally.

Not shipped to miners and not part of either image: it exists so `tests/run_local.py` can
show how much room sits above the shipped baseline and above the referee's reference.

Iterated local search. The reference converges to a 1-opt local optimum and stops, and on
Max-Cut that is a trap rather than a resting place: single-vertex flips cannot escape a
basin, and random restarts are worse than useless because a random assignment starts at half
the total weight and climbs back to a worse optimum than the greedy construction found. What
works is perturbation - break a converged solution by flipping a random slice of vertices,
let the descent repair it, keep the result only if it is at least as good.

The budget is an explicit iteration count, not a wall-clock check, so the measured headroom
is a function of the inputs and the budget and of nothing else.
"""

from __future__ import annotations

import hashlib

import numpy as np

#: Perturb-and-descend rounds per instance.
ILS_ITERATIONS = 1200


def _prepare(observation: dict):
    n = int(observation["n"])
    edges = np.asarray(observation["edges"], dtype=np.int64).reshape(-1, 2)
    weights = np.asarray(observation["weights"], dtype=np.int64)
    strength = np.zeros(n, dtype=np.int64)
    np.add.at(strength, edges[:, 0], weights)
    np.add.at(strength, edges[:, 1], weights)
    sources = np.concatenate([edges[:, 0], edges[:, 1]])
    targets = np.concatenate([edges[:, 1], edges[:, 0]])
    doubled = np.concatenate([weights, weights])
    order = np.argsort(sources, kind="stable")
    adj_nodes, adj_weights = targets[order], doubled[order]
    adj_ptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(sources, minlength=n).astype(np.int64), out=adj_ptr[1:])
    return n, edges, weights, strength, adj_ptr, adj_nodes, adj_weights


def _descend(n, edges, weights, strength, adj_ptr, adj_nodes, adj_weights, sides, max_sweeps=200):
    sides = sides.copy()
    for _ in range(max_sweeps):
        agree = np.zeros(n, dtype=np.int64)
        same_side = sides[edges[:, 0]] == sides[edges[:, 1]]
        if np.any(same_side):
            np.add.at(agree, edges[same_side, 0], weights[same_side])
            np.add.at(agree, edges[same_side, 1], weights[same_side])
        candidates = np.flatnonzero(2 * agree - strength > 0)
        if candidates.size == 0:
            break
        for vertex in candidates:
            v = int(vertex)
            lo, hi = int(adj_ptr[v]), int(adj_ptr[v + 1])
            if lo == hi:
                continue
            same = int(adj_weights[lo:hi][sides[adj_nodes[lo:hi]] == sides[v]].sum())
            if 2 * same - int(strength[v]) > 0:
                sides[v] = 1 - sides[v]
    return sides


def _cut(edges, weights, sides):
    return int(weights[sides[edges[:, 0]] != sides[edges[:, 1]]].sum())


def solve(observation: dict, iterations: int = ILS_ITERATIONS) -> list[int]:
    n, edges, weights, strength, adj_ptr, adj_nodes, adj_weights = _prepare(observation)
    args = (n, edges, weights, strength, adj_ptr, adj_nodes, adj_weights)

    sides = np.full(n, -1, dtype=np.int64)
    for vertex in np.argsort(-strength, kind="stable"):
        v = int(vertex)
        lo, hi = int(adj_ptr[v]), int(adj_ptr[v + 1])
        placed = sides[adj_nodes[lo:hi]]
        nweights = adj_weights[lo:hi]
        sides[v] = 1 if int(nweights[placed == 0].sum()) >= int(nweights[placed == 1].sum()) else 0

    best = _descend(*args, sides)
    best_value = _cut(edges, weights, best)
    current, current_value = best.copy(), best_value

    # Seeded from the instance's own structure: the same graph always gets the same search.
    digest = hashlib.blake2b(edges.tobytes() + weights.tobytes(), digest_size=32).digest()
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(int.from_bytes(digest, "little"))))

    # Kick size as a fraction of the graph: too small and the descent undoes it immediately,
    # too large and it is a restart in disguise.
    kick = max(2, n // 10)
    for _ in range(iterations):
        candidate = current.copy()
        victims = rng.choice(n, size=kick, replace=False)
        candidate[victims] = 1 - candidate[victims]
        candidate = _descend(*args, candidate)
        value = _cut(edges, weights, candidate)
        if value >= current_value:
            current, current_value = candidate, value
        if value > best_value:
            best, best_value = candidate.copy(), value
    return best.tolist()
