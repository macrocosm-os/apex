"""A deliberately stronger solver, used ONLY to measure headroom locally.

NOT shipped to miners and NOT part of either image. It is submission-shaped
(`solve(observation)`) so `tests/run_local.py` can drive it through exactly the path a real
submission takes, and it sees exactly what a miner sees — the graph and the edge
probabilities, never the referee's live-edge draws.

CELF lazy greedy (Leskovec et al., KDD 2007) over its OWN Monte Carlo sample of live-edge
graphs. Drawing its own samples is the honest part of this measurement: a solver that
greedily optimised the referee's draws would be fitting the scorer rather than the problem,
and would report headroom that no miner can reach. The gap it leaves over DegreeDiscount is
the gap a real submission can win.
"""

from __future__ import annotations

import hashlib
import heapq

import numpy as np

#: Own-sample count. More samples is a better estimate of expected spread and costs time;
#: this is the knob a miner trades against the per-task deadline.
OWN_SAMPLES = 160

#: CELF's first pass costs one spread estimate per candidate, so the candidate pool is
#: restricted to the highest-out-degree nodes. Nothing outside that pool is ever a greedy
#: pick on these graphs, and the restriction is what keeps a task inside the deadline.
CANDIDATE_TOP = 500

#: Cap on CELF re-evaluations, so a pathological instance cannot run unbounded.
MAX_REEVALUATIONS = 4000


def _own_rng(observation: dict) -> np.random.Generator:
    """Deterministic, but derived from the observation rather than any referee stream."""
    payload = f"{observation['num_nodes']}|{observation['k']}|{len(observation['edges'])}".encode()
    digest = hashlib.blake2b(payload, digest_size=32).digest()
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(int.from_bytes(digest, "little"))))


def _sample(n, edges, live):
    kept = edges[live]
    if kept.size == 0:
        return tuple(() for _ in range(n))
    order = np.lexsort((kept[:, 1], kept[:, 0]))
    kept = kept[order]
    bounds = np.concatenate([[0], np.cumsum(np.bincount(kept[:, 0], minlength=n))])
    heads = kept[:, 1].tolist()
    return tuple(tuple(heads[bounds[v] : bounds[v + 1]]) for v in range(n))


def solve(observation: dict) -> list[int]:
    n = int(observation["num_nodes"])
    k = int(observation["k"])
    edges = np.asarray(observation["edges"], dtype=np.int64).reshape(-1, 2)
    probs = np.asarray(observation["probs"], dtype=np.float64)

    draws = _own_rng(observation).random((OWN_SAMPLES, edges.shape[0]))
    samples = [_sample(n, edges, draws[r] < probs) for r in range(OWN_SAMPLES)]
    covered = [bytearray(n) for _ in samples]

    def marginal_gain(v):
        total = 0
        for s, adjacency in enumerate(samples):
            cov = covered[s]
            if cov[v]:
                continue
            seen = {v}
            stack = [v]
            reached = 1
            while stack:
                u = stack.pop()
                for w in adjacency[u]:
                    if not cov[w] and w not in seen:
                        seen.add(w)
                        reached += 1
                        stack.append(w)
            total += reached
        return total

    def absorb(v):
        for s, adjacency in enumerate(samples):
            cov = covered[s]
            stack = [v]
            cov[v] = 1
            while stack:
                u = stack.pop()
                for w in adjacency[u]:
                    if not cov[w]:
                        cov[w] = 1
                        stack.append(w)

    out_degree = np.zeros(n, dtype=np.int64)
    np.add.at(out_degree, edges[:, 0], 1)
    candidates = [int(v) for v in np.argsort(-out_degree)[: min(n, CANDIDATE_TOP)]]

    heap = [(-marginal_gain(v), v, 0) for v in candidates]
    heapq.heapify(heap)

    spent = 0
    chosen: list[int] = []
    taken = set()
    while len(chosen) < min(k, n) and heap:
        _neg, v, stamp = heapq.heappop(heap)
        if v in taken:
            continue
        if stamp == len(chosen) or spent >= MAX_REEVALUATIONS:
            chosen.append(v)
            taken.add(v)
            absorb(v)
            continue
        spent += 1
        heapq.heappush(heap, (-marginal_gain(v), v, len(chosen)))

    return sorted(chosen)
