"""Deliberately stronger submissions, used only to measure headroom locally.

NOT shipped to miners and not part of the player image.

Two of them, because the honest question about this competition is not "can the baseline be
beaten" but "by what":

* `solve` — the **oracle**: brute-force the exact k nearest neighbours of every query over
  the whole base set, then name the cells those neighbours live in. This is the optimal
  probe plan by construction, and it is pure compute: no probing insight at all. If it fits
  inside the referee's per-task deadline, the competition's ceiling is reachable by brute
  force and the research question is moot.

* `solve_heuristic` — a genuine probing improvement over the reference: rank the cells
  reached by single bit flips AND by the better pairs of flips, by summed projection
  confidence, which is the natural next step past Lv et al.'s single-flip rule.

* `solve_sampled` — the **sampled self-scan**: brute-force only a 2% stride of the base
  set. It is the cheap version of the oracle and the decisive measurement: if it reaches
  the oracle's score in a fraction of the deadline, there is no compute race to speak of,
  only a ceiling everyone can touch.

`tests/run_local.py` drives all three.
"""

from __future__ import annotations

import numpy as np


def _projections(codes, plus, minus):
    bits = plus.shape[0]
    out = np.empty((codes.shape[0], bits), dtype=np.int64)
    for j in range(bits):
        positive = np.bitwise_count(codes & plus[j]).sum(axis=1)
        negative = np.bitwise_count(codes & minus[j]).sum(axis=1)
        out[:, j] = positive.astype(np.int64) - negative.astype(np.int64)
    return out


def _pad(chosen, nprobe, num_cells):
    chosen = list(dict.fromkeys(int(c) for c in chosen))[:nprobe]
    seen = set(chosen)
    offset = 1
    while len(chosen) < nprobe:
        anchor = chosen[-1] if chosen else 0
        for candidate in (anchor + offset, anchor - offset):
            if 0 <= candidate < num_cells and candidate not in seen:
                chosen.append(candidate)
                seen.add(candidate)
                if len(chosen) == nprobe:
                    break
        offset += 1
        if offset > num_cells:
            break
    return chosen


def solve(observation: dict) -> list[list[int]]:
    """The oracle: exact nearest neighbours by brute force, then the cells holding them."""
    codes = np.asarray(observation["codes"], dtype=np.int64).view(np.uint64)
    queries = np.asarray(observation["queries"], dtype=np.int64).view(np.uint64)
    cell_size = int(observation["cell_size"])
    num_cells = int(observation["num_cells"])
    nprobe = int(observation["nprobe"])
    k = int(observation["k"])

    plan = []
    for index in range(queries.shape[0]):
        distances = np.bitwise_count(codes ^ queries[index]).sum(axis=1)
        nearest = np.argpartition(distances, k - 1)[:k]
        # Cells holding the true neighbours, most-represented first.
        cells = np.minimum(nearest // cell_size, num_cells - 1)
        counts = np.bincount(cells, minlength=num_cells)
        ordered = np.argsort(-counts, kind="stable")[:nprobe]
        plan.append(_pad([int(c) for c in ordered if counts[c] > 0], nprobe, num_cells))
    return plan


def solve_heuristic(observation: dict) -> list[list[int]]:
    """Confidence-ranked multi-probe, extended to pairs of bit flips."""
    queries = np.asarray(observation["queries"], dtype=np.int64).view(np.uint64)
    plus = np.asarray(observation["hash_plus"], dtype=np.int64).view(np.uint64)
    minus = np.asarray(observation["hash_minus"], dtype=np.int64).view(np.uint64)
    first = np.asarray(observation["cell_first_signature"], dtype=np.int64)
    num_cells = int(observation["num_cells"])
    nprobe = int(observation["nprobe"])
    hash_bits = plus.shape[0]

    projected = _projections(queries, plus, minus)
    weights = (1 << np.arange(hash_bits)).astype(np.int64)
    signature = ((projected > 0).astype(np.int64) * weights).sum(axis=1)
    confidence = np.abs(projected)

    plan = []
    for index in range(queries.shape[0]):
        conf = confidence[index]
        order = np.argsort(conf, kind="stable")
        base = int(signature[index])
        wanted = [(0, base)]
        for bit in order[: nprobe + 2]:
            wanted.append((int(conf[bit]), base ^ (1 << int(bit))))
        for a in range(min(4, order.size)):
            for b in range(a + 1, min(4, order.size)):
                i, j = int(order[a]), int(order[b])
                wanted.append((int(conf[i]) + int(conf[j]), base ^ (1 << i) ^ (1 << j)))
        wanted.sort(key=lambda pair: pair[0])
        located = np.searchsorted(first, np.array([s for _, s in wanted], dtype=np.int64), side="right") - 1
        chosen = [min(num_cells - 1, max(0, int(c))) for c in located]
        plan.append(_pad(chosen, nprobe, num_cells))
    return plan


SAMPLE_FRACTION = 0.02


def solve_sampled(observation: dict) -> list[list[int]]:
    """The oracle's cheap twin: brute-force a fixed stride of the base set, not all of it."""
    codes = np.asarray(observation["codes"], dtype=np.int64).view(np.uint64)
    queries = np.asarray(observation["queries"], dtype=np.int64).view(np.uint64)
    cell_size = int(observation["cell_size"])
    num_cells = int(observation["num_cells"])
    nprobe = int(observation["nprobe"])
    k = int(observation["k"])

    stride = max(1, int(1.0 / SAMPLE_FRACTION))
    sample = np.arange(0, codes.shape[0], stride)
    sampled = codes[sample]

    plan = []
    for index in range(queries.shape[0]):
        distances = np.bitwise_count(sampled ^ queries[index]).sum(axis=1)
        nearest = sample[np.argpartition(distances, k - 1)[:k]]
        cells = np.minimum(nearest // cell_size, num_cells - 1)
        counts = np.bincount(cells, minlength=num_cells)
        ordered = np.argsort(-counts, kind="stable")[:nprobe]
        plan.append(_pad([int(c) for c in ordered if counts[c] > 0], nprobe, num_cells))
    return plan
