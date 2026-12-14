"""Baseline submission for vector_search.

Step-wise multi-probe LSH: probe the query's own cell first, then the cells reached by
flipping signature bits in a fixed order. The textbook rule, and the one every introduction
to multi-probe LSH starts from.

It is a working, scoring submission and a starting point — not a strong one. It uses the
whole index correctly, it simply decides *which* cells to probe without looking at the
query: the bit order is the same for every query, so a query sitting right on the boundary
of one hash bit is probed exactly like a query sitting far from every boundary.

You return a probe plan, not neighbours. The referee scans the cells you name and keeps the
k nearest codes it finds there. Every plan names the same number of same-sized cells, so
every submission is charged the same candidate budget; the only thing to win on is which
cells you choose.

Copy this file, beat it locally against the fixture, then submit.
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


def solve(observation: dict) -> list[list[int]]:
    """Choose `nprobe` distinct cells to scan for each query.

    observation:
        codes                 list[list[int]]  (n, 4) base codes, as signed 64-bit words
        queries               list[list[int]]  (num_queries, 4) query codes
        hash_plus/hash_minus  list[list[int]]  (hash_bits, 4) the LSH masks
        cell_first_signature  list[int]        ascending first signature of each cell
        cell_size             int              codes per cell
        num_cells             int              number of cells
        k                     int              neighbours kept per query
        nprobe                int              cells you must name per query

    The signature of a code is the bit vector whose j-th bit is
    `popcount(code & hash_plus[j]) > popcount(code & hash_minus[j])`, packed
    little-endian; the cell holding a signature is found by `searchsorted` into
    `cell_first_signature`.

    Returns a (num_queries, nprobe) list of distinct cell ids per row.
    """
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

    plan = []
    for index in range(queries.shape[0]):
        base = int(signature[index])
        wanted = [base] + [base ^ (1 << bit) for bit in range(nprobe - 1)]
        located = np.searchsorted(first, np.array(wanted, dtype=np.int64), side="right") - 1
        chosen = list(dict.fromkeys(min(num_cells - 1, max(0, int(c))) for c in located))[:nprobe]

        # Different bit flips can land in the same cell, so pad with neighbouring cells
        # until the row names exactly `nprobe` distinct ones; a short row is rejected.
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
        plan.append(chosen)
    return plan
