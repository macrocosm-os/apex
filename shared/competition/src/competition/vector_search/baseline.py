"""Starter submission for `vector_search`.

Copy this file, improve `solve`, submit it. The referee imports your file and calls
`solve(instance)` once per instance, so the module must define a callable named `solve`.

What you get:

    instance.codes                (n, 4) uint64  — the base set, 256-bit codes
    instance.queries              (nq, 4) uint64 — the queries
    instance.k                    neighbours the referee keeps per query
    instance.nprobe               cells you must name per query — exactly, not at most
    instance.cell_size            codes per index cell
    instance.cell_first_signature (m,) int64 — the first LSH signature of each cell
    instance.hash_plus            (b, 4) uint64 — LSH plus-masks
    instance.hash_minus           (b, 4) uint64 — LSH minus-masks
    instance.n, instance.num_queries, instance.num_cells, instance.num_hash_bits

`instance.codes` is sorted by LSH signature and cut into equal contiguous cells, so
cell `c` is exactly `codes[c * cell_size : (c + 1) * cell_size]` and the id of a code
is its row index.

What you return: a **probe plan** — an `(num_queries, nprobe)` integer array of cell
ids, row `i` naming the cells to scan for query `i`. The ids in a row must be
**distinct**, and there must be exactly `nprobe` of them.

**You do not return neighbours, and you do not do the scanning.** The referee scans the
cells you name and keeps the `k` nearest codes it finds there. Your score is the mean
Hamming distance of those neighbours; lower is better.

That split is the competition. Every cell is the same size, so every submission examines
exactly the same number of candidates as every other one and as the baseline — the only
difference between two scores is *which cells were named*. The earlier format asked for
neighbours directly, and it could not be made fair: the codes are on the instance, so a
submission could scan more of them than anyone else, and measurably did — three times
the cells beat the reference solver by 10-13%, which is a bigger bill rather than a
better algorithm.

You may spend your own time however you like while deciding, bounded only by the
per-instance limit. You cannot turn that spending into a wider scan.

### The time limit binds

Exhaustive search is about 8 nanoseconds per code-query pair here, which on these tracks
is **90 to 175 seconds of pure distance computation** against a 20-second budget. You
cannot scan the base set. Picking which cells to scan is the whole problem.

### The index

Each hash bit is the sign of `popcount(x & hash_plus[j]) - popcount(x & hash_minus[j])`.
The signature is those bits packed low-to-high. `cell_first_signature` is ascending, so
`np.searchsorted(cell_first_signature, s, "right") - 1` is the cell holding signature
`s`.

This starter is the shipped baseline: **step-wise multi-probe LSH**. It scans the
query's own cell, then the cells reached by flipping hash bits `0, 1, 2, ...` in index
order, `nprobe` cells in total. It is the number you have to beat.

Where the room is:

  * **Probe order.** The baseline picks which bit to flip without looking at the query.
    The projection magnitudes say how confident each signature bit is, and a bit that
    is nearly zero is the one most likely to have come out differently for a true
    neighbour. Ordering probes by that is Lv et al.'s query-directed multi-probe LSH.
  * **Multi-bit probes.** Flipping two low-confidence bits at once often beats flipping
    one high-confidence bit.
  * **Spend the budget.** `nprobe` is the baseline's choice, not a rule. Measure how
    many cells you can scan inside the limit and use them; a fixed probe count wastes
    budget on easy queries and starves hard ones, so consider terminating early on
    queries whose first cell already yields very close neighbours and spending what you
    saved on the rest.
  * **Vectorise.** Process queries in batches rather than one at a time; the per-query
    Python overhead is a real share of the budget at these query counts.
  * **Build your own index.** Nothing obliges you to use the one supplied, only to
    return ids — but remember that anything you build is paid for inside the same
    budget and amortised over one instance's queries only.

Whatever you write must finish inside the per-instance time limit on the competition
page; an answer that arrives late scores the same as no answer at all.
"""

from __future__ import annotations

import numpy as np


def hamming(codes: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Hamming distance from every row of `codes` to one query code."""
    return np.bitwise_count(codes ^ query).sum(axis=1).astype(np.int64)


def projections(instance, codes: np.ndarray) -> np.ndarray:
    """Signed LSH projections: sign gives the signature bit, magnitude the confidence."""
    result = np.empty((codes.shape[0], instance.num_hash_bits), dtype=np.int64)
    for j in range(instance.num_hash_bits):
        positive = np.bitwise_count(codes & instance.hash_plus[j]).sum(axis=1)
        negative = np.bitwise_count(codes & instance.hash_minus[j]).sum(axis=1)
        result[:, j] = positive.astype(np.int64) - negative.astype(np.int64)
    return result


def solve(instance) -> np.ndarray:
    """Step-wise multi-probe LSH: own cell, then bits flipped in index order."""
    projected = projections(instance, instance.queries)
    weights = (1 << np.arange(instance.num_hash_bits)).astype(np.int64)
    signature = ((projected > 0).astype(np.int64) * weights).sum(axis=1)

    plan = np.empty((instance.num_queries, instance.nprobe), dtype=np.int64)
    flips = np.arange(instance.nprobe - 1, dtype=np.int64)

    for index in range(instance.num_queries):
        wanted = [int(signature[index])] + [
            int(signature[index]) ^ (1 << int(bit)) for bit in flips
        ]
        located = np.searchsorted(instance.cell_first_signature, wanted, side="right") - 1
        cells = sorted({max(0, int(cell)) for cell in located})
        # Different bit flips can land in the same cell, so top up to exactly `nprobe`
        # distinct ids: a short plan is rejected, and a plan that names a cell twice
        # would be scanning less than everyone else. Topping up with cells adjacent to
        # one already chosen, rather than from zero, keeps the extra probes somewhere
        # plausible — neighbouring cells hold codes with adjacent LSH signatures.
        cells = cells[: instance.nprobe]
        seen = set(cells)
        offset = 1
        while len(cells) < instance.nprobe:
            anchor = cells[(len(cells) - 1) % max(1, len(cells))] if cells else 0
            for candidate in (anchor + offset, anchor - offset):
                if 0 <= candidate < instance.num_cells and candidate not in seen:
                    cells.append(candidate)
                    seen.add(candidate)
                    if len(cells) == instance.nprobe:
                        break
            offset += 1
            if offset > instance.num_cells:
                break
        plan[index] = cells[: instance.nprobe]
    return plan
