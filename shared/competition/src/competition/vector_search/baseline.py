"""Starter submission for `vector_search`.

Copy this file, improve `solve`, submit it. The referee imports your file and calls
`solve(instance)` once per instance, so the module must define a callable named `solve`.

What you get:

    instance.codes                (n, 4) uint64  — the base set, 256-bit codes
    instance.queries              (nq, 4) uint64 — the queries
    instance.k                    neighbours to return per query
    instance.nprobe               the baseline's probe budget (you are not bound by it)
    instance.cell_size            codes per index cell
    instance.cell_first_signature (m,) int64 — the first LSH signature of each cell
    instance.hash_plus            (b, 4) uint64 — LSH plus-masks
    instance.hash_minus           (b, 4) uint64 — LSH minus-masks
    instance.n, instance.num_queries, instance.num_cells, instance.num_hash_bits

`instance.codes` is sorted by LSH signature and cut into equal contiguous cells, so
cell `c` is exactly `codes[c * cell_size : (c + 1) * cell_size]` and the id of a code
is its row index.

What you return: an **(num_queries, k) integer array of base-code ids**, row `i` holding
the ids you propose for query `i`. The `k` ids in a row must be **distinct** — repeating
one good neighbour is rejected, not scored.

**Your score is the mean Hamming distance from each query to the neighbours you returned
for it. Lower is better.** The minimum is reached exactly by the true `k` nearest
neighbours of every query, so this is the usual ANN objective; it is scored directly
rather than as recall against a stored ground truth, because a stored ground truth would
be readable from the instance and a submission could simply return it.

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

    size = instance.cell_size
    result = np.empty((instance.num_queries, instance.k), dtype=np.int64)
    flips = np.arange(instance.nprobe - 1, dtype=np.int64)

    for index in range(instance.num_queries):
        wanted = [int(signature[index])] + [
            int(signature[index]) ^ (1 << int(bit)) for bit in flips
        ]
        located = np.searchsorted(instance.cell_first_signature, wanted, side="right") - 1
        cells = sorted({max(0, int(cell)) for cell in located})
        candidates = np.concatenate(
            [np.arange(cell * size, min((cell + 1) * size, instance.n)) for cell in cells]
        )
        distances = hamming(instance.codes[candidates], instance.queries[index])
        nearest = np.argpartition(distances, instance.k - 1)[: instance.k]
        result[index] = candidates[nearest]
    return result
