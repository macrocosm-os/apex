# Vector search (approximate nearest neighbour)

**Return the `k` nearest base codes for each query. Lower mean distance is better.**

You are given a large base set of 256-bit codes, a batch of query codes, and a coarse
index. For every query, return `k` base-code ids. Scoring is the mean Hamming distance
from each query to the neighbours you returned, so the optimum is exactly the true
nearest neighbours — and the point of the competition is that you cannot afford to find
them by looking at everything.

## The time limit binds, and that is the problem

Hamming distance costs about **8 nanoseconds per code-query pair** on the evaluation
hardware. Across a whole instance that is:

| Track | n | queries | exhaustive search, single core |
|---|---|---|---|
| `n1m-k10` | 1,000,000 | 12,000 | ~91 s |
| `n1500k-k25` | 1,500,000 | 10,000 | ~123 s |
| `n2m-wide` | 2,000,000 | 9,000 | ~175 s |

against a 20-second budget. You can touch a few percent of the base set. Choosing *which*
few percent is the entire competition.

> **Why binary codes and not float vectors?** A float brute force is one matrix product,
> and numpy runs it at tens of GFLOPS. At any size that still fits the authoring budget
> on two cores, exact search in float is simply cheap and the competition is dead on
> arrival. Hamming has no BLAS kernel, so the budget actually binds. Binary codes are
> also a real ANN setting in their own right — learned binary embeddings are how large
> retrieval systems compress their indexes.

## Submission format

`solve(instance)` returns a **probe plan**: an `(num_queries, nprobe)` integer array of
cell ids. Row `i` names the cells to scan for query `i`.

**You do not return neighbours and you do not do the scanning.** The referee scans the
cells you name and keeps the `k` nearest codes it finds there. Your score is the mean
Hamming distance of those neighbours; lower is better.

| | |
|---|---|
| dtype | any integer, or integral floats |
| cell ids | in `[0, num_cells)` |
| ids per row | exactly `nprobe` |
| duplicates within a row | rejected |

### Why a plan and not a list of neighbours

Every cell holds the same number of codes, so every submission examines exactly the same
number of candidates as every other one and as the baseline. **The only thing you can win
on is which cells you choose.**

That is deliberate, and it replaces a format that could not be made fair. When
submissions returned neighbours directly they also held the codes, so nothing stopped one
from scanning more of the data than the baseline — and nothing could, because a scan
budget is unenforceable against code that owns the data it is scanning. Measured, a
submission probing three times as many cells beat the reference solver by 10-13%. That is
not a better algorithm, it is a bigger bill, and a competition that pays for it is an
auction for compute rather than a question about search.

You may spend your own time however you like while deciding which cells to name, bounded
only by the per-instance limit (exhaustive search does not fit inside it). What you
cannot do is convert that spending into a wider scan.

What you get on the instance:

```
instance.codes                (n, 4) uint64   base set, sorted by LSH signature
instance.queries              (nq, 4) uint64
instance.k                    neighbours per query
instance.nprobe               the baseline's probe budget (not a rule for you)
instance.cell_size            codes per cell
instance.cell_first_signature (m,) int64, ascending
instance.hash_plus            (b, 4) uint64
instance.hash_minus           (b, 4) uint64
instance.n, .num_queries, .num_cells, .num_hash_bits
```

Cell `c` is exactly `codes[c * cell_size : (c + 1) * cell_size]`, and a code's id is its
row index.

### The index

Hash bit `j` of a code `x` is the sign of

```
popcount(x & hash_plus[j]) - popcount(x & hash_minus[j])
```

and the signature packs those bits low-to-high. The base set is sorted by signature and
cut into equal contiguous cells, so

```
cell = np.searchsorted(instance.cell_first_signature, s, "right") - 1
```

finds the cell holding signature `s`. Cells are equal-sized **by construction**: with
ragged cells a probing rule could look better merely by landing in bigger cells, and the
comparison would stop being equal-cost.

### Why the score is distance, not recall

Recall against a stored ground truth would require the ground truth to live on the
instance object — which the submission can read. A submission that returned it would
score perfect recall having searched nothing. Mean returned distance is the quantity
recall proxies for, it is minimised exactly by the true nearest neighbours, and there is
no answer on the instance to steal, only a computation to perform.

## Worked example

Take a query whose projections are `[-9, +1, +12, -2, ...]`. Its signature bits are
`0, 1, 1, 0, ...`, so it lands in some cell `c0`. With `nprobe = 4` you may scan four
cells. The baseline flips hash bits `0`, `1` and `2` — in index order, without looking
at the query.

But bit 1 has projection `+1`, a hair above zero: a true neighbour differing from the
query in a handful of bits could easily have come out `0` there. Bit 2 has projection
`+12`: almost nothing nearby flips it. So flipping bits `1` and `3` (magnitudes 1 and 2)
reaches far more promising cells than flipping `0` and `2` (magnitudes 9 and 12) — for
exactly the same scanning cost. That is query-directed multi-probe, and on these tracks
it is worth about 9% of mean distance at equal probe count.

## Tracks

| Track | n | queries | k | hash bits | cell size | nprobe |
|---|---|---|---|---|---|---|
| `n1m-k10` | 1,000,000 | 12,000 | 10 | 18 | 500 | 6 |
| `n1500k-k25` | 1,500,000 | 10,000 | 25 | 20 | 500 | 5 |
| `n2m-wide` | 2,000,000 | 9,000 | 10 | 22 | 1,000 | 8 |

The middle track asks for 25 neighbours from a finer index with fewer probes: a missed
cell costs far more when the list is long, so it rewards different choices rather than
simply more of them.

## The baseline you have to beat

**Step-wise multi-probe LSH**: scan the query's own cell, then the cells reached by
flipping hash bits `0, 1, 2, ...` in index order, `nprobe` cells in total. This is the
textbook rule every introduction to multi-probe LSH starts from. It uses the index
correctly; it simply decides which cells to probe without looking at the query.

## Where the room is

* **Probe order.** Projection magnitudes say how confident each signature bit is. Order
  probes by least confidence first (Lv et al., *Multi-probe LSH*, VLDB 2007).
* **Multi-bit probes.** Flipping two low-confidence bits often beats flipping one
  confident one.
* **Budget allocation.** `nprobe` is the baseline's choice, not a constraint. Easy
  queries are solved by their first cell; hard ones are starved. Terminate early on the
  easy ones and spend what you save.
* **Vectorise.** At ten thousand queries per instance, per-query Python overhead is a
  real share of the budget.
* **Your own index.** Nothing obliges you to use the one supplied — but anything you
  build is paid for inside the same budget and amortised over one instance only.

## Honest notes

* **Most of the available gain is compute, not algorithm.** Measured on these tracks:
  query-directed probing beats the baseline by about 9% at an *identical* probe count,
  which is a genuine algorithmic margin. But simply giving the baseline three times the
  probes beats query-directed probing at the original budget by a further 10–13%. In
  approximate nearest neighbour search quality is a monotone function of how much you
  scan, and the ordering advantage is second order against that. Expect the leaderboard
  to be won by whoever tunes their scan budget closest to the time limit, and treat the
  competition as a compute auction unless and until someone brings a genuinely better
  index.
* **The instances are planted.** Codes are drawn as clusters — a centre plus sparse
  flips inside a per-cluster mask, with radii spanning a wide range — because uniformly
  random 256-bit codes concentrate around distance 128, no query has meaningfully near
  neighbours, and there is nothing to compete over. The LSH index is independent of that
  clustering, so a cluster straddles many cells.

## Provenance

The problem is classical **approximate nearest neighbour search**. The index is
locality-sensitive hashing — **P. Indyk and R. Motwani (STOC 1998)** and **M. Charikar
(STOC 2002)** for sign-projection hashes — with the probing strategy of **Q. Lv,
W. Josephson, Z. Wang, M. Charikar and K. Li, "Multi-probe LSH: efficient indexing for
high-dimensional similarity search", VLDB 2007**.

Vector search is also **TIG challenge c003** (tig-foundation/tig-monorepo, MIT
licensed). No TIG code, instance generator or scoring is reproduced here; the
binary-code formulation, the instance family and the scoring in this package were
written for it.
