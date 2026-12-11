# CUR decomposition

Pick `k` columns and `k` rows of a matrix so that the CUR approximation built from them
loses as little of the matrix as possible.

Unlike the SVD, a CUR decomposition is made of **actual columns and rows of the data**,
so the factors keep the units, sparsity and meaning of the original. The price is that
CUR is strictly worse than a truncated SVD of the same rank, and how much worse depends
entirely on which columns and rows you pick. Picking them is the whole competition.

## The objective

Given selected columns `C = A[:, cols]` and rows `R = A[rows, :]`, the middle factor
`U` that minimises `||A - C U R||_F` is known in closed form (`U = C⁺ A R⁺`). The
referee always uses that optimal `U`, so your score depends only on the selection:

```
error = || A - P_C A P_R ||_F  /  || A ||_F
```

where `P_C` projects onto the span of the chosen columns and `P_R` onto the span of the
chosen rows. **Lower is better.** The referee computes the projectors from orthonormal
bases, so a rank-deficient selection is scored honestly rather than blowing up.

Your score on the leaderboard is the mean, over the round's instances, of your
improvement over the shipped baseline on that instance.

## Submission format

A Python file defining `solve(instance)`.

`instance` carries:

| field | meaning |
|---|---|
| `instance.matrix` | `(m, n)` float64 array |
| `instance.k` | budget: how many columns, and how many rows, you may select |
| `instance.frobenius` | `||A||_F`, precomputed |

Return either

```python
{"columns": [3, 11, 42, ...], "rows": [0, 7, 19, ...]}
```

or a two-element sequence `(columns, rows)` in that order.

Rules enforced by `verify`, each of which rejects the submission outright:

* both parts present, 1-D, real-numeric, integer-valued;
* between 1 and `k` indices on each axis — **over budget is a rejection, not a penalty**;
* no duplicates;
* column indices in `[0, n)`, row indices in `[0, m)`;
* no NaN, no infinity, no complex.

A rejected submission scores as infeasible for that instance, which costs more than a
mediocre feasible answer. Check your own output before you submit.

## Worked example

```python
import numpy as np
from competition.cur_decomposition.challenge import CURDecomposition
from competition.openkit.rng import instance_seed

challenge = CURDecomposition()
track = challenge.tracks[0]                      # fast-decay-120x160
instance = challenge.generate_instance(instance_seed(1, track.name, 0), track)

solution = {"columns": np.arange(10), "rows": np.arange(10)}   # first ten of each
print(challenge.verify(instance, solution))      # Verdict(feasible=True, reason='')
print(challenge.score(instance, solution))       # ~0.889 — a poor but legal answer

baseline = challenge.baseline(instance)          # top-k leverage scores
print(challenge.score(instance, baseline))       # ~0.064 — the bar you must beat
```

Anything below the baseline number on most instances is a winning submission; the
reference solver that proves the competition has headroom sits around 10% below it.

## Tracks

Three separate leaderboards.

| track | shape | k | character |
|---|---|---|---|
| `fast-decay-120x160` | 120 × 160 | 10 | Clean low-rank core, six spiked columns, only ten picks per axis. Small enough to search exhaustively-ish; wins come from the column/row interaction, not from compute. |
| `coherent-250x300` | 250 × 300 | 20 | Slower spectral decay and spiked columns that carry leverage without carrying information. Selecting by leverage alone wastes picks. |
| `heavy-tail-400x500` | 400 × 500 | 30 | Heavy-tailed spectrum, high noise floor, twelve spikes. No rank-30 subspace explains much, so coverage versus redundancy has to be traded across both axes at once. The hard tier. |

## Instances

Each instance is `A = U diag(s) Vᵀ + noise`, with `s_i = i^(-alpha)` and orthonormal
`U`, `V` drawn from the instance seed, plus a set of *spiked* columns: large-norm,
largely unstructured columns that dominate rank-k leverage scores while explaining
little of the rest of the matrix. The spikes are deliberate. Without them, top-k
leverage scores are close to optimal and the competition has no room in it; with them,
the standard algorithm is still good and still beatable, which is the point.

Everything derives from `(master_seed, track, nonce)` through `openkit.rng`. The same
seed rebuilds the same matrix on any machine.

## The baseline you are beating

Deterministic **top-k rank-k leverage-score selection** — the textbook CUR rule, in its
stronger deterministic variant rather than the randomised sampling one. See
`baseline.py`, which is a submittable copy of it.

## Provenance

The problem is **CUR matrix decomposition**, introduced by Michael W. Mahoney and Petros
Drineas, *"CUR matrix decompositions for improved data analysis"*, PNAS 106(3), 2009.
It is featured as **challenge c009 on The Innovation Game**
(`tig-foundation/tig-monorepo`, MIT licensed).

What is implemented here is the **standard formulation** — relative Frobenius error of
the optimally-weighted CUR approximation under a fixed column/row budget — written from
the published problem statement. The instance generator (spectral decay plus spiked
columns) and the scoring normalisation are ours. **This is not a faithful reproduction
of TIG's scoring**, and a solver tuned here will not transfer to TIG's leaderboard
unchanged.
