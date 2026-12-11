# Max-Cut

Split a weighted graph's vertices into two sides. An edge pays its weight if its
endpoints end up on opposite sides. Maximise the total paid. **Higher is better.**

This is one of Karp's original 21 NP-complete problems and the canonical testbed for
everything from simulated annealing to the Goemans-Williamson semidefinite relaxation,
whose 0.878 approximation ratio is the number any heuristic is implicitly measured
against.

The thing to understand before you start: a uniformly random assignment already collects
half the total weight, so the whole contest lives in the margin above half. These tracks
are deliberately sparse or structured, because that is where the margin is wide. On a
dense uniform random graph every method lands just above half and the leaderboard
becomes a measurement of noise.

## The objective

```
score = sum of w(u, v) over edges whose endpoints sit on opposite sides
```

Your leaderboard score is the mean, over the round's instances, of your improvement over
the shipped baseline on that instance.

## Submission format

A Python file defining `solve(instance)`.

`instance` carries:

| field | meaning |
|---|---|
| `instance.num_vertices` | `n` |
| `instance.edges` | `(m, 2)` int64 with `u < v`, no self-loops, no duplicates |
| `instance.weights` | `(m,)` int64, strictly positive |
| `instance.adj_ptr` | `(n+1,)` int64 CSR offsets |
| `instance.adj_nodes` | `(2m,)` int64, neighbours of `v` at `adj_ptr[v]:adj_ptr[v+1]` |
| `instance.adj_weights` | `(2m,)` int64, the matching edge weights |
| `instance.num_edges`, `instance.total_weight` | precomputed |

Return an `(n,)` array of 0/1 side labels:

```python
np.array([0, 1, 1, 0, ...])        # or a boolean array of the same length
```

Rules enforced by `verify`, each of which rejects the submission outright:

* exactly `n` labels, 1-D;
* integer-valued and equal to 0 or 1 — booleans are accepted and converted;
* real, finite, and of an integer, unsigned, float or bool dtype. Complex, string,
  object, `datetime64` and `timedelta64` arrays are rejected rather than coerced.

There are no side constraints: every well-formed 0/1 vector is feasible, including the
all-zero one that cuts nothing and scores 0. That is a deliberate difference from the
partitioning and routing competitions in this family, where `verify` carries real
weight. Here it only checks the shape, and separating good from bad is entirely the
score's job.

## Worked example

```python
import numpy as np
from competition.max_cut.challenge import MaxCut
from competition.openkit.rng import instance_seed

challenge = MaxCut()
track = challenge.tracks[0]                      # er-sparse-unit
instance = challenge.generate_instance(instance_seed(1, track.name, 0), track)

print(instance.total_weight)                     # 450 — the ceiling nobody reaches
print(challenge.score(instance, np.zeros(instance.num_vertices, dtype=np.int64)))
                                                 # 0.0 — legal, worthless
print(challenge.score(instance, np.arange(instance.num_vertices) % 2))
                                                 # 229.0 — about half, i.e. random

baseline = challenge.baseline(instance)          # greedy + one improving sweep
print(challenge.score(instance, baseline))       # 374.0 — the bar you must beat

print(challenge.verify(instance, [0, 1]))        # Verdict(feasible=False, ...)
```

The reference solver that proves the competition has headroom reaches 409.0 on this
instance, about 9% above the baseline.

Run a candidate over a whole round locally:

```sh
cd shared/competition/src
python -m competition.max_cut.harness evaluate \
    --submission competition/max_cut/baseline.py --seed 1
```

## Tracks

Three separate leaderboards. They are three different instance *families*, not three
sizes of one graph, because a solver that orders them identically would make two of the
three leaderboards redundant.

| track | graph | weights | character |
|---|---|---|---|
| `er-sparse-unit` | 300 vertices, Erdos-Renyi at average degree 3 | all 1 | Sparse and unweighted, so the margin above a random cut is wide and the instance is full of near-ties. Search quality, not luck. The warm-up tier. |
| `planted-blocks-weighted` | 400 vertices in 5 latent blocks, wired twice as densely between blocks as within them | 1-10 | There is a good cut hiding in the block structure, but five blocks do not fold into two sides cleanly, so finding it is a different job from the random tracks. |
| `er-dense-weighted` | 250 vertices at average degree 10 | 1-20 | Dense: every method lands much closer to half the total weight and the contest is over a narrow margin. The hard tier, and the one where a percent is worth most. |

## Instances

Two standard random families plus one structured one:

* **Erdos-Renyi G(n, m)** — a fixed edge count drawn uniformly from the possible pairs
  without repeats, so every instance in a round has the same edge count and comparable
  total weight.
* **Planted blocks** — a stochastic block model with the densities inverted: edges are
  likelier *between* blocks than within them, so the blocks want to be separated. Block
  membership is `i % groups`, publicly, on every instance: the work is deciding which
  blocks share a side, not finding the blocks.
* **Barabasi-Albert preferential attachment** is also implemented in the generator and
  is available to future tracks, though no shipped track currently uses it.

Everything derives from `(master_seed, track, nonce)` through `openkit.rng`. The same
seed rebuilds the same graph on any machine.

## The baseline you are beating

**Degree-ordered greedy construction, then one full sweep of improving flips.** Vertices
are visited heaviest-first and each is placed on whichever side its already-placed
neighbours argue for; the sweep afterwards flips any vertex whose neighbourhood says it
is on the wrong side. See `baseline.py`, which is a submittable copy of it.

The sweep is in the baseline on purpose. Greedy alone would be a straw man: flipping
misplaced vertices is the first thing anyone tries on Max-Cut, it takes four lines, and a
baseline that omitted it would be beaten on day one by a submission that had learned
nothing.

## Provenance

**Max-Cut** is classical, listed among the original NP-complete problems in Richard M.
Karp, *"Reducibility Among Combinatorial Problems"*, 1972. The approximation benchmark
every heuristic is read against is Michel X. Goemans and David P. Williamson,
*".878-approximation algorithms for MAX CUT and MAX 2SAT"*, STOC 1994 / JACM 1995; that
bound is a reference point here and is **not** computed by this competition.

Instances use the standard random families from the heuristic literature —
Erdos-Renyi G(n, m), Barabasi-Albert preferential attachment, and a planted block model
in the stochastic-block-model tradition. The scoring is the **standard formulation**,
raw cut weight measured against a shipped baseline. It is **not** a reproduction of any
particular paper's benchmark protocol, and the instance generator is ours.
