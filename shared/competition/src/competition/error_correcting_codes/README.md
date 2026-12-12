# Error-correcting codes

Build a binary linear code of length `n` and dimension `k` whose **minimum distance** is
as large as possible, subject to containing a small subcode the instance fixes for you.

**Higher is better.**

The minimum distance is the smallest number of bit positions in which two distinct
codewords differ. It is the whole figure of merit for a linear code: a code of distance
`d` detects `d - 1` errors and corrects `floor((d - 1) / 2)` of them.

## The objective

```
score = min { weight(c) : c in rowspace(G), c != 0 }
```

computed **exactly**, by enumerating all `2^k - 1` non-zero codewords. That is
exponential in `k`, which is why every track here has `k <= 12`: at k = 12 an exact
evaluation is 4095 XOR-and-popcount steps and lands in well under a millisecond, so the
referee, the verifier and your own inner loop can all afford the truth rather than a
bound.

Your leaderboard score is the mean, over the round's instances, of your improvement over
the shipped baseline on that instance.

## Submission format

A Python file defining `solve(instance)`.

`instance` carries:

| field | meaning |
|---|---|
| `instance.n` | block length |
| `instance.k` | dimension — your generator matrix has exactly `k` rows |
| `instance.fixed_rows` | `(r, n)` binary matrix that must lie in your code's row space |
| `instance.seed` | the instance seed, if you want deterministic randomness of your own |

Return either

```python
{"generator": G, "distance": d}
```

or a two-element sequence `(G, d)`, where `G` is a `(k, n)` binary array and `d` is the
minimum distance you claim for it.

Rules enforced by `verify`, each of which rejects the submission outright:

* `G` is 2-D, exactly `(k, n)`, real-numeric, finite, and every entry is 0 or 1;
* `G` has **full rank `k`** over GF(2) — a rank-deficient matrix does not generate a
  `k`-dimensional code and its "distance" is zero;
* **every fixed row lies in `G`'s row space** — the subcode is a constraint, not a
  suggestion;
* `d` is **exactly** the minimum distance of the code `G` generates. Overclaiming is
  rejected, and so is underclaiming: a claim nobody checks is not a claim.

The easiest way to satisfy the containment constraint is to put the fixed rows in
verbatim as your first `r` rows. You do not have to — any `G` whose row space contains
them is accepted.

A rejected submission scores as infeasible for that instance, which costs more than a
mediocre feasible answer. Check your own output before you submit.

## Worked example

```python
from competition.error_correcting_codes.challenge import ErrorCorrectingCodes
from competition.openkit.rng import instance_seed

challenge = ErrorCorrectingCodes()
track = challenge.tracks[0]                     # n24-k10
instance = challenge.generate_instance(instance_seed(1, track.name, 0), track)
# n = 24, k = 10, four fixed rows

solution = challenge.baseline(instance)
print(solution["distance"])                     # 6 — the bar you must beat
print(challenge.verify(instance, solution))     # Verdict(feasible=True, reason='')

bluff = dict(solution, distance=solution["distance"] + 1)
print(challenge.verify(instance, bluff).reason)
# claimed distance 7 is not the code's distance (6)
```

On that instance the reference solver that proves the competition has headroom reaches
distance `7`.

## Tracks

Three separate leaderboards.

| track | n | k | fixed rows | character |
|---|---|---|---|---|
| `n24-k10` | 24 | 10 | 4 | The most constrained subcode of the three — four imposed rows leave only six free. 1023 codewords an evaluation, so moves are cheap and the constraint is what bites. The warm-up tier. |
| `n24-k12` | 24 | 12 | 3 | Rate one-half at the dimension where exact evaluation starts to cost: 4095 codewords every time you touch a bit. The unconstrained record for [24, 12] is the extended Golay code at distance 8, a long way above what hill climbing finds. |
| `n32-k12` | 32 | 12 | 3 | Longer block, lower rate: 32 bits per row and nine free rows, so the search space is a factor of 2^108 larger than the warm-up's, at the same evaluation cost. The hard tier. |

## Instances

The fixed subcode is `r` independent vectors of weight `n/2`, drawn from the instance
seed by rejection sampling until the span of those `r` rows has minimum weight at least
the track's floor. The floor matters: a fixed subcode containing a light codeword would
cap every submission at that weight and the track would be decided by the draw instead
of by the search.

The subcode is what makes this an instance rather than a lookup. Without it, every
instance of a given `(n, k)` would be the same question with the same published answer
and the competition would be a race to transcribe a table.

Note that the subcode is **random**, so it will not generally sit inside an optimal code
for those parameters: your instance's own ceiling is usually below the published record,
and nobody knows where it is. That is normal for this problem and it is part of what you
are searching for.

Everything derives from `(master_seed, track, nonce)` through `openkit.rng`. The same
seed rebuilds the same instance on any machine.

## The baseline you are beating

**Random restarts with plateau-accepting hill climbing on single bit flips.** The fixed
rows go in verbatim, the rest start random, and one bit of one free row is flipped at a
time.

Two details make it competent rather than a straw man. It ranks a candidate by
`(distance, -number of codewords at that distance)` rather than by distance alone — the
distance landscape is nearly flat, and a climber that cannot tell two equal-distance
codes apart has nothing to follow. And it accepts equal moves, so it walks plateaus
instead of stalling on the first one.

Its budget is stated rather than hidden: **3 restarts of 200 moves each**, counted in
candidate codes evaluated, which is a small fraction of the per-instance time limit. That
is deliberate. The gap between what a hill climber finds at these parameters and what is
known to exist is wide, and that gap is the competition — not the arithmetic of who can
run the same loop for longer.

`baseline.py` is a submittable copy of it.

## What you are aiming at

Every instance's fixed rows are codewords of a code that is **known to be good** for the
track's parameters, so that code is itself a legal completion of the instance and its
minimum distance is reachable on every instance by construction:

| track | parameters | ceiling | the code that reaches it |
|---|---|---|---|
| `n24-k10` | [24, 10] | 8 | a dimension-10 subcode of the extended Golay |
| `n24-k12` | [24, 12] | 8 | the extended binary Golay code |
| `n32-k11` | [32, 11] | 12 | the extended BCH code of length 32 |

Each is the best known minimum distance for its parameters in Grassl's tables.

Where generic search gets to, measured over five instances a track:

| track | shipped baseline | baseline x3 | baseline x9 | ceiling |
|---|---|---|---|---|
| `n24-k10` | 6.00 | 7.00 | 7.00 | 8 |
| `n24-k12` | 5.20 | 5.60 | 6.00 | 8 |
| `n32-k11` | 9.00 | 9.00 | 9.60 | 12 |

Two things to take from that table before you start. The first distance or so is cheap —
more restarts of the shipped hill climber will buy it, and other people will buy it too.
After that it stops: nine times the budget still leaves 75-80% of the ceiling, and a
row-level greedy builder tried as a second generic method did no better. **The rest of
the gap is a method gap, not a budget gap**, and it is the part worth your time.

## Provenance

The problem is **classical coding theory**: the minimum distance of a binary linear code
under fixed length and dimension, and the bounds that constrain it — Singleton, Hamming,
Plotkin and Griesmer. The reference values a solver is implicitly chasing are the tables
of best known binary linear codes maintained by Markus Grassl, *Code Tables: Bounds on
the parameters of various types of codes* (`codetables.de`).

The fixed-subcode instance family, the instance generator, the baseline and the scoring
are ours. **No third party's competition or scoring is reproduced here**; the objective
is the minimum distance itself, which is the standard figure of merit for the problem.
There is no licence to carry, the underlying problem being classical.
