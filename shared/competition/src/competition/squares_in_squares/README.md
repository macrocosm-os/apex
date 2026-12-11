# Squares in Squares

Place `n` unit squares, at any rotation you like, so that no two overlap. Your score is
the side of the smallest axis-aligned square that contains all of them. **Lower is
better.**

Without rotation this problem is closed: the best packing of `n` unit squares into an
axis-aligned square has side `ceil(sqrt(n))`, and no rearrangement of axis-aligned
squares beats it. That grid is the shipped baseline. The entire contest is the margin
you can win by tilting — which is exactly why Erich Friedman's survey of this problem
has been updated for thirty years and why most entries in it are records rather than
proofs.

## The objective

```
score = side of the smallest axis-aligned square containing every unit square
      = max( max_i(x_i + h_i) - min_i(x_i - h_i),
             max_i(y_i + h_i) - min_i(y_i - h_i) )
where h_i = 0.5 * (|cos theta_i| + |sin theta_i|)
```

Your leaderboard score is the mean, over the round's instances, of your improvement over
the shipped baseline on that instance.

Measuring the *axis-aligned* bounding square costs you nothing. A packing and its
rotation are the same packing: if your arrangement wants a container tilted by 30
degrees, rotate every square by -30 degrees and submit that. Likewise, translation is
free — the score never looks at where your layout sits.

## Submission format

A Python file defining `solve(instance)`.

`instance` carries:

| field | meaning |
|---|---|
| `instance.num_squares` | `n`, the number of unit squares (also `instance.n`) |
| `instance.seed` | 32 bytes, different every round; a legitimate source of randomness |

Return an `(n, 3)` float array. Row `i` is `(x_i, y_i, theta_i)`: the centre of square
`i` and its rotation in radians. Every square has side exactly 1.

Rejected if: the array is not exactly `(n, 3)`, is not numeric, contains NaN or
infinity, holds a coordinate outside `+/-1e6`, or any two squares overlap.

## Overlap tolerance

Two squares may interpenetrate by at most **1e-9** (in units of a square's side).
Overlap is measured with a separating-axis test: for the four candidate axes — the two
edge normals of each square — the penetration depth is

```
depth = min over axes a of ( half_i(a) + half_j(a) - |(c_i - c_j) . a| )
```

where `half_k(a) = 0.5 * (|a.u_k| + |a.v_k|)` for square `k`'s unit edge directions.
`depth <= 1e-9` is accepted; anything deeper is rejected and the instance scores zero.

Why that number. Good packings are full of exact contacts, and those contacts are
computed through sines and cosines, so they land a few ulps either side of zero — the
reference construction below touches at about `4e-16`. Rejecting at exactly zero would
reject every dense packing. At the other end, 1e-9 of overlap cannot buy you a container
measurably smaller than an honest one: it is eight orders of magnitude below the
difference between the best known packings and the next-best. Aim for zero clearance,
not for a safety margin, and you will be well inside it.

## Worked example

`n = 5`, baseline and reference solution:

```
baseline (score 3.0)              reference (score 2.7071)
+---+---+---+                     +------+  /\  +------+
| 0 | 1 | 2 |                     |  0   | /  \ |  1   |
+---+---+---+                     +------+ \  / +------+
| 3 | 4 |                                   \/
+---+---+                         +------+  /\  +------+
                                  |  2   | /  \ |  3   |
                                  +------+ \  / +------+
```

```python
import math
import numpy as np

g = 1.0 / math.sqrt(2.0)          # 0.70710678...
def solve(instance):
    return np.array([
        [0.5,       0.5,       0.0],
        [1.5 + g,   0.5,       0.0],
        [0.5,       1.5 + g,   0.0],
        [1.5 + g,   1.5 + g,   0.0],
        [1.0 + g/2, 1.0 + g/2, math.pi / 4],   # the tilted one
    ])
```

Side `2 + 1/sqrt(2) = 2.70711` against the baseline's `3`, a 9.76% improvement. This is
the proved optimum for five squares. The tilted square touches all four of its
neighbours with zero clearance — that is what a packing at the limit looks like.

The same idea generalises: for `n = m^2 + 1`, cut the `m x m` grid with one horizontal
and one vertical gap of width `1/sqrt(2)` and drop a 45-degree square into the
cross-shaped hole, giving side `m + 1/sqrt(2)` instead of `m + 1`. That construction is
the reference solver this competition calibrates against, so it is the number to beat,
not the target.

## Tracks

| track | `n` | reference side | baseline side | gap |
|---|---|---|---|---|
| `n5` | 5 | 2.7071 | 3 | 9.76% |
| `n10` | 10 | 3.7071 | 4 | 7.32% |
| `n17` | 17 | 4.7071 | 5 | 5.86% |

All three are `n = m^2 + 1`, the family where the axis-aligned bound is weakest: one
square past a perfect square forces the whole grid up to side `m+1`, while a tilted
arrangement needs only `m + 1/sqrt(2)`. The gap shrinks as `m` grows — by `n = 26` it is
under 5% and the track would not be worth running.

The tracks are not three sizes of one thing. On `n5` the optimum is known and provable
and the ceiling is hard. On `n10` the best known value matches the construction above,
so beating the reference means beating the published record. On `n17` the record (about
4.675) sits *below* the construction, so there is known room above any constructive
answer and the work is search.

## How much of the gap is just compute

None of it. The baseline here is a closed-form construction with no search budget to
scale: the `ceil(sqrt(n))` grid is the *optimal* axis-aligned packing, which is a
theorem, not a time limit. The reference solver is also a construction. The margin
between them is geometry, so there is no amount of extra CPU that moves the number a
submission has to beat, and nobody wins this board by running the same thing longer.

## What a submission cannot do

* It cannot declare its own container — the container is derived from your layout.
* It cannot overlap its way to a smaller score: overlap is checked before scoring, and a
  rejected instance scores zero rather than a reduced amount.
* It cannot see the round's master seed. `instance.seed` is derived from it and is
  stripped from the environment before your file is imported.

## Provenance

The problem is **packing unit squares in a square**, surveyed by Erich Friedman in
*"Packing Unit Squares in Squares: A Survey and New Results"*, Electronic Journal of
Combinatorics, Dynamic Survey DS7 (updated continuously since 1998), and listed as an
open challenge on <https://openchallengelist.com>. The best known side lengths for most
`n` are records contributed over decades; optimality is proved only for a handful of
small cases, `n = 5` among them.

This port implements the **standard formulation** — minimise the side of the enclosing
square, unit squares, free rotation — and the usual `n = m^2 + 1` instance family. It is
**not** a reproduction of any particular site's harness or scoring, and the `1e-9`
overlap tolerance, the `(n, 3)` submission format and the baseline are this port's own
choices. No licensed code or data was copied; the survey and the challenge list are
cited as the source of the problem, not of the implementation.
