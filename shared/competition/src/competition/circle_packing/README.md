# Circle Packing

Place `n` unit circles so that no two overlap. Your score is the radius of the smallest
circle containing all of them. **Lower is better.**

The shipped baseline is the best hexagonal-lattice packing. Hexagonal is the densest
packing of equal circles in the plane, so for large `n` it is nearly the answer; at
these sizes it is not, because the boundary dominates and the best known packings are
irregular. That boundary effect is the entire competition.

**Read this before you start: this board has a known ceiling.** The best known radii for
these `n` are published and have stood for years. The baseline sits about 5.8% above
them. That is the whole prize — there is no regime here where a better algorithm keeps
paying indefinitely.

## The objective

```
score = radius of the smallest enclosing circle of your centres, plus 1
```

Your leaderboard score is the mean, over the round's instances, of your improvement over
the shipped baseline on that instance.

The enclosing circle is computed exactly from your centres (Welzl's incremental
construction), so you do not declare it and translating your whole packing changes
nothing.

## Submission format

A Python file defining `solve(instance)`.

`instance` carries:

| field | meaning |
|---|---|
| `instance.num_circles` | `n`, the number of unit circles (also `instance.n`) |
| `instance.seed` | 32 bytes, different every round; a legitimate source of randomness |

Return an `(n, 2)` float array of circle centres. Every circle has radius 1.

Rejected if: the array is not exactly `(n, 2)`, is not numeric, contains NaN or
infinity, holds a coordinate outside `+/-1e6`, or any two centres are closer than
`2 - 1e-9`.

## Overlap tolerance

Two circles are accepted when their centres are at least **`2 - 1e-9`** apart — that is,
up to `1e-9` of interpenetration.

Why that number. A packing at the limit is held together by exact contacts, and those
contacts come out of a square root, so they land a few ulps either side of 2; rejecting
at exactly 2 would reject every packing worth submitting. At the other end, 1e-9 of
slack per contact cannot buy a measurably smaller enclosing circle — it is six orders of
magnitude below the spacing between consecutive best known radii. Aim for zero
clearance, not for a safety margin.

## Worked example

`n = 7`. The hexagonal answer is exact here and no search beats it: one circle at the
centre, six around it, enclosing radius 3.

```python
import math
import numpy as np

def solve(instance):
    centres = [(0.0, 0.0)]
    for k in range(6):
        angle = k * math.pi / 3
        centres.append((2 * math.cos(angle), 2 * math.sin(angle)))
    return np.array(centres)
```

Score `2 + 1 = 3`. (`n = 7` is not a track precisely because the lattice is optimal
there and the competition would be dead.)

## Tracks

| track | `n` | baseline radius | reference radius | gap | best known |
|---|---|---|---|---|---|
| `n14` | 14 | 4.6056 | 4.3350 | 5.87% | ~4.328 |
| `n20` | 20 | 5.4389 | 5.1262 | 5.75% | ~5.122 |
| `n21` | 21 | 5.5826 | 5.2599 | 5.78% | ~5.252 |

These three were chosen by measurement across `n = 10..33`: almost everywhere else the
hexagonal baseline is within a few percent of the best known packing and the track would
not be worth running. Note how close the reference column already is to the best known
column — the reference solver is a multi-start separation search and it essentially
reaches the records, which is the honest shape of this competition.

The tracks differ in kind, not only in size. `n14` is the widest gap and the lattice
simply wastes a boundary cell. `n20` looks like it should suit a shell structure and
does not. `n21` is the hard tier: good arrangements contain a **rattler**, a circle that
touches nothing and is free to move, and a local search that drives every circle into
contact will not find them.

## How much of the gap is just compute

Measured. The baseline's only tunable is how finely it scans lattice offsets; tripling
that scan, from 7 offsets per axis to 21, changes the result on **no track** — 4.6056,
5.4389 and 5.5826 either way. The baseline is a lattice, and no amount of extra time
makes a lattice irregular. What a submission wins here is the boundary effect, and that
is structural.

What is *not* structural is the ceiling: see the table above. The reference solver
already lands within about a thousandth of the published best known radii, so the room
above it is real but very thin.

## What a submission cannot do

* It cannot declare its own container — the enclosing circle is computed from your
  centres.
* It cannot overlap its way down: feasibility is checked before scoring, and a rejected
  instance scores zero rather than a reduced amount.
* It cannot see the round's master seed. `instance.seed` is derived from it and is
  stripped from the environment before your file is imported.

## Provenance

The problem is **packing congruent circles in a circle**, studied classically by
R. L. Graham, B. D. Lubachevsky, K. J. Nurmela and P. R. J. Ostergard — see "Dense
packings of congruent circles in a circle", *Discrete Mathematics* 181 (1998) 139-154 —
with best known radii maintained in the Packomania tables.

This port implements the **standard formulation** — minimise the enclosing radius for
unit circles, free placement — and is **not** a reproduction of any paper's or site's
harness, scoring or data. No table of published packings is shipped, referenced or used
anywhere in the baseline, the reference solver or the verifier; the best known values
quoted above are cited only so that submitters know where the ceiling is. The `1e-9`
contact tolerance, the `(n, 2)` submission format, the hexagonal baseline and the choice
of `n` are this port's own.
