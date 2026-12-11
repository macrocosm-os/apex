# Keller Graph

Find a large **clique** — a set of vertices that are pairwise adjacent — in a Keller
graph. **Higher is better.**

The Keller graph `G(d, s)` has one vertex for every tuple in `{0, ..., s-1}^d`. Two
vertices are adjacent when they

1. differ in **at least two** coordinates, and
2. differ by **exactly `s/2`** in **at least one** coordinate.

That is the whole rule. Vertex `i` is the base-`s` digits of `i`, most significant
first.

## Why this graph

Keller conjectured in 1930 that every tiling of `R^d` by translates of a unit cube
contains two cubes sharing a full face. Corradi and Szabo turned the conjecture into a
clique problem: it fails in dimension `d` exactly when `G(d, 4)` has a clique of size
`2^d`. That reduction is how the question was finally settled — Mackey found a clique of
size 256 in `G(8, 4)`, and a 2020 computer proof closed `d = 7`.

The clique numbers of the small Keller graphs are known, hard-won numbers: **28** for
`G(5, 4)` and **60** for `G(6, 4)`. They are the ceiling on two of these tracks and you
should know where they are before you tune anything. `G(5, 6)` has no published clique
number.

## The objective

```
score = number of vertices in your clique
```

Your leaderboard score is the mean, over the round's instances, of your improvement over
the shipped baseline on that instance. A set that is not a clique is rejected and scores
zero for that instance — not a reduced score — so check before you submit.

## Submission format

A Python file defining `solve(instance)`.

`instance` carries:

| field | meaning |
|---|---|
| `instance.dim` | `d` |
| `instance.symbols` | `s`, always even |
| `instance.num_vertices` | `V = s ** d` |
| `instance.vertices` | `(V, d)` int8; row `i` is the base-`s` digits of `i` |
| `instance.adjacency` | `(V, W)` uint64 bitset; bit `j` of row `i` is set iff `i ~ j`, with bit `j` in word `j // 64` at position `j % 64` |
| `instance.degree` | every vertex has exactly this many neighbours |
| `instance.seed` | 32 bytes, different every round |

Return a 1-D array of vertex indices, or a 0/1 indicator vector of length `V`. Order
does not matter.

Rejected if: not 1-D, not numeric, contains NaN, infinity or a non-integer, contains a
duplicate, names an index outside `[0, V)`, names more than `degree + 1` vertices (no
clique in a regular graph can), or names two vertices that are not adjacent.

Adjacency is re-derived from the vertices' coordinates when your submission is checked —
it is not a lookup into the same table the baseline used.

## Worked example

`G(2, 4)`: 16 vertices, tuples over `{0,1,2,3}`. Take `(0,0)` and `(2,2)`. They differ
in two coordinates, and both differ by exactly 2, so they are adjacent. `(0,0)` and
`(2,0)` differ by 2 in the first coordinate but only in one coordinate, so they are
**not** adjacent — that second-coordinate condition is the one people get wrong.

```python
import numpy as np

def solve(instance):
    # The greedy skeleton, in bitsets. Start somewhere, keep intersecting
    # neighbourhoods, take the candidate that keeps the most candidates alive.
    adj, V = instance.adjacency, instance.num_vertices
    clique, candidates = [0], adj[0].copy()
    while True:
        members = np.flatnonzero(
            np.unpackbits(candidates.view(np.uint8), bitorder="little")[:V]
        )
        if members.size == 0:
            return np.array(clique, dtype=np.int64)
        scores = np.bitwise_count(adj[members] & candidates).sum(axis=1)
        pick = int(members[int(np.argmax(scores))])
        clique.append(pick)
        candidates &= adj[pick]
```

## Tracks

| track | graph | vertices | degree | baseline | reference | gap | known clique number |
|---|---|---|---|---|---|---|---|
| `d5-s4` | `G(5, 4)` | 1 024 | 776 | 25 | 28 | 12.0% | 28 |
| `d6-s4` | `G(6, 4)` | 4 096 | 3 361 | 51 | 55 | 7.8% | 60 |
| `d5-s6` | `G(5, 6)` | 7 776 | 4 646 | 24 | 26 | 8.3% | not published |

The tracks differ in kind as well as size. `d5-s4` is the warm-up and its ceiling is
close: 28 is the clique number, the baseline reaches 25, and there are exactly three
vertices to win. `d6-s4` is the graph whose clique number of 60 took a dedicated
computation, and the reference solver only reaches 55, so the top of that board is open.
`d5-s6` is a different graph rather than a bigger one — six symbols, adjacency keyed on
a difference of 3, sparser neighbourhoods relative to the vertex count, and no published
clique number, so nobody knows where its ceiling is.

Two candidate tracks were dropped on evidence. `G(4, 4)` is out because greedy already
reaches its clique number of 12 — no headroom, a dead board. `G(7, 4)` is out because
16 384 vertices put the baseline an order of magnitude over its time budget, and neither
the baseline nor the reference solver gets near the known 124, so the track would have a
large theoretical gap and no demonstrable one. `G(3, 6)`, `G(4, 6)`, `G(3, 8)`,
`G(3, 10)` and `G(3, 12)` are all out because greedy reaches what a local search
reaches.

## How much of the gap is just compute

Measured, and stated here because it changes how you should spend your time.

Giving the shipped baseline three times its budget — 192 starting vertices instead of 64
— gains **nothing** on any track: 25, 51 and 24 again. But randomising the greedy
tie-break and restarting for three times the baseline's running time reaches **28, 53
and 25** — that is the whole gap on `d5-s4` and roughly half of it on the other two.

So: the first half of the margin is cheap and everyone will take it. What is left is the
part that needs a search which can *undo* a choice, and that is what this competition is
actually paying for.

## What a submission cannot do

* It cannot pass off a non-clique: adjacency is re-checked pairwise from coordinates.
* It cannot force the verifier into a huge computation: a set larger than `degree + 1`
  is rejected before any pairwise work, and the pairwise check is blocked.
* It cannot see the round's master seed. `instance.seed` is derived from it and is
  stripped from the environment before your file is imported.

## Provenance

The problem is the **Keller conjecture clique problem**: O. H. Keller, "Uber die
luckenlose Erfullung des Raumes mit Wurfeln" (1930); K. Corradi and S. Szabo, "A
combinatorial approach for Keller's conjecture", *Periodica Mathematica Hungarica* 21
(1990) 95-100, which gives the graph formulation used here; J. Mackey, "A cube tiling of
dimension eight with no facesharing" (2002); and J. Brakensiek, M. Heule, J. Mackey and
D. Narvaez, "The resolution of Keller's conjecture" (2020). The challenge is listed as
**"Keller Zero"** on <https://openchallengelist.com>.

This port implements the **standard formulation** — maximum clique in `G(d, s)` —
constructed directly from the published adjacency rule. It is **not** a reproduction of
any site's harness or scoring, and no published clique is shipped, embedded or used
anywhere in the baseline, the reference solver or the verifier. The track selection, the
bitset instance format, the submission format and the baseline are this port's own. The
clique numbers quoted above are cited so that submitters know where the ceiling is.
