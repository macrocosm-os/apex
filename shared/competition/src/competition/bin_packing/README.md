# Bin Packing with Conflicts

Pack every item into bins of fixed capacity. No bin may be overfilled, and no two
*conflicting* items may share a bin. Use as few bins as you can. **Lower is better.**

The reason this is a competition and not a solved problem is the instance family. On
uniformly random item sizes, first-fit-decreasing lands within a percent of optimal and
there is nothing to win. These instances use Falkenauer's **triplet** scheme: the sizes
were generated in groups of three that fill a bin *exactly*, so a packing with zero
slack anywhere exists and uses exactly `n/3` bins. First-fit-decreasing reliably needs
about 17% more than that, and the reason is structural — it places the large items
first and pairs each with the largest partner that still fits, which strands the third
member of nearly every group.

## The objective

```
score = the number of distinct bin indices you used
```

Lower wins. Your leaderboard score is the mean, over the round's instances, of your
improvement over the shipped baseline on that instance.

## Submission format

A Python file defining `solve(instance)`.

`instance` carries:

| field | meaning |
|---|---|
| `instance.n` | number of items |
| `instance.capacity` | every bin holds at most this much (1000 on every track) |
| `instance.sizes` | `(n,)` int64, each in `[250, 490]` |
| `instance.conflicts` | `(n, n)` bool, symmetric, zero diagonal |
| `instance.conflict_ptr` | `(n + 1,)` int64 CSR offsets |
| `instance.conflict_nodes` | int64 neighbour lists the offsets index into |
| `instance.conflicts_with(i)` | the items that may not share a bin with item `i` |

Return an `(n,)` array of bin indices, one entry per item:

```python
np.array([0, 0, 1, 2, 1, ...])      # item 0 and item 1 share bin 0
```

Bin indices live in `[0, n)` and need not be contiguous or start at zero — only the
number of *distinct* indices is scored, so `[5, 5, 9]` scores 2.

Rules enforced by `verify`, each of which rejects the submission outright:

* exactly `n` entries, 1-D, integer-valued, finite, and of an integer, unsigned, float
  or bool dtype. Complex, string, object, `datetime64` and `timedelta64` arrays are
  rejected rather than coerced;
* every index in `[0, n)`;
* **no bin's contents may exceed `capacity`**;
* **no two conflicting items may share a bin**.

A packing that breaks either constraint is INFEASIBLE and scores nothing — not a worse
score, no score. There is no partial credit and no way to leave an item out: an array of
the wrong length is rejected, so every item always has a bin.

The always-feasible fallback is `np.arange(n)`, one item per bin. It scores `n`, which
is about three times the baseline, so it is not a strategy.

## Worked example

Capacity 1000, six items, no conflicts yet.

| item | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| size | 450 | 400 | 300 | 300 | 290 | 260 |

Total size is 2000, so no packing can use fewer than 2 bins.

First-fit-decreasing walks the items largest first:

* item 0 (450) opens bin 0 — load 450;
* item 1 (400) fits in bin 0 — load 850, 150 free;
* item 2 (300) does not fit in bin 0, so it opens bin 1 — load 300;
* item 3 (300) does not fit in bin 0 either, so it joins bin 1 — load 600;
* item 4 (290) joins bin 1 — load 890;
* item 5 (260) fits in neither bin 0 (150 free) nor bin 1 (110 free), so it opens
  bin 2.

**FFD uses 3 bins.** Two are enough: `{0, 4, 5}` is 450 + 290 + 260 = 1000 and
`{1, 2, 3}` is 400 + 300 + 300 = 1000. Both bins are exactly full, with no slack
anywhere — which is what every instance in this competition looks like, by construction.

Notice what FFD got wrong and when. Its very second decision put item 1 beside item 0,
because 400 fitted in the 550 that was free. The optimal packing requires those two
items to be *apart*. First-fit has no way to express that, and no amount of re-running
it will discover it, because the choice is forced by the rule and not by luck.

Now add the conflicts. Say items 1 and 2 may not share a bin. The only exact 1000/1000
split of this instance is the one above, and it puts 1 and 2 together, so it is now
illegal: the optimum rises to 3 bins and FFD's answer becomes optimal. Conflicts do not
make the problem uniformly harder — they remove some of the perfect fillings and leave
others, and knowing which ones survive is the work on the two conflict tracks.

That is the whole competition at six items. At 240 items the same blind spot costs FFD
about fourteen bins.

## Tracks

Each track is a separate Apex competition with its own leaderboard. All three use
Falkenauer triplet sizes; what changes is the conflict regime, which is the dimension
that decides how a packing has to be reasoned about.

| track | items | conflict regime |
|---|---|---|
| `triplet-240` | 240 | None. The classical t-family problem, pure packing. The warm-up tier. |
| `triplet-conflict-360` | 360 | Sparse uniform conflicts (~1.2% of pairs). The perfect triples are still there, but some are now forbidden, so a solver that chases exact fillings must know when to abandon one. |
| `triplet-exclusion-450` | 450 | Six classes, with conflict between *every* pair in the same class. A bin's three items must come from three different classes. The hard tier: packing and exclusion pull in different directions. |

A quadruplet-sized family (groups of four filling a bin exactly) was built and dropped:
first-fit-decreasing lands within 4% of the volume bound on it, which is not enough room
for a competition. The honest fix was a different conflict regime, not a weaker
baseline.

## Where the room is

The shipped baseline is conflict-aware first-fit-decreasing plus two bin-elimination
passes. Against a reference solver that constructs bins by searching for *exact
completions*, the gap is 12.2-12.5% on every track.

That gap is structural, and the measurement says so. Giving the baseline three times its
elimination budget changes the result by nothing at all. Re-running FFD from 40
perturbed item orderings and keeping the best — the obvious way to spend more compute on
the same algorithm — recovers one or two bins out of ninety and leaves the gap at 11%.
This is not a competition you win by running the baseline longer; you win it by asking a
question first-fit never asks.

Start there: for each new bin, take the largest unplaced item and look for a pair that
closes the bin exactly. A size-indexed lookup makes that nearly free.

## Provenance

**One-dimensional bin packing** is classical, listed as problem SR1 in Michael R. Garey
and David S. Johnson, *Computers and Intractability: A Guide to the Theory of
NP-Completeness*, 1979. The 11/9 asymptotic bound for first-fit-decreasing is Johnson's,
from the same literature, and is a reference point here — it is **not** computed by this
competition.

The **triplet instance scheme** is Emanuel Falkenauer, *"A hybrid grouping genetic
algorithm for bin packing"*, Journal of Heuristics 2(1), 1996 — the t60/t120/t249/t501
family. Instances here are generated to Falkenauer's published scheme (bin capacity
1000, large item drawn in [380, 490], the group completed to exactly 1000); they are
**not** copies of his published instance files.

The **conflict-graph variant** is bin packing with conflicts, as in Klaus Jansen and
Sabine Ohring, *"Approximation algorithms for time constrained scheduling"*, Information
and Computation 132(2), 1997. The conflict graphs used here, the track parameters, and
the relative scoring are this competition's own, and are not a reproduction of any
published benchmark's scoring.
