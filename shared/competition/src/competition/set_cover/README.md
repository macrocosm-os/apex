# Minimum Weight Set Cover

Buy a family of sets whose union is the whole universe, for as little as possible.
**Lower is better.**

The textbook answer is greedy: repeatedly take the set with the best
weight-per-newly-covered-element. It is a ln(n) approximation and in most published
random benchmarks it lands within a percent or two of optimal, which is exactly why
those benchmarks make a dead competition. The instances here are built so the ln(n)
factor is something you can see: every family contains sets that are a genuine bargain
at the moment greedy weighs them and a liability the step after it commits. Greedy
cannot take a commitment back. You can.

## The objective

```
score = sum of weights of the sets you chose
```

Lower wins. Your leaderboard score is the mean, over the round's instances, of your
improvement over the shipped baseline on that instance.

## Submission format

A Python file defining `solve(instance)`.

`instance` carries:

| field | meaning |
|---|---|
| `instance.num_elements` | the universe is `0 .. num_elements - 1` |
| `instance.num_sets` | how many sets you may choose from |
| `instance.weights` | `(num_sets,)` int64, strictly positive |
| `instance.sets_ptr` | `(num_sets + 1,)` int64 CSR offsets |
| `instance.sets_elems` | `(total_memberships,)` int64 element ids |
| `instance.members(i)` | the elements of set `i`, as an int64 array |

Return the indices of the sets you are buying, in either encoding:

```python
np.array([3, 17, 42, ...])                 # a list of set indices
np.array([0, 0, 1, 0, 1, ...])             # or a 0/1 indicator of length num_sets
```

An indicator is recognised only when its length is exactly `num_sets` and every entry
is 0 or 1; anything else of any other length is read as an index list.

Rules enforced by `verify`, each of which rejects the submission outright:

* 1-D, integer-valued, finite, and of an integer, unsigned, float or bool dtype.
  Complex, string, object, `datetime64` and `timedelta64` arrays are rejected rather
  than coerced;
* every index in `[0, num_sets)`, with no duplicates;
* **the union of the chosen sets must be the entire universe.** A cover that misses one
  element is infeasible and scores nothing;
* consequently **the empty selection is rejected**, unlike in the knapsack competitions
  in this family where an empty answer is merely worthless. Here it is not an answer.

Verification happens before scoring, so an infeasible submission does not get a bad
score — it gets no score. Check your cover before you spend a submission fee on it.

## Worked example

Four elements, `{0, 1, 2, 3}`, and four sets:

| set | members | weight |
|---|---|---|
| 0 | `{0, 1, 2}` | 300 |
| 1 | `{3}` | 90 |
| 2 | `{0, 1}` | 190 |
| 3 | `{2, 3}` | 220 |

Greedy picks by weight per newly covered element:

1. Nothing covered. Rates are 300/3 = 100, 90/1 = **90**, 190/2 = 95, 220/2 = 110.
   Set 1 is the bargain. Take it.
2. `{3}` covered. Set 0 still brings 3 new at 100, set 2 brings 2 new at **95**, set 3
   now brings only element 2 at 220. Take set 2.
3. `{0, 1, 3}` covered. Element 2 is left: set 0 costs 300 for it, set 3 costs **220**.
   Take set 3.

Greedy returns `{1, 2, 3}` for **500**, and nothing in it is redundant, so the pruning
pass changes nothing. But `{0, 1}` covers everything for 300 + 90 = **390**.

The destructive move finds it. Take the dearest chosen set, set 3, back out and forbid
it. The cover `{1, 2}` now leaves element 2 uncovered, and the only way to reach it is
set 0, giving `{0, 1, 2}` at 580 — worse. Then prune: elements 0 and 1 are now covered
twice, so set 2 is redundant and goes, leaving `{0, 1}` at **390**.

Note what had to happen. The repair alone made things worse, and only the prune that
followed it turned the move into a win. Taking a set out, repairing, *and* pruning is
one move, not three, and a solver that keeps only improvements measured after the prune
is the smallest thing that beats this baseline.

That is the shadow family in miniature. The staircase family needs a stronger version of
the same idea: there, dropping one set leaves a scatter of elements whose patch costs
more than the set did even after pruning, so the cover only improves if you ban that set
and rebuild from nothing.

That is the shadow family in miniature. The staircase family needs a stronger version of
the same idea: there, dropping one set leaves a scatter of elements whose patch costs
more than the set did, so the cover only improves if you ban that set and rebuild the
whole cover from nothing.

## Tracks

Each track is a separate Apex competition with its own leaderboard, and the three are
different instance families, not three sizes of one.

| track | elements | what makes it hard |
|---|---|---|
| `shadow-600` | 600 | Each block of the universe has a cheap set covering all but one or two of it. Greedy takes the shadow and pays a second time to patch the orphans. The trap is local, so a one-set repair finds it. The warm-up tier. |
| `staircase-900` | 900 | A chain of flat-priced sets, each a bargain exactly once. Local repair does not escape it: dropping the last link costs more to patch than the link did. You have to abandon the chain. |
| `mixed-1500` | 1500 | Both traps, at scale, under 320 decoy sets. The two need different moves, and a repair guided only by density walks straight back into one of them. |

## Where the room is

The shipped baseline is Chvatal greedy at three density exponents, each followed by
redundancy elimination, best of three. Measured against a reference solver that adds
remove-and-repair and ban-and-rebuild, the gap on these instances is 14-19% depending on
the track. Giving the baseline three times its budget — nine density exponents instead
of three — closes part of the shadow track's gap and almost none of the other two: this
is a competition about having a move greedy lacks, not about running greedy longer.

Start with the destructive move. Keep both forms of it. Prune after every change.

## Provenance

**Minimum weight set cover** is classical, one of Karp's original NP-complete problems
(Richard M. Karp, *"Reducibility Among Combinatorial Problems"*, 1972).

The shipped baseline is the greedy heuristic analysed in Vasek Chvatal, *"A Greedy
Heuristic for the Set-Covering Problem"*, Mathematics of Operations Research 4(3),
1979 — the result that gives the ln(n) bound — together with the standard
redundancy-elimination post-pass.

The instance families are **ours**, not a reproduction of any published benchmark. The
"shadow" family is a randomised near-miss construction against density greedy; the
"staircase" family is a randomised version of the classical tight example that shows the
ln(n) bound is attained. The scoring here is relative improvement over this
competition's own baseline and is not a reproduction of any other benchmark's scoring.
