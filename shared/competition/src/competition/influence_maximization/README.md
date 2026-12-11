# Influence maximisation

Pick `k` nodes to seed a cascade through a network so that the expected number of
people eventually activated is as large as possible.

**Higher is better.** A submission is scored on the expected spread of its seed set,
relative to the DegreeDiscount seed set this competition ships as its baseline.

---

## The model

Independent Cascade. A seed node starts active. When a node becomes active at step `t`,
it gets exactly one chance, at step `t+1`, to activate each of its out-neighbours;
on edge `u -> v` it succeeds with probability `p(u, v)`. Success or failure is
independent per edge, and a node that fails never gets a second try. The process stops
when a step activates nobody.

## How spread is measured — read this before you write anything

Expected spread has no closed form, so it has to be estimated. This competition does
**not** estimate it with fresh Monte Carlo at scoring time. Every instance carries a
fixed set of pre-sampled **live-edge graphs**, drawn once from the instance's seed:
each edge is independently kept with probability `p(u, v)`, and in a sample a seed set
activates exactly the nodes reachable from it.

```
score(S) = mean over samples r of | nodes reachable from S in sample r |
```

This is the live-edge formulation from Kempe, Kleinberg & Tardos §4.1 — the same
objective, with the expectation replaced by a fixed empirical average.

Two consequences, both in your favour:

- **The objective is fully visible.** `instance.samples` is the scoring function. You
  can compute your own score exactly, with no simulation noise and no guessing.
- **The score is reproducible.** Re-scoring the same submission on the same instance
  gives the same number, forever. Running your own cascade simulation instead of
  reading the samples will give you a *different* number from the one you are scored
  on, so don't.

## Submission format

A Python file defining `solve(instance)`:

```python
def solve(instance):
    ...
    return seeds   # at most instance.k distinct node indices
```

`instance` exposes:

| field | meaning |
|---|---|
| `instance.n` | number of nodes |
| `instance.k` | the seed budget |
| `instance.edges` | `(m, 2)` `int64` directed edges, `u -> v` |
| `instance.probs` | `(m,)` `float64` activation probability per edge |
| `instance.out_neighbours` | tuple of `n` `int64` arrays |
| `instance.out_probs` | tuple of `n` `float64` arrays, aligned with the above |
| `instance.in_degree` | `(n,)` `int64` |
| `instance.samples` | tuple of live-edge graphs; `samples[r][u]` is a tuple of heads |
| `instance.family` | `"weighted_cascade"`, `"preferential_attachment"`, `"communities"` |

Return a list, tuple or 1-D numpy array of node indices. Rejected with a reason:
more than `k` seeds, duplicates, negative or out-of-range indices, non-integers, `NaN`,
nested arrays, a bare number, a string. Fewer than `k` seeds is accepted — it is simply
never a good idea.

## Worked example

Four nodes, two live-edge samples:

```
instance.n = 4,  instance.k = 1
samples[0] = ((1, 2), (), (), ())     # 0 -> 1 and 0 -> 2 are live
samples[1] = ((1,), (3,), (), ())     # 0 -> 1 and 1 -> 3 are live
```

Seeding `[0]`: in sample 0 it reaches `{0, 1, 2}`, three nodes; in sample 1 it reaches
`{0, 1, 3}`, three nodes. Score `(3 + 3) / 2 = 3.0`.

Seeding `[1]`: sample 0 gives `{1}`, sample 1 gives `{1, 3}`. Score `(1 + 2) / 2 = 1.5`.

So `[0]` scores 3.0 and `[1]` scores 1.5. Seeding `[0, 1]` would be rejected here —
`k` is 1.

## Tracks

Each track is its own leaderboard, and the three reward different things.

| Track | Instance | Why it is different |
|---|---|---|
| `wc-1000-k10` | 1000 nodes, random digraph, weighted cascade (`p = 1/in-degree`), 10 seeds, 24 samples | Popularity is penalised: the more people point at a node, the less likely each of them is to activate it. Degree-based intuition actively misleads. |
| `pa-1500-k25` | 1500 nodes, preferential attachment, uniform `p = 0.10`, 25 seeds, 24 samples | Hubs really are the right answer, so everyone finds them. The margin is entirely in *overlap* — hubs whose neighbourhoods coincide. |
| `comm-1200-k25` | 1200 nodes, 12 dense communities joined by rare but highly infectious bridges, 25 seeds, 24 samples | A seed that owns one community is worth less than coverage spread across many. Marginal-gain reasoning dominates; local degree signal does not see community structure at all. |

## Scoring

For each instance, `quality = (your_spread - baseline_spread) / baseline_spread`,
averaged over the round's instances and clamped by the kit. A tie with the baseline
normalises to 0.5. An infeasible submission contributes `-1`, so a malformed seed set
costs more than a mediocre one.

## Provenance

The problem, the Independent Cascade model and the greedy `(1 - 1/e)` result are from:

> D. Kempe, J. Kleinberg and É. Tardos, *Maximizing the Spread of Influence through a
> Social Network*, KDD 2003.

The live-edge (reachability) view of Independent Cascade used for scoring is from
§4.1 of that paper.

The problem is also featured as challenge **c008** in The Innovation Game monorepo
(`tig-foundation/tig-monorepo`, MIT licensed).

The baseline is **DegreeDiscountIC**:

> W. Chen, Y. Wang and S. Yang, *Efficient Influence Maximization in Social Networks*,
> KDD 2009.

**Honesty note.** This is the standard formulation, not a faithful reproduction of
TIG's c008 scoring or of its instance generator — neither was copied. Instance families
(random digraph with weighted cascade, Barabási–Albert preferential attachment,
stochastic-block communities) are the conventional synthetic benchmarks for this
problem and are generated by our own code. The fixed-sample objective is a deliberate
departure from "estimate the expectation freshly each time": it is what makes the
leaderboard reproducible, and it is stated here rather than hidden.
