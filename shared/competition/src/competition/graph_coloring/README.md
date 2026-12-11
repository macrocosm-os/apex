# Graph colouring

Colour every vertex of a graph so that no edge joins two vertices of the same colour,
using as few colours as possible.

**Lower is better.** A submission is scored on the number of distinct colours it uses,
relative to the DSATUR colouring this competition ships as its baseline.

---

## The rules

- You are given an undirected simple graph on `n` vertices.
- You return a colour label for every vertex.
- A colouring is **proper** when no edge has the same label at both ends.
- An improper colouring is **infeasible**, not merely bad: it scores zero on that
  instance regardless of how few colours it used. One monochromatic edge is enough.
- Colour labels are plain non-negative integers. They do not have to be contiguous,
  sorted, or start at zero — only the count of distinct labels matters. `[7, 7, 9]`
  scores the same as `[0, 0, 1]`.

## Submission format

A Python file defining `solve(instance)`:

```python
def solve(instance):
    ...
    return colours   # length-n sequence of non-negative ints
```

`instance` exposes:

| field | meaning |
|---|---|
| `instance.n` | number of vertices |
| `instance.edges` | `(m, 2)` `int64` array of edges, each row `u < v` |
| `instance.neighbours` | tuple of `n` `int64` arrays, the adjacency lists |
| `instance.family` | `"flat"`, `"gnp"` or `"leighton"` |
| `instance.planted_k` | the planted colour count, or `0` when the family plants none |

Return a list, tuple or 1-D numpy array of exactly `n` entries. Anything else — a wrong
length, a float that is not a whole number, a negative label, `NaN`, a nested array — is
rejected with a reason rather than silently scored.

## Worked example

A 5-cycle, vertices `0-1-2-3-4-0`:

```
instance.n     = 5
instance.edges = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 4]]
```

```python
return [0, 1, 0, 1, 2]
```

Check the edges: `(0,1)` is 0/1, `(1,2)` is 1/0, `(2,3)` is 0/1, `(3,4)` is 1/2,
`(0,4)` is 0/2. All bichromatic, so the colouring is proper. It uses three distinct
labels, so it scores **3** — which is optimal, since an odd cycle cannot be 2-coloured.

`[0, 1, 0, 1, 0]` would use only two colours but is infeasible: edge `(0, 4)` is
monochromatic. It scores zero.

## Tracks

Each track is its own leaderboard, and the three are different problems, not three
sizes of one.

| Track | Instance | Why it is different |
|---|---|---|
| `flat-250-k10` | 250 vertices, planted equal-sized 10-colouring, cross-class edge density 0.35 | A 10-colouring provably exists. Greedy orderings land in the low twenties, so the whole task is recovering structure that is known to be there. |
| `gnp-300-p50` | Uniform random graph, 300 vertices, `p = 0.5` | No planted colouring and no structure to recover. Pure search quality against a dense graph; improvements come in single colours and are hard-won. |
| `leighton-450-k15` | 450 vertices, planted 15-colouring under 900 embedded cliques of mixed size | Locally dense, globally structured. Large cliques force colours apart locally while the planted colouring stays global; local search that ignores clique structure plateaus early. |

## Scoring

For each instance, `quality = (baseline_colours - your_colours) / baseline_colours`,
averaged over the round's instances and clamped by the kit. Ties with the baseline score
0.5 after normalisation; an infeasible instance contributes `-1`, so a solver that gambles
on an improper colouring loses more than it can gain.

## Provenance

Minimum graph colouring is classical and unowned; the formulation here is the standard
one (minimise the number of colour classes in a proper vertex colouring).

The three instance families follow those used by the **Second DIMACS Implementation
Challenge** (D. S. Johnson and M. A. Trick, eds., *Cliques, Coloring and Satisfiability*,
DIMACS Series in Discrete Mathematics and Theoretical Computer Science, vol. 26, 1996)
and distributed with its benchmark set:

- uniform random graphs, in the style of the `DSJC*` instances (Johnson, Aragon,
  McGeoch & Schevon, *Optimization by simulated annealing: an experimental evaluation;
  part II, graph coloring and number partitioning*, 1991);
- "flat" graphs with a planted equal-sized colouring, in the style of the `flat*`
  instances produced by Culberson's flat graph generator;
- Leighton graphs built by embedding cliques over a planted colouring, in the style of
  the `le450_*` instances (F. T. Leighton, *A graph coloring algorithm for large
  scheduling problems*, Journal of Research of the National Bureau of Standards, 1979).

The baseline is **DSATUR** (D. Brelaz, *New methods to color the vertices of a graph*,
Communications of the ACM 22(4), 1979).

**Honesty note.** These generators are our own reimplementations of the published
*schemes*, not faithful reproductions of the original generators — in particular
Culberson's flat generator equalises vertex degrees and ours does not, and our Leighton
instances use a simpler clique-size distribution than the original. No DIMACS benchmark
file is redistributed here, and no claim is made that an instance from a track matches
any named DIMACS instance.
