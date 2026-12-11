# Hypergraph partitioning

A hypergraph generalises a graph: a **net** (hyperedge) connects any number of vertices,
not just two. Split the vertices into `k` parts of roughly equal size so that as few
nets as possible span more than one part. **Lower is better.**

This is the core routine behind VLSI placement, sparse matrix decomposition and
distributed query planning — the problem hMETIS solves. It is hard in a way ordinary
graph partitioning is not: a net with twelve vertices is cut the moment any one of them
moves, so local moves interact at long range.

## The objective

```
score = number of nets whose pins do not all sit in the same part
```

the standard **cut-net** (connectivity-1) metric. Nets are unweighted and vertices have
unit size.

Your leaderboard score is the mean, over the round's instances, of your improvement over
the shipped baseline on that instance.

## The balance constraint

No part may hold more than

```
max_part_size = floor((1 + epsilon) * n / k)
```

vertices. This is a **hard constraint checked before scoring**, not a penalty folded
into the objective. Without it the trivial answer — put every vertex in part 0 — cuts
nothing and wins. `instance.max_part_size` gives you the number directly; check against
it before you return.

Parts may be empty, provided no part is over the limit. In practice the limit forces at
least `ceil(n / max_part_size)` non-empty parts.

## Submission format

A Python file defining `solve(instance)`.

`instance` carries:

| field | meaning |
|---|---|
| `instance.num_vertices` | `n` |
| `instance.num_nets` | `m` |
| `instance.net_ptr` | `(m+1,)` int64; net `i` owns `net_vertices[net_ptr[i]:net_ptr[i+1]]` |
| `instance.net_vertices` | `(nnz,)` int64, the pins, sorted within each net |
| `instance.vertex_ptr` | `(n+1,)` int64, offsets into `vertex_nets` |
| `instance.vertex_nets` | `(nnz,)` int64, the transpose incidence: which nets a vertex is in |
| `instance.k` | number of parts |
| `instance.epsilon` | balance tolerance |
| `instance.max_part_size` | the hard per-part limit, precomputed |

Return an `(n,)` array of part labels:

```python
np.array([0, 0, 1, 2, 1, ...])     # one label per vertex, each in [0, k)
```

Rules enforced by `verify`, each of which rejects the submission outright:

* exactly `n` labels, 1-D;
* integer-valued, in `[0, k)`;
* real, finite, and of an integer, unsigned, float or bool dtype. Complex, string,
  object, `datetime64` and `timedelta64` arrays are rejected rather than coerced;
* no part over `max_part_size`.

A rejected submission scores as infeasible on that instance, which costs more than a
mediocre feasible answer.

## Worked example

```python
import numpy as np
from competition.hypergraph_partitioning.challenge import HypergraphPartitioning
from competition.openkit.rng import instance_seed

challenge = HypergraphPartitioning()
track = challenge.tracks[0]                      # bisect-clustered
instance = challenge.generate_instance(instance_seed(1, track.name, 0), track)

print(instance.num_nets, instance.max_part_size) # 1800  315

round_robin = np.arange(instance.num_vertices) % instance.k
print(challenge.verify(instance, round_robin))   # Verdict(feasible=True, reason='')
print(challenge.score(instance, round_robin))    # 1518.0 — balanced and terrible

baseline = challenge.baseline(instance)          # BFS ordering + one refinement pass
print(challenge.score(instance, baseline))       # 231.0 — the bar you must beat

everything_in_one = np.zeros(instance.num_vertices, dtype=np.int64)
print(challenge.verify(instance, everything_in_one))
                                                 # rejected: over the balance limit
```

The reference solver that proves the competition has headroom reaches 205.0 on this
instance, about 11% below the baseline.

Run a candidate over a whole round locally:

```sh
cd shared/competition/src
python -m competition.hypergraph_partitioning.harness evaluate \
    --submission competition/hypergraph_partitioning/baseline.py --seed 1
```

## Tracks

Three separate leaderboards, differing in what makes them hard rather than only in size.

| track | n | k | epsilon | character |
|---|---|---|---|---|
| `bisect-clustered` | 600 | 2 | 0.05 | Strong planted structure, two parts, a loose 5% tolerance. The signal is there to be found. The warm-up tier. |
| `k4-mixed` | 1200 | 4 | 0.05 | Six latent groups but four parts, so the natural clustering does not line up with the part count, and nets are larger (up to 12 pins). Deciding which groups share a part is the job. |
| `k8-tight-balance` | 2000 | 8 | 0.03 | Strong structure, but eight-way balance at 3% leaves almost no slack: most single-vertex moves are blocked by the limit and progress needs swaps. The hard tier. |

## Instances

A **planted-cluster** scheme. Vertices are drawn into latent groups; each net is drawn
either entirely inside one group (with probability `locality`) or uniformly at random
across all vertices. So there is a good partition to find, but the latent groups do not
necessarily match `k`, and the non-local nets stitch the groups together well enough
that the structure cannot simply be read off.

The transpose incidence (`vertex_ptr` / `vertex_nets`) is built once at generation time,
because every serious solver wants vertex-to-nets and recomputing it per call is the
easiest way to blow the time budget.

Everything derives from `(master_seed, track, nonce)` through `openkit.rng`. The same
seed rebuilds the same hypergraph on any machine.

## The baseline you are beating

A **breadth-first linear ordering cut into k equal consecutive chunks, followed by one
boundary-refinement pass**. The ordering-then-slicing partitioner predates the
multilevel era and is still what you reach for when you want something defensible in
twenty lines: BFS from the highest-degree vertex keeps a net's vertices adjacent in the
ordering, so most nets land inside one chunk. See `baseline.py`, which is a submittable
copy of it.

The refinement pass is in the baseline on purpose. Slicing an ordering strands every
vertex that happens to sit near a chunk boundary, and sweeping those once is cheap and
obvious enough that any miner would do it on day one, so the bar already includes it.
What the baseline cannot do is repair a bad early decision — which is exactly where a
real refiner earns its keep.

## Provenance

The problem is **classic hypergraph partitioning** in the multilevel tradition of George
Karypis and Vipin Kumar — *"Multilevel k-way Hypergraph Partitioning"* and the hMETIS
line of work, 1998/1999 — with the **cut-net (connectivity-1) objective** and the
standard `(1 + epsilon)` balance constraint. It is also featured as **challenge c005 on
The Innovation Game** (`tig-foundation/tig-monorepo`, MIT licensed).

Instance generation is a planted-cluster scheme of our own, not a copy of TIG's
generator. Inspired by TIG c005; **standard cut-net formulation, not a faithful
reproduction of TIG's scoring**. A solver tuned here will not transfer to TIG's
leaderboard unchanged.
