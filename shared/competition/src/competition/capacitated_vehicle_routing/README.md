# Capacitated vehicle routing with time windows

A fleet of identical vehicles leaves one depot, serves every customer exactly once, and
comes back. Each customer has a demand that counts against the vehicle's capacity, a
service duration, and a **time window**: a vehicle may arrive early and wait, but it may
not begin service after the window closes. Travel time equals Euclidean distance.

Minimise the total distance driven. **Lower is better.**

What makes it hard is that the two constraints pull in opposite directions. Capacity
wants geographically compact routes; time windows want routes ordered by the clock,
which is frequently the opposite order. A plan that is excellent for pure CVRP is often
infeasible once the windows are applied, and the repair is rarely local.

## The objective

```
score = sum over routes of ( depot -> first customer -> ... -> last customer -> depot )
```

measured in Euclidean distance and rounded to six decimals. Waiting time is free; only
distance is paid for. The number of vehicles is not part of the objective — you may use
as many or as few as the constraints allow.

Your leaderboard score is the mean, over the round's instances, of your improvement over
the shipped baseline on that instance.

## Submission format

A Python file defining `solve(instance)`.

`instance` carries:

| field | meaning |
|---|---|
| `instance.coords` | `(n+1, 2)` float64; index 0 is the depot, customers are `1..n` |
| `instance.demands` | `(n+1,)` int64, `demands[0] == 0` |
| `instance.ready` | `(n+1,)` float64, earliest service start |
| `instance.due` | `(n+1,)` float64, latest service start |
| `instance.service` | `(n+1,)` float64, service duration |
| `instance.distance` | `(n+1, n+1)` float64, Euclidean travel time |
| `instance.capacity` | per-vehicle load limit |
| `instance.horizon` | every vehicle must be back at the depot by this time |
| `instance.n` | number of customers, excluding the depot |

Return a list of routes, each a sequence of customer indices in visit order, **without**
the depot:

```python
[[3, 17, 4], [9, 1, 22, 8], ...]
```

A 2-D array of equal-length routes padded with `0` is accepted too, since 0 is the depot
and never a customer.

Rules enforced by `verify`, each of which rejects the submission outright:

* every customer `1..n` appears on **exactly one** route — an unserved customer is not a
  worse answer, it is not an answer, so the empty plan is rejected rather than scored;
* no customer appears twice;
* route entries are finite, integer-valued and in `[1, n]`;
* each route's total demand is within `capacity`;
* service at each customer begins no later than its `due` time, arriving early and
  waiting until `ready` being allowed;
* each route returns to the depot by `horizon`.

Empty routes are ignored — a vehicle left in the yard is not an error.

A rejected submission scores as infeasible on that instance, which costs more than a
mediocre feasible answer. Check your own plan before you submit.

## Worked example

```python
from competition.capacitated_vehicle_routing.challenge import CapacitatedVehicleRouting
from competition.openkit.rng import instance_seed

challenge = CapacitatedVehicleRouting()
track = challenge.tracks[0]                      # c50-clustered-wide
instance = challenge.generate_instance(instance_seed(1, track.name, 0), track)

one_each = [[c] for c in range(1, instance.n + 1)]   # a vehicle per customer
print(challenge.verify(instance, one_each))      # Verdict(feasible=True, reason='')
print(challenge.score(instance, one_each))       # 1959.051585 — legal and terrible

baseline = challenge.baseline(instance)          # Solomon I1 insertion, 4 routes
print(challenge.score(instance, baseline))       # 702.0399 — the bar you must beat

print(challenge.verify(instance, [[1, 2]]))      # rejected: 48 customers unserved
```

The reference solver that proves the competition has headroom reaches about 476 on this
instance, roughly 32% below the baseline.

Run a candidate over a whole round locally:

```sh
cd shared/competition/src
python -m competition.capacitated_vehicle_routing.harness evaluate \
    --submission competition/capacitated_vehicle_routing/baseline.py --seed 1
```

## Tracks

Three separate leaderboards, deliberately different in kind rather than only in size.

| track | customers | capacity | windows | character |
|---|---|---|---|---|
| `c50-clustered-wide` | 50, in tight clusters | 200 | wide (±120) | Close to pure capacitated routing: the clock rarely binds, so the work is in the geometry. The warm-up tier. |
| `r100-random-tight` | 100, uniformly scattered | 150 | narrow (±30) | No cluster structure to exploit and the clock binds hard, so routes are driven by time order rather than by proximity. |
| `rc150-mixed-squeezed` | 150, half clustered and half scattered | 90 | ±45 | A small vehicle and a moderate clock, both binding at once and pulling opposite ways. The hard tier. |

## Instances

Customers are laid out in the Solomon geographies — clustered (C), uniform random (R),
or half of each (RC) — on a 100x100 square with the depot at its centre. Demands are
uniform integers.

Time windows are **laid over a feasible reference solution** rather than drawn
independently: a random capacity-feasible set of routes is simulated first and each
window is centred on that route's arrival time, with the horizon set to the reference's
latest return. Windows drawn independently of the geometry produce instances that are
often infeasible outright, and an infeasible instance is indistinguishable from a broken
verifier when a miner hits one. A useful consequence of this construction is that every
customer is reachable on a route of its own, so a heuristic always has a feasible
fallback and can never be left holding a customer it cannot place.

Everything derives from `(master_seed, track, nonce)` through `openkit.rng`. The same
seed rebuilds the same instance on any machine.

## The baseline you are beating

**Solomon's I1 sequential insertion heuristic** — the standard constructive algorithm
for CVRPTW. Routes are opened on the customer farthest from the depot and grown by
repeatedly inserting whichever unrouted customer costs the least extra distance at a
feasible position, with push-forward checking so a late insertion never silently breaks
the tail of the route. See `baseline.py`, which is a submittable copy of it.

It is a real algorithm, not a straw man: noticing that time windows exist does not beat
it. Beating it takes genuine improvement search.

## Provenance

The **Capacitated Vehicle Routing Problem** is due to G. B. Dantzig and J. H. Ramser,
*"The Truck Dispatching Problem"*, Management Science 6(1), 1959. The time-window
variant and its canonical benchmark instance families — the clustered, random and mixed
customer geographies labelled C, R and RC — are due to Marius M. Solomon, *"Algorithms
for the Vehicle Routing and Scheduling Problems with Time Window Constraints"*,
Operations Research 35(2), 1987. The insertion heuristic shipped as the baseline is
Solomon's I1 from the same paper. Vehicle routing is also featured as a challenge on
**The Innovation Game** (`tig-foundation/tig-monorepo`, MIT licensed).

What is implemented here is the **standard formulation** — minimise total Euclidean
distance subject to capacity and time-window feasibility — with instances generated in
the Solomon *style*. These are **not** Solomon's published instances, **not** a
reproduction of TIG's generator, and **not** a faithful reproduction of any particular
implementation's scoring. A solver tuned here will not transfer unchanged to either
benchmark.
