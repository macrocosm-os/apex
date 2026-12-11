# Flexible Job Shop Scheduling

Each job is an ordered chain of operations. Each operation may run on any one of a
subset of the machines, taking a different amount of time depending on which one. A
machine runs one operation at a time. Finish everything as early as possible.
**Lower is better.**

Two decisions are tangled together, and that is the problem: *which* machine each
operation goes to, and *in what order* each machine runs what it was given. Solve either
one in isolation and the other punishes you.

These instances all contain a **bottleneck**: two or three machines that are both the
fastest in the shop and eligible for most of the work. Greedy earliest-completion
dispatching — the standard competent answer, and this competition's baseline — is drawn
straight onto them, and the makespan it produces is simply the load on those machines.
No amount of resequencing touches that. The work has to move, and moving it costs more
processing time before it saves any, which is why the greedy rule never does it.

## The objective

```
score = max over operations of (start time + duration on its machine)
```

Lower wins. Your leaderboard score is the mean, over the round's instances, of your
improvement over the shipped baseline on that instance.

## Submission format

A Python file defining `solve(instance)`.

`instance` carries:

| field | meaning |
|---|---|
| `instance.num_jobs` | how many jobs |
| `instance.num_ops` | operations, numbered `0 .. num_ops - 1` |
| `instance.num_machines` | how many machines |
| `instance.op_ptr` | `(num_jobs + 1,)` int64; job `j` owns ops `op_ptr[j]:op_ptr[j+1]` |
| `instance.op_job` | `(num_ops,)` int64, the job each operation belongs to |
| `instance.eligible` | `(num_ops, num_machines)` bool |
| `instance.durations` | `(num_ops, num_machines)` int64 — meaningless where ineligible |
| `instance.machines_for(op)` | the machines `op` may run on |
| `instance.predecessor(op)` | the operation that must finish first, or `-1` |

Operations within a job are numbered consecutively and must run in that order.

Return a `(num_ops, 2)` int array — row `op` is `(machine, start_time)`:

```python
np.array([[3, 0],        # operation 0 runs on machine 3 starting at time 0
          [1, 47],       # operation 1 runs on machine 1 starting at time 47
          ...])
```

Rules enforced by `verify`, each of which rejects the submission outright:

* exactly shape `(num_ops, 2)`, integer-valued, finite, non-negative, and of an integer,
  unsigned, float or bool dtype. Complex, string, object, `datetime64` and `timedelta64`
  arrays are rejected rather than coerced;
* start times at most 1,000,000,000 — far above anything a sensible schedule needs, and
  there so that a hostile value cannot overflow the arithmetic that follows it;
* every operation on a machine it is **eligible** for;
* **precedence**: an operation may not start before the previous operation of its job
  has finished;
* **machine capacity**: no machine may run two operations at overlapping times.

Idle time is legal — you may start an operation later than you have to. It just costs
you, because the makespan is the objective and feasibility is not.

## Worked example

Two jobs, two machines. Job A is operations 0 then 1; job B is operations 2 then 3.

| operation | machine 0 | machine 1 |
|---|---|---|
| 0 (job A, first) | 4 | 10 |
| 1 (job A, second) | 10 | 3 |
| 2 (job B, first) | 5 | 12 |
| 3 (job B, second) | 12 | 4 |

Machine 0 is the fast one, and both jobs want it first. Earliest-completion dispatching
places operation 0 on machine 0 at time 0 (done at 4), then operation 2 on machine 0 at
time 4 (done at 9) — machine 0 finishes it at 9, machine 1 would finish it at 12, so the
greedy rule takes machine 0. Operation 1 then runs on machine 1 from 4 to 7, and
operation 3 on machine 1 from 9 to 13. **Makespan 13.**

Now make the move the greedy rule will not. Put operation 2 on machine 1 instead — it
takes 12 there rather than 5, which is more than twice the work, and dispatching
rejects it for exactly that reason. Dispatching is right: the best schedule containing
that assignment has **makespan 16**, worse than the greedy rule's 13. Offloading the
bottleneck is not automatically good, and a solver that reassigns on principle rather
than on measurement will lose.

The move that wins is to keep both first operations on machine
0 but reverse them: operation 2 from 0 to 5, operation 0 from 5 to 9. Operation 3 then
runs on machine 1 from 5 to 9, and operation 1 on machine 1 from 9 to 12.
**Makespan 12**, against the greedy rule's 13 — and 12 is optimal for this instance. It
was found by reversing two operations on one machine, with no reassignment at all.

Both halves are in that. Reassignment is the move the bottleneck demands at scale, but
it is not free and it is not always right; the machine-order reversal is what makes a
rebalanced assignment pay. At 240 operations with two hot machines the two together are
worth about 8%, and either one alone is worth much less.

## Tracks

Each track is a separate Apex competition with its own leaderboard.

| track | jobs x ops | machines | eligibility | hot machines |
|---|---|---|---|---|
| `bottleneck-15x8` | 15 x 8 | 8 | 2 per operation | 2. The warm-up tier: tight eligibility and extreme contention on two machines. |
| `bottleneck-15x10` | 15 x 10 | 10 | 3 per operation | 3. More choice per operation is not a relief — it gives the greedy rule more ways to overload the hot three, across a wider shop. |
| `bottleneck-24x10` | 24 x 10 | 10 | 2 per operation | 2. The hard tier: 240 operations, the tightest eligibility, and enough jobs that an early greedy mistake is paid many stages later. |

Two other instance families were built and dropped, and the reasons are worth knowing
before you assume a method transfers:

* a **classical job shop** family (every job visits every machine once, one eligible
  machine per operation) was dropped because its headroom was not real. A reference
  local search beat the baseline by 4%, but best-of-120 randomised dispatching beat the
  local search outright. Headroom you can buy with restarts is a compute auction, not a
  research problem.
* a **staged flow shop** family (machines grouped into stages, every job walking them in
  order) was dropped because the baseline was already within 2% of everything we could
  find. Making a stage narrower to create a bottleneck made it *worse*: the narrow stage
  dominates the makespan and there is nothing left to decide.

## Where the room is

The shipped baseline is earliest-completion dispatching under three priority rules,
best of three. The reference solver — workload rebalancing, then critical-path local
search with block reversals and reassignments, then iterated restarts — beats it by
7.8-8.6% depending on the track.

That gap is structural, and the measurement is explicit about it. Re-running dispatching
with randomised tie-breaks, which is the obvious way to spend more compute on the same
algorithm, does not close it:

| track | gap vs baseline | vs best-of-3 randomised dispatch | vs best-of-9 | vs best-of-120 |
|---|---|---|---|---|
| `bottleneck-15x8` | 9.0% | 13.9% | 9.9% | 6.7% |
| `bottleneck-15x10` | 6.9% | 9.0% | 6.3% | 3.9% |
| `bottleneck-24x10` | 8.3% | 12.0% | 8.3% | 6.9% |

At three and nine times the baseline's budget the gap does not shrink at all — randomised
dispatching is *worse* than the shipped best-of-three-rules baseline, which is why those
columns read higher. Even at 120 times it keeps most of its size. Spend your effort on
the moves, not on the restarts.

## Provenance

**Job shop scheduling** with a makespan objective is classical. The complexity result
usually cited is M. R. Garey, D. S. Johnson and R. Sethi, *"The Complexity of Flowshop
and Jobshop Scheduling"*, Mathematics of Operations Research 1(2), 1976.

The **flexible** variant — operations with machine-dependent processing times over an
eligible subset of machines — follows the standard FJSP formulation introduced in Paolo
Brandimarte, *"Routing and scheduling in a flexible job shop by tabu search"*, Annals of
Operations Research 41, 1993. The critical-block reversal move used by the reference
solver is the classical N1 neighbourhood from the job-shop local search literature
(Van Laarhoven, Aarts & Lenstra 1992; Nowicki & Smutnicki 1996); it is a reference point
for the design here and is **not** itself shipped to miners.

Job shop scheduling also appears as a challenge in The Innovation Game
(tig-foundation/tig-monorepo, MIT licensed). This competition implements the **standard
flexible formulation** with its own instance generator and its own relative scoring; it
is **not** a faithful reproduction of TIG's instances or of TIG's scoring, and should
not be read as one.
