# Maximum satisfiability

Given a random 3-CNF Boolean formula, assign every variable true or false so that as
many clauses as possible are satisfied.

A clause is three literals, and it is satisfied when at least one of them is true.
Nothing about the encoding is hard — the entire difficulty is search, and it peaks
sharply at a clause-to-variable ratio around 4.26, where formulas stop being easily
satisfiable but are not yet obviously over-constrained.

## The objective

Your raw objective is the number of satisfied clauses, **measured above the
random-assignment floor**:

```
score = (clauses your assignment satisfies) - 7m/8
```

where `m` is the clause count. Higher is better.

The shift is not cosmetic and you should understand it before you read your results. A
uniformly random assignment satisfies 7/8 of a 3-CNF formula in expectation, so without
the shift every solver on earth reports a number between `0.875m` and `m`, and Apex's
relative-quality metric — `(mine - baseline) / |baseline|` — would compress the entire
competitive range into about one percent. The shift is affine: it reorders nothing,
more satisfied clauses still scores higher, and `satisfied = score + 7m/8` recovers the
raw count, which the dashboard shows alongside it via `describe_instance`.

Your leaderboard score is the mean, over the round's instances, of your improvement
over the shipped baseline on that instance.

## Submission format

A Python file defining `solve(instance)`.

`instance` carries:

| field | meaning |
|---|---|
| `instance.clause_vars` | `(m, 3)` int64 — the variable index of each literal |
| `instance.clause_signs` | `(m, 3)` bool — `True` where that literal is positive |
| `instance.num_vars` | `n`, the number of variables |
| `instance.num_clauses` | `m`, the number of clauses |

Clause `c` is satisfied by assignment `x` when
`x[clause_vars[c, j]] == clause_signs[c, j]` for any `j`.

Return a **length-`n` boolean or 0/1 array**: one truth value per variable.

Rules enforced by `verify`, each of which rejects the submission outright:

* exactly `n` entries — a short or long vector is malformed, not merely bad, because a
  formula over `n` variables needs `n` truth values;
* 1-D;
* boolean, or numeric with every entry in `{0, 1}`;
* no NaN, no infinity, no strings, no nested sequences.

A rejected instance scores as infeasible, which costs more than a mediocre feasible
answer. The verifier never raises — it returns the reason — so check your own output
shape before you spend the submission fee.

## Worked example

```python
import numpy as np
from competition.maximum_satisfiability.challenge import MaximumSatisfiability
from competition.openkit.rng import instance_seed

challenge = MaximumSatisfiability()
track = challenge.tracks[0]                      # critical-n600-r4.26
instance = challenge.generate_instance(instance_seed(1, track.name, 0), track)

instance.num_vars, instance.num_clauses          # 600, 2556
challenge.random_floor(instance)                 # 2236.5  = 7m/8

all_true = np.ones(instance.num_vars, dtype=bool)
challenge.verify(instance, all_true)             # Verdict(feasible=True, reason='')
challenge.score(instance, all_true)              # -9.5  → 2227 clauses, below guessing

baseline = challenge.baseline(instance)          # Jeroslow-Wang greedy
challenge.score(instance, baseline)              # 286.5 → 2523 of 2556 clauses
```

So `286.5` is the number to beat on that instance. The reference solver that proves
the competition has headroom reaches `318.5` on it — 2555 of 2556 clauses, an 11%
improvement in the shifted objective and comfortably clear of Apex's 1% threshold.

Note what the all-true assignment shows: a degenerate answer is *feasible* and scores
below zero. Feasibility is cheap here; the score is the whole contest.

## Tracks

Three separate leaderboards, and deliberately three different problems rather than one
problem at three sizes. They sit either side of the random 3-SAT phase transition and
reward different algorithms, so a solver tuned for one will not top another.

| Track | Variables | Ratio | Character |
|---|---|---|---|
| `critical-n600-r4.26` | 600 | 4.26 | At the phase transition. Borderline satisfiable, and where search cost peaks. The flagship tier, and the one the audit measures. |
| `sparse-n1200-r3.00` | 1200 | 3.00 | Under-constrained and comfortably satisfiable despite being the largest formula. The work is finding a satisfying assignment at all, and propagation pays. |
| `overconstrained-n800-r5.20` | 800 | 5.20 | Past the threshold and unsatisfiable with high probability. No assignment satisfies everything, so this is Max-SAT proper and the contest is over the last few percent of clauses. |

## Instances

Standard uniform random 3-CNF: `m = round(ratio * n)` clauses, each drawing three
*distinct* variables uniformly and each literal's polarity by a fair coin. Variables
and polarities come from separate sub-seeds, so changing how polarities are drawn does
not also move the variables of every historical instance.

Everything derives from `(master_seed, track, nonce)` through `openkit.rng`. The same
seed rebuilds the same formula on any machine, which is why the validator can re-score
the reigning submission every round without the board reshuffling on its own.

## The baseline you are beating

**Jeroslow-Wang greedy**, the textbook approximation — not a straw man. Clauses are
weighted `2^-len`, the best-scoring literal over the *remaining* clauses is fixed true,
satisfied clauses are dropped, and the opposite literal is struck from the clauses that
survive. That shrinking step is what separates it from counting literals once: short
clauses become urgent as the assignment fills in, exactly as in a DPLL branching
heuristic. It is deterministic and it beats a random assignment comfortably.

`baseline.py` is a submittable copy of it. Read it before you replace it.

What it cannot do is revisit a decision — it fixes every variable once, and the clauses
it sacrifices early stay sacrificed. That is the headroom.

## Where to start

1. Local search from the greedy assignment: WalkSAT, GSAT, or a tabu walk. This is the
   obvious first move and it works, because repairing greedy's early mistakes is
   exactly what greedy cannot do.
2. On `overconstrained-n800-r5.20`, remember there is no satisfying assignment: a plain
   walk drifts away from the good region and never comes back. Keep the incumbent and
   restart from it, which turns the walk into an optimiser.
3. On `sparse-n1200-r3.00`, unit propagation and clause learning pay, because the
   formula really is satisfiable.

Whatever you write must finish inside the per-instance wall clock printed on the
competition page. An answer that arrives late scores the same as no answer at all.

## Provenance

The problem is classic Boolean satisfiability / **maximum satisfiability**. The shipped
baseline follows the Jeroslow-Wang branching heuristic and Johnson's 1974 greedy
approximation for Max-SAT; the reference solver used to prove headroom follows
**WalkSAT** (Selman, Kautz & Cohen, 1994).

Max-SAT is featured as **challenge c001 on The Innovation Game**
(`tig-foundation/tig-monorepo`, MIT licensed).

What is implemented here is the **standard formulation** — uniform random 3-CNF at a
controlled clause-to-variable ratio, scored by satisfied clauses — written from the
published problem statement. The instance generator and the floor-shifted scoring are
ours. **This is not a faithful reproduction of TIG's scoring**, and a solver tuned here
will not transfer to TIG's leaderboard unchanged.
