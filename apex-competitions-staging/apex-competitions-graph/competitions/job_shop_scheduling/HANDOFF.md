# Competition Onboarding Manifest: `job_shop_scheduling`

All numbers in this file were measured on the shipped 200-task fixture
(`fixtures/input.json`, seed 12345) with `tests/run_local.py`. Nothing here is estimated.

| Quantity | Value |
|---|---|
| Baseline (`player/submission.py`) raw_score | **1.0000** |
| Stronger solver (`tests/stronger_solver.py`) raw_score | **1.0593** |
| **Headroom (stronger - baseline)** | **+0.0593** (+5.93% of baseline) |
| Tasks per evaluation | 200 |
| Best non-degenerate adversarial | none - every adversarial submission scores exactly 0.0000. An invalid schedule is invalid, so unlike the Max-Cut boards there is no 'genuine but poor' middle ground to report |
| Everything else in `tests/adversarial/` | 0.0000, no referee crash |

## 1. Goal statement & alignment plan

**What a winning solution should be:** a solver that keeps the schedule as an object it can repair, rather than building it once and living with it. The two moves that matter - reversing a critical machine arc, and moving an operation off a bottleneck onto a slower free machine - are both unavailable to a forward dispatcher by construction. A winner should be recognisably a job-shop metaheuristic, not a better priority rule.

**Checks derived from it:**

1. A winner's margin should hold across all three strata (tight 24x10, wide 20x10, short 26x8).
2. A winner should beat best-of-three dispatching, which is what the reference already is.
3. Per-task ratios should be broadly distributed, not one spiked task carrying the mean.

**Secondary diagnostics, tracked and not ranked on:** per-stratum mean ratio, the spread of
per-task ratios, and the fraction of tasks where the submission ties the reference exactly (a
cluster at exactly 1.000 suggests the reference algorithm was reimplemented rather than
improved on).

## 2. Deliverables

| Item | Where |
|---|---|
| `spec.yaml` | `apex.competition.v1`, kind `solo`, `process_type: cpu` |
| Player image | `player/` - gym_v1 server, submission at `/app/submission.py` |
| Referee image | `referee/` - instance generation, reference solver, scoring |
| `input_schema` | `input.schema.json`, fixture at `fixtures/input.json` (200 tasks) |
| Baseline submission | `player/submission.py` - earliest-completion dispatching under a single priority rule (MWKR), scores 1.0000 |
| Adversarial set | `tests/adversarial/README.md` + the `SUBMISSIONS` table in `tests/run_local.py` |
| Stronger solver | `tests/stronger_solver.py` - not in either image, used only to measure headroom |
| Round generator | none; the platform-injected per-round seed is sufficient (see §4) |
| Layer-2 screen | none; the Layer-1 AST screener plus the sandbox is enough (see §5) |

## 3. Ops parameters

| Parameter | Proposed | Reason |
|---|---|---|
| `round_length_in_days` | 1 | CPU-cheap evaluation; fast turnaround keeps the field iterating |
| `submission_reveal_days` | 1 | Production default. These are published heuristics; there is no IP here worth protecting |
| `baseline_raw_score` | 0.0 | The first scoring submission becomes the de facto floor. Nothing here is worthless-but-valid, so no defensible non-zero floor exists |
| `lower_is_better` | false | A shorter makespan is better on the raw objective, so the score is inverted inside the referee: a task scores `reference makespan / submitted makespan`. The exported metric is higher-is-better |
| `evaluate.timeout_s` | 2400 | Worst case is miner-chosen: 200 tasks x 8000 ms deadline = 1600 s if every call stalls, plus startup. Sits at 67% of budget |
| `referee.timeout_s` | 3000 | Covers the same 1600 s worst case plus instance generation, the reference solver and 200 record writes, with margin for a throttled host |
| `submission_fee` | platform default | No reason to deviate |

**Timeout arithmetic:** measured referee-side work over the whole fixture - instance
generation, the reference solver, scoring and the record writes - is **26.8 s** on two
contended cores. The binding term is entirely the per-call deadline, not our work.

## 4. Round variation & evaluation sizing

**Sizing:** 200 tasks per evaluation, inside the 100-400 band for CPU work. The gap being
measured is +5.93% of the baseline against a 1% takeover threshold, so the signal is
roughly six times the decision boundary.

**Difficulty is stationary, conditions rotate.** Three strata are held at fixed proportions - 70 tasks at 22-26 jobs x 10 ops on 10 machines with flexibility 2 and 2 hot machines, 70 at 18-22 jobs x 10 ops with flexibility 3 and 3 hot machines, 60 at 24-28 jobs x 8 ops with flexibility 2 - with the job count varying inside each stratum over a five-value band. The largest family (24x10, flexibility 2) is the basis, as briefed, and the fixture varies size around it. What rotates between rounds is the
instance draw inside each stratum, derived from the platform-injected `SEED` through a
BLAKE2b task RNG. No round generator is needed because the conditions are fixed in the
fixture and only the draws move.

**Axes deliberately held back from launch rounds:** flexibility above 3, more than 10 machines, operations-per-job above 10, shops with no bottleneck at all, and release dates or due dates. These are the unseen regions that will later reveal whether a leader generalised or fitted.

**What the maintainer should know before changing the conditions:**

The bottleneck is the whole mechanism. The hot machines are drawn both fastest and most widely eligible, so earliest-completion dispatching piles work onto them and the makespan becomes their load. Remove the bottleneck - raise `flexibility` toward `num_machines`, or set `bottleneck_machines` to 0 - and the instances become easy flexible job shops where every reasonable method lands in the same place. The 5.93% measured here is what critical-path local search buys *against that specific structure*.

## 5. Threat-model questionnaire

**Attack the referee instead of the task.** Every player response goes through a single
boundary function (`normalise_schedule`) that validates type, dtype kind, dimensionality, shape,
finiteness, integrality and range, and returns a *reason string* rather than raising.
`dtype.kind in "biuf"` is used rather than `issubdtype(..., np.number)` - `timedelta64`
subclasses `signedinteger`, passes the latter, and then raises on `np.floor`. Range is
checked *before* `astype`, because a `uint64` near its maximum wraps silently into a
plausible value. Both are exercised in the adversarial set and both score 0.0000.

**A referee crash this port actually found.** None in this competition's generator. A sibling in this port (`graph_coloring_leighton`) raised out of `play_game` on every task because of an unbalanced class construction. Here the analogous hazard - an operation with no eligible machine, which would make the instance infeasible and the whole task meaningless - is handled explicitly in `build_instance` rather than assumed away.

**Fail profitably.** Every failure path resolves to ratio 0.0 for that task: player fault,
transport exception, malformed response, an ineligible machine, a precedence violation, two operations at once on one machine, a negative or absurd start time. The player call is wrapped in
`except PlayerError` *and* a broad `except Exception`, so a submission that raises, stalls to
the deadline, resets the connection or returns a body that will not decode scores exactly
0.0 rather than taking the referee down with it. A referee failure would be charged to this
competition rather than to the submission, which would make crashing the scorer pay better
than answering badly.

**Exploit the aggregation.** All 200 tasks are required and a rejected task contributes 0.0
rather than dropping out of the denominator, so banking easy tasks and failing hard ones
strictly loses. Per-task ratio is clamped at 5.0 so no single task can carry the mean.
Nothing in `raw_score` is measured in wall-clock time: the per-task deadline decides only
whether an answer counted, never what it was worth, so a throttled host cannot move a score.

**Reach the answer without solving.** The submission runs in a separate sandbox from the
referee and sees only the observation it was handed, built field by field in
`observation_for` rather than by passing the instance object. The machine speeds that create the bottleneck are never transmitted - only the resulting duration matrix, which the solver needs. The reference schedule is computed referee-side and never leaves the sandbox. The per-task
record carries the task's conditions and never the seed, so nothing written out narrows a
future round's draws. Tasks carry conditions, not seeds, so a miner cannot precompute.

**Degenerate solutions.** Empty, constant-scalar, all-on-machine-0-at-t=0, random-schedule, malformed-type, NaN, wrong-shape, negative-start, machine-out-of-range, absurd-start-time, uint64-overflow, timedelta64 and raising submissions all score 0.0000 against a baseline of 1.0000. There is no partial case: a schedule is either valid or it is not, and a random one is not.

**Known weaknesses - read this part.**

* **The baseline ties the reference exactly: 1.0000 on all 200 tasks.** The reference is
  best-of-three dispatching (MWKR, SPT, LPT) and the shipped baseline is MWKR alone - and
  MWKR wins on every instance in this fixture, so 'best of three' is in practice 'MWKR'.
  That is honest but it means the board has a cliff at 1.0: everyone who submits the shipped
  baseline verbatim ties for the lead until someone implements local search. SPT and LPT are
  kept in the reference anyway because they cost nothing and the next condition change may
  make one of them bite.
* **The headroom figure is budget-dependent and bounded by the deadline more tightly than
  elsewhere.** 1.0593 is critical-path local search at 120 descent iterations and one
  restart per starting schedule, about 2.5 s per task against an 8,000 ms deadline. A probe
  at 300 iterations and 4 restarts took 5-7 s per instance and bought under half a percent,
  so the curve is flattening - but the per-task deadline here is twice any other board's and
  that is what makes 200 tasks cost 1,600 s in the worst case.
* **This competition is the most expensive to evaluate**: 26.8 s of referee-side work over
  the fixture, a 2,400 s evaluate budget and a 3,000 s referee budget, against 900/1,200 for
  the Max-Cut boards. If evaluation cost becomes a constraint, cutting the fixture to 150
  tasks is the cheapest lever and stays inside the 100-400 band.

**Layer-2 screen: not needed.** `artifact_type: code` is used because the solution space is
algorithmic rather than a model artifact, but the attack surface is bounded by the sandbox
(no egress, 2 CPU, 2 GiB, 2400 s) plus the Layer-1 AST screener with `socket` and
`subprocess` added to the forbidden modules. There is nothing in the player sandbox worth
reaching.

## 6. GPU justification

Not applicable - `process_type: cpu`, `gpu_count: 0`.

## 7. What happens next

Blocking before onboarding: **image digests are placeholders.** They fill in after the first
tagged release builds and pushes both images via `.github/workflows/release.yml`, which also
produces the cosign signature the platform verifies. `apex-dev screen --repo .` reports
exactly these two findings and nothing else today, and will pass once the digests are real.
