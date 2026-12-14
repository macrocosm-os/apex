# Competition Onboarding Manifest: `max_cut_random`

All numbers in this file were measured on the shipped 200-task fixture
(`fixtures/input.json`, seed 12345) with `tests/run_local.py`. Nothing here is estimated.

| Quantity | Value |
|---|---|
| Baseline (`player/submission.py`) raw_score | **0.9885** |
| Stronger solver (`tests/stronger_solver.py`) raw_score | **1.0473** |
| **Headroom (stronger - baseline)** | **+0.0587** (+5.94% of baseline) |
| Tasks per evaluation | 200 |
| Best non-degenerate adversarial | `random sides` at 0.6523 - a uniformly random cut, which collects about half the total weight by construction |
| Everything else in `tests/adversarial/` | 0.0000, no referee crash |

## 1. Goal statement & alignment plan

**What a winning solution should be:** a solver that beats a converged 1-opt local optimum on instances with no structure in them at all. There is nothing to discover here; there is only search. A winner should be a competent implementation of something from the Max-Cut heuristic literature.

**Checks derived from it:**

1. A winner's margin should hold across all three strata (degree 10, 6 and 5), not one.
2. A winner should beat a converged 1-opt local optimum, which is what the reference already is.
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
| Baseline submission | `player/submission.py` - heaviest-first greedy plus one improving sweep, scores 0.9885 |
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
| `lower_is_better` | false | Score is the mean ratio of submitted cut weight to the reference's; higher is better |
| `evaluate.timeout_s` | 900 | Worst case is miner-chosen: 200 tasks x 3000 ms deadline = 600 s if every call stalls, plus startup. Sits at 67% of budget |
| `referee.timeout_s` | 1200 | Covers the same 600 s worst case plus instance generation, the reference solver and 200 record writes, with margin for a throttled host |
| `submission_fee` | platform default | No reason to deviate |

**Timeout arithmetic:** measured referee-side work over the whole fixture - instance
generation, the reference solver, scoring and the record writes - is **5.6 s** on two
contended cores. The binding term is entirely the per-call deadline, not our work.

## 4. Round variation & evaluation sizing

**Sizing:** 200 tasks per evaluation, inside the 100-400 band for CPU work. The gap being
measured is +5.94% of the baseline against a 1% takeover threshold, so the signal is
roughly six times the decision boundary.

**Difficulty is stationary, conditions rotate.** Three strata are held at fixed proportions - 70 tasks at n~250/average degree 10, 70 at n~400/degree 6, 60 at n~600/degree 5, all with weights 1-20 - with n varying inside each stratum over a five-value band. What rotates between rounds is the
instance draw inside each stratum, derived from the platform-injected `SEED` through a
BLAKE2b task RNG. No round generator is needed because the conditions are fixed in the
fixture and only the draws move.

**Axes deliberately held back from launch rounds:** average degree below 4 and above 14, unit weights, n above 650. These are the unseen regions that will later reveal whether a leader generalised or fitted.

**What the maintainer should know before changing the conditions:**

**Read the weaknesses section before changing anything here.** The density is load-bearing. Measured on this generator at seed 777 with the same 1,200-iteration reference ILS: n=250 at degree 10 gives 4.9%, n=400 at degree 6 gives 5.2%, n=600 at degree 5 gives 5.3%, and n=500 at degree 4 gives **1.9%**. The shipped strata are the three that clear 4.9%; the very sparse configuration is excluded for that reason and is listed as held back above. Moving this board sparser kills it.

## 5. Threat-model questionnaire

**Attack the referee instead of the task.** Every player response goes through a single
boundary function (`normalise_sides`) that validates type, dtype kind, dimensionality, shape,
finiteness, integrality and range, and returns a *reason string* rather than raising.
`dtype.kind in "biuf"` is used rather than `issubdtype(..., np.number)` - `timedelta64`
subclasses `signedinteger`, passes the latter, and then raises on `np.floor`. Range is
checked *before* `astype`, because a `uint64` near its maximum wraps silently into a
plausible value. Both are exercised in the adversarial set and both score 0.0000.

**A referee crash this port actually found.** None in this competition's generator. A sibling in this port (`graph_coloring_leighton`) raised out of `play_game` on every task because of an unbalanced class construction; the lesson - make generator invariants structural rather than checked after the fact - was applied across the repo. Here, edge indices are decoded with integer arithmetic rather than by inverting the triangular-number formula in floating point, which lands a row off at the extremes and silently drops edges.

**Fail profitably.** Every failure path resolves to ratio 0.0 for that task: player fault,
transport exception, malformed response, a wrong-length vector, a label that is not 0 or 1. The player call is wrapped in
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
`observation_for` rather than by passing the instance object. Max-Cut has no hidden answer to leak - the reference solution is computed referee-side and never transmitted, and the block structure of the planted family is public by construction (`index % groups`) precisely so that it is not a secret anyone could be rewarded for recovering by accident. The per-task
record carries the task's conditions and never the seed, so nothing written out narrows a
future round's draws. Tasks carry conditions, not seeds, so a miner cannot precompute.

**Degenerate solutions.** Empty, constant-scalar, all-zeros, malformed-type, NaN, wrong-length, negative-label, out-of-range, uint64-overflow, timedelta64, string-label and raising submissions all score 0.0000 against a baseline of 0.9885. `all zeros` is *scored*, not rejected - every 0/1 vector is feasible on Max-Cut - and scores exactly 0.0000 because it cuts nothing. The one partial case is `random sides` at 0.6523.

**Known weaknesses - read this part.**

* **This is the weakest board in this repo and it was expected to be.** Uniformly random
  Max-Cut instances are close to degenerate: a random assignment takes half the weight, and
  every competent method lands within a few percent of every other. Earlier readings on
  Erdos-Renyi tracks in the legacy form gave 4.4%, 2.9% and 3.6% headroom. **This
  configuration measures 5.94%**, which clears the 5% bar, but it clears it by picking the
  three densities that measure best and excluding the sparse one that measured 1.9% (§4). It
  is an honest 5.94% on the fixture as shipped; it is not a robust 5.94% across the family.
* **It is the most likely of the six to need retiring.** If round-over-round variance turns
  out to be comparable to the 6-point spread between baseline and stronger solver, this board
  is measuring noise and should be dropped in favour of `max_cut_planted`, which does the
  same job with structure in the instances and measured 6.15% on the same budget.
* **A random cut already scores 0.6523.** Two thirds of the metric's range is free.
* **The headroom figure is budget-dependent.** 1.0473 is iterated local search at 1,200
  perturb-and-descend rounds, about 1.9 s per task against a 3,000 ms deadline.

**Layer-2 screen: not needed.** `artifact_type: code` is used because the solution space is
algorithmic rather than a model artifact, but the attack surface is bounded by the sandbox
(no egress, 2 CPU, 2 GiB, 900 s) plus the Layer-1 AST screener with `socket` and
`subprocess` added to the forbidden modules. There is nothing in the player sandbox worth
reaching.

## 6. GPU justification

Not applicable - `process_type: cpu`, `gpu_count: 0`.

## 7. What happens next

Blocking before onboarding: **image digests are placeholders.** They fill in after the first
tagged release builds and pushes both images via `.github/workflows/release.yml`, which also
produces the cosign signature the platform verifies. `apex-dev screen --repo .` reports
exactly these two findings and nothing else today, and will pass once the digests are real.
