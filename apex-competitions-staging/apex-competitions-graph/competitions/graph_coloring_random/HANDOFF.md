# Competition Onboarding Manifest: `graph_coloring_random`

All numbers in this file were measured on the shipped 200-task fixture
(`fixtures/input.json`, seed 12345) with `tests/run_local.py`. Nothing here is estimated.

| Quantity | Value |
|---|---|
| Baseline (`player/submission.py`) raw_score | **0.9298** |
| Stronger solver (`tests/stronger_solver.py`) raw_score | **1.2289** |
| **Headroom (stronger - baseline)** | **+0.2991** (+32.2% of baseline) |
| Tasks per evaluation | 200 |
| Best non-degenerate adversarial | `maximal (n colours)` at 0.1424 - a valid colouring that opens a fresh colour per vertex |
| Everything else in `tests/adversarial/` | 0.0000, no referee crash |

## 1. Goal statement & alignment plan

**What a winning solution should be:** a colouring method that searches, with no structure to lean on. There is no planted colouring in G(n, p) and nobody knows the chromatic number of any particular draw, so this board rewards search quality and search quality alone. A winner here is a winner on the DSJC instances, which is the most transferable result in this repo.

**Checks derived from it:**

1. A winner's margin should hold across all three densities (p=0.40, 0.50, 0.60), not come from one.
2. A winner should beat DSATUR by more than a reordering can.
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
| Baseline submission | `player/submission.py` - largest-degree-first greedy colouring, scores 0.9298 |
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
| `lower_is_better` | false | Fewer colours is better on the raw objective, so the score is inverted inside the referee: a task scores `reference colours / submitted colours`. The exported metric is higher-is-better |
| `evaluate.timeout_s` | 1200 | Worst case is miner-chosen: 200 tasks x 4000 ms deadline = 800 s if every call stalls, plus startup. Sits at 67% of budget |
| `referee.timeout_s` | 1800 | Covers the same 800 s worst case plus instance generation, the reference solver and 200 record writes, with margin for a throttled host |
| `submission_fee` | platform default | No reason to deviate |

**Timeout arithmetic:** measured referee-side work over the whole fixture - instance
generation, the reference solver, scoring and the record writes - is **11.3 s** on two
contended cores. The binding term is entirely the per-call deadline, not our work.

## 4. Round variation & evaluation sizing

**Sizing:** 200 tasks per evaluation, inside the 100-400 band for CPU work. The gap being
measured is +32.2% of the baseline against a 1% takeover threshold, so the signal is
roughly thirty times the decision boundary.

**Difficulty is stationary, conditions rotate.** Three strata are held at fixed proportions - 70 tasks at p=0.40, 70 at p=0.50, 60 at p=0.60 - with n varying inside each stratum over a five-value band. What rotates between rounds is the
instance draw inside each stratum, derived from the platform-injected `SEED` through a
BLAKE2b task RNG. No round generator is needed because the conditions are fixed in the
fixture and only the draws move.

**Axes deliberately held back from launch rounds:** n above 380, p below 0.35 and above 0.65, and non-uniform edge probabilities. These are the unseen regions that will later reveal whether a leader generalised or fitted.

**What the maintainer should know before changing the conditions:**

This is the **best-conditioned board of the three colouring competitions** and the one to keep if any are dropped. It has no planted answer, so it has no ceiling: measured at seed 777 on n=300, p=0.50, the reference finds 44 colours, a 20,000-iteration tabu search 36, and a 1,000,000-iteration one 34. More budget keeps buying colours, which is exactly the property a long-lived leaderboard needs. The sparse end is the one to avoid - below about p=0.3 the instances get easy enough that everyone ties.

## 5. Threat-model questionnaire

**Attack the referee instead of the task.** Every player response goes through a single
boundary function (`normalise_colouring`) that validates type, dtype kind, dimensionality, shape,
finiteness, integrality and range, and returns a *reason string* rather than raising.
`dtype.kind in "biuf"` is used rather than `issubdtype(..., np.number)` - `timedelta64`
subclasses `signedinteger`, passes the latter, and then raises on `np.floor`. Range is
checked *before* `astype`, because a `uint64` near its maximum wraps silently into a
plausible value. Both are exercised in the adversarial set and both score 0.0000.

**A referee crash this port actually found.** A sibling generator in this port (`graph_coloring_leighton`) raised out of `play_game` on every task because `repeat(arange(k), ceil(n/k))[:n]` empties a colour class when k does not divide n. This board's G(n, p) generator never had that bug - it plants nothing - but the fix was applied across the family and the whole adversarial set was re-run clean afterwards.

**Fail profitably.** Every failure path resolves to ratio 0.0 for that task: player fault,
transport exception, malformed response, a monochromatic edge, a wrong-length vector, a label outside [0, n]. The player call is wrapped in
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
`observation_for` rather than by passing the instance object. The planted colour count is kept in the instance dict and is deliberately NOT placed in the observation - a miner who knew k would know when to stop searching, which is most of the problem. The per-task
record carries the task's conditions and never the seed, so nothing written out narrows a
future round's draws. Tasks carry conditions, not seeds, so a miner cannot precompute.

**Degenerate solutions.** Empty, constant-scalar, all-one-colour, random-label, malformed-type, NaN, wrong-length, negative-label, out-of-range, uint64-overflow, timedelta64, string-label and raising submissions all score 0.0000 against a baseline of 0.9298. The one partial case is `maximal (n colours)` at 0.1424 - a proper colouring, correctly scored rather than rejected, six and a half times below the baseline.

**Known weaknesses - read this part.**

* **The headroom figure is budget-dependent and is a lower bound.** 1.2289 is TabuCol at
  60,000 total iterations, about 1.7 s per task against a 4,000 ms deadline. A single probe at
  1,000,000 iterations took 6.7 s and found two more colours, so the deadline, not the
  algorithm, is what currently bounds this board.
* **Because the deadline binds, this board partly measures implementation speed.** That is a
  real property of a timed heuristic contest and not a defect, but it should be stated: a
  faster inner loop converts directly into score here in a way it does not on
  `job_shop_scheduling`, where the gap is structural.
* **The reference will be reimplemented.** DSATUR is in every textbook, and a submission that
  merely reproduces it scores 1.0000.

**Layer-2 screen: not needed.** `artifact_type: code` is used because the solution space is
algorithmic rather than a model artifact, but the attack surface is bounded by the sandbox
(no egress, 2 CPU, 2 GiB, 1200 s) plus the Layer-1 AST screener with `socket` and
`subprocess` added to the forbidden modules. There is nothing in the player sandbox worth
reaching.

## 6. GPU justification

Not applicable - `process_type: cpu`, `gpu_count: 0`.

## 7. What happens next

Blocking before onboarding: **image digests are placeholders.** They fill in after the first
tagged release builds and pushes both images via `.github/workflows/release.yml`, which also
produces the cosign signature the platform verifies. `apex-dev screen --repo .` reports
exactly these two findings and nothing else today, and will pass once the digests are real.
