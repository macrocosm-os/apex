# Competition Onboarding Manifest: `graph_coloring_leighton`

All numbers in this file were measured on the shipped 200-task fixture
(`fixtures/input.json`, seed 12345) with `tests/run_local.py`. Nothing here is estimated.

| Quantity | Value |
|---|---|
| Baseline (`player/submission.py`) raw_score | **0.9418** |
| Stronger solver (`tests/stronger_solver.py`) raw_score | **1.1071** |
| **Headroom (stronger - baseline)** | **+0.1653** (+17.6% of baseline) |
| Tasks per evaluation | 200 |
| Best non-degenerate adversarial | `maximal (n colours)` at 0.0790 - a valid colouring that opens a fresh colour per vertex |
| Everything else in `tests/adversarial/` | 0.0000, no referee crash |

## 1. Goal statement & alignment plan

**What a winning solution should be:** a colouring method that reasons about the embedded cliques rather than treating the graph as an undifferentiated edge list. DSATUR is badly misled here: the local density keeps giving it reasons to open a new colour. A winner should close most of that gap, and the last few colours - which the clique structure makes genuinely hard - are where the board will be decided over time.

**Checks derived from it:**

1. A winner's margin should hold across all three strata, not come from the sparse one alone.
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
| Baseline submission | `player/submission.py` - largest-degree-first greedy colouring, scores 0.9418 |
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
generation, the reference solver, scoring and the record writes - is **44.9 s** on two
contended cores. The binding term is entirely the per-call deadline, not our work.

## 4. Round variation & evaluation sizing

**Sizing:** 200 tasks per evaluation, inside the 100-400 band for CPU work. The gap being
measured is +17.6% of the baseline against a 1% takeover threshold, so the signal is
roughly seventeen times the decision boundary.

**Difficulty is stationary, conditions rotate.** Three strata are held at fixed proportions - 70 tasks at k=25 with 250 cliques, 70 at k=20 with 400 cliques, 60 at k=25 with 500 cliques capped at size 20 - with n varying inside each stratum over a five-value band. What rotates between rounds is the
instance draw inside each stratum, derived from the platform-injected `SEED` through a
BLAKE2b task RNG. No round generator is needed because the conditions are fixed in the
fixture and only the draws move.

**Axes deliberately held back from launch rounds:** clique counts below 200 and above 550, n above 480, and k above 30. These are the unseen regions that will later reveal whether a leader generalised or fitted.

**What the maintainer should know before changing the conditions:**

**The clique count is a cliff, not a dial.** Measured on this generator at seed 777, n=450, k=25: at 250 cliques DSATUR finds 35 and tabu search 31-33; at 400 cliques DSATUR finds 45 and tabu 25-42; at 600 cliques DSATUR finds 57 and tabu reaches the planted 25 in a third of a second; at 800 and above, the same. Past roughly 500 cliques at k=25 the graph is dense enough that the planted colouring is trivially recoverable and the board collapses to a tie at k. The shipped strata sit below that edge on purpose. Anyone widening the clique range upward should re-measure headroom before shipping it.

## 5. Threat-model questionnaire

**Attack the referee instead of the task.** Every player response goes through a single
boundary function (`normalise_colouring`) that validates type, dtype kind, dimensionality, shape,
finiteness, integrality and range, and returns a *reason string* rather than raising.
`dtype.kind in "biuf"` is used rather than `issubdtype(..., np.number)` - `timedelta64`
subclasses `signedinteger`, passes the latter, and then raises on `np.floor`. Range is
checked *before* `astype`, because a `uint64` near its maximum wraps silently into a
plausible value. Both are exercised in the adversarial set and both score 0.0000.

**A referee crash this port actually found.** This generator is where it surfaced. Building colour classes as `repeat(arange(k), ceil(n/k))[:n]` - copied from the legacy challenge, where n was always divisible by k - empties the last class when it is not, and `rng.choice(by_class[c])` then raised `ValueError: a cannot be empty unless no samples are taken` out of `play_game` on **every task of every submission, including the shipped baseline**. That is a referee failure charged to the designer, not to the submission. It is now `arange(n) % k`, balanced by construction, and the full adversarial set runs clean.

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

**Degenerate solutions.** Empty, constant-scalar, all-one-colour, random-label, malformed-type, NaN, wrong-length, negative-label, out-of-range, uint64-overflow, timedelta64, string-label and raising submissions all score 0.0000 against a baseline of 0.9418. The one partial case is `maximal (n colours)` at 0.0790 - a proper colouring, correctly scored rather than rejected, twelve times below the baseline.

**Known weaknesses - read this part.**

* **This is the most fragile of the three colouring boards.** Its headroom depends on sitting
  in a narrow band of clique density (see §4). It is shipped inside that band and measured
  there, but a condition change that looks innocuous can take the headroom to zero.
* **There is a ceiling and it is the planted k.** At the shipped conditions the stronger
  solver is at 1.1071 and the ceiling is around 1.4, so there is room - but it is bounded.
* **Instance generation is the slowest in this repo** (the clique loop is a Python loop):
  44.9 s of referee-side work over the 200-task fixture, against 11 s for the other two
  colouring boards. Still an eighth of the referee budget, but it is the one place where a
  larger fixture would start to matter.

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
