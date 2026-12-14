# Competition Onboarding Manifest: `quadratic_knapsack`

## 1. Goal statement & alignment plan

**What a winning solution should be:** a subset-selection heuristic that reasons about
*interaction structure* — that can see which items are worth carrying because of what they
pay alongside other items, not merely what they are worth alone. A winner should be the kind
of method you would reach for on any quadratic selection problem (portfolio construction,
feature selection with redundancy, facility siting), not a constant tuned to one instance
family.

**Checks derived from it:**

1. A winner's margin should hold across all three density strata, not come from one.
2. A winner should beat the shipped reference, which already uses a crude interaction
   estimate — so beating it requires reasoning the reference does not do.
3. Per-task ratios should be broadly distributed, not one spiked task carrying the mean.

**Secondary diagnostics, tracked and not ranked on:** per-stratum mean ratio, the spread of
per-task ratios, and the fraction of tasks where the submission ties the reference exactly
(a cluster at exactly 1.000 suggests the reference algorithm was reimplemented rather than
improved on).

## 2. Deliverables

| Item | Where |
|---|---|
| `spec.yaml` | repo root, `apex.competition.v1`, kind `solo`, `process_type: cpu` |
| Player image | `player/` — gym_v1 server, submission at `/app/submission.py` |
| Referee image | `referee/` — instance generation, feasibility, scoring |
| `input_schema` | `input.schema.json`, fixture at `fixtures/input.json` (200 tasks) |
| Baseline submission | `player/submission.py` — scores 0.9274, > 0 as required |
| Adversarial set | `tests/adversarial/` — all must score 0 |
| Round generator | none; the platform-injected per-round seed is sufficient (see §4) |
| Layer-2 screen | none; the Layer-1 AST screener plus the sandbox is enough (see §5) |

## 3. Ops parameters

| Parameter | Proposed | Reason |
|---|---|---|
| `round_length_in_days` | 1 | CPU-cheap evaluation; fast turnaround keeps the field iterating |
| `submission_reveal_days` | 1 | Production default. The solution carries no IP worth protecting — these are published heuristics |
| `baseline_raw_score` | 0.0 | The first scoring submission becomes the de facto floor. Nothing here is worthless-but-valid, so no defensible non-zero floor exists |
| `lower_is_better` | false | Score is mean ratio to the reference; higher is better |
| `evaluate.timeout_s` | 900 | Worst case is miner-chosen: 200 tasks × 2000 ms deadline = 400 s if every call stalls, plus startup. Sits at ~45% of budget |
| `referee.timeout_s` | 1200 | Covers the same 400 s worst case plus instance generation, scoring and 200 record writes, with margin for a throttled host |
| `submission_fee` | ≈$1 | Platform default |

**Timeout arithmetic:** measured end-to-end referee time on 2 cores is 0.2 s for 200 tasks
with a fast submission; the binding term is entirely the per-call deadline, not our work.

## 4. Round variation & evaluation sizing

**Sizing:** 200 tasks per evaluation, inside the guide's 100–400 band for CPU. Measured
across the fixture, the baseline scores 0.9274 and a stronger reference 1.0000 — a 7.8% gap
against a 1% takeover threshold, so the signal is roughly eight times the decision boundary.

**Difficulty is stationary, conditions rotate.** The three strata (sparse 0.10, mid 0.35,
dense 0.70 interaction density) are held at fixed proportions — 80/70/50 of 200 — every
round. What rotates is the instance draw within each stratum, derived from the
platform-injected `SEED`. No round generator is needed because the conditions themselves are
fixed in the spec and only the draws move.

**Axes deliberately held back from launch rounds:** capacity ratios above 0.5, item counts
above 150, and asymmetric interaction matrices. These are the unseen regions that will later
reveal whether a leader generalised or fitted.

**One thing the maintainer should know:** an earlier design of this competition used
interaction density 0.75 as the *hard* tier. That is backwards. At high density nearly every
pair pays a bonus, total value is dominated by item count, and the problem collapses toward
"pick the most items" — which greedy already solves. Sparse interactions are the hard case,
because value concentrates in clusters a density heuristic cannot see. The strata above are
ordered accordingly.

## 5. Threat-model questionnaire

**Attack the referee instead of the task.** Every player response is normalised through a
single boundary function that validates type, dtype kind, dimensionality, finiteness,
integrality, duplication and range, and returns a *reason string* rather than raising.
`dtype.kind in "biuf"` is used rather than `issubdtype(..., np.number)` — `timedelta64`
subclasses `signedinteger` and passes the latter, then raises on `floor`. Range is checked
*before* `astype`, because a `uint64` near its maximum wraps silently into a valid index.

**Fail profitably.** Every failure path resolves to ratio 0.0 for that task: player fault,
transport exception, malformed response, infeasible selection. A submission that raises, that
stalls to the deadline, or that returns nothing scores exactly 0.0 — verified in
`tests/adversarial/`. An earlier revision let a raising submission propagate out of
`play_game`, which would have been a referee failure charged to us rather than to the
submission; that is closed.

**Exploit the aggregation.** All 200 tasks are required and a rejected task contributes 0.0
rather than dropping out of the denominator, so banking easy tasks and failing hard ones
strictly loses. Per-task ratio is clamped at 5.0 so no single task can carry the mean. The
denominator is the reference objective, which is bounded below by construction.

**Reach the answer without solving.** The submission runs in a separate sandbox from the
referee and never sees the interaction matrix except as the observation it was handed for
that task. There is no ground truth in the player sandbox: the reference solution is computed
referee-side and never transmitted. The per-task record carries conditions (`n`, `density`,
`capacity_ratio`) and never the seed or anything that narrows a future round's draws.

**Degenerate solutions.** Empty, constant, all-items, random-stride, malformed, NaN,
duplicate-index, out-of-range and raising submissions all score 0.0000 against a baseline of
0.9274. The one partial case is a random-stride selection at 0.1933 — that is a genuine if
poor attempt, not a degenerate exploit, and it sits far below the baseline.

**Layer-2 screen: not needed.** `artifact_type: code` is used because the solution space is
algorithmic rather than a model artifact, but the attack surface is bounded by the sandbox
(no egress, 2 CPU, 2 GiB, 900 s) plus the Layer-1 AST screener with `socket` and `subprocess`
added to the forbidden modules. There is nothing in the player sandbox worth reaching.

## 6. GPU justification

Not applicable — `process_type: cpu`, `gpu_count: 0`.

## 7. What happens next

Blocking before onboarding: **image digests are placeholders.** They fill in after the first
tagged release builds and pushes both images via `.github/workflows/release.yml`, which also
produces the cosign signature the platform verifies. `apex-dev screen` reports this and will
pass once the digests are real.
