# Competition Onboarding Manifest: `sparse_regression_wide`

Ported from the legacy openkit `sparse_regression` challenge, track `wide-p400-k12`.

## 1. Goal statement & alignment plan

**What a winning solution should be:** a screening method that controls false positives
when there are far more features than rows, and that judges a candidate set by estimated
out-of-sample risk rather than by training fit. With 400 features and about 120 rows the
enemy is the column that happens to track the noise, and a winner should be a method you
would reach for on any p-greater-than-n problem.

**Checks derived from it:**

1. A winner's margin should hold across all three strata (screen / wider / faint), not
   come from one.
2. A winner should beat forward stepwise selection, which is the shipped reference. Beating
   it requires reconsidering early picks, which forward stepwise structurally cannot do.
3. Per-task ratios should be broadly distributed; a cluster at exactly 1.000 means the
   reference algorithm was reimplemented rather than improved on.

**Secondary diagnostics, tracked and not ranked on:** per-stratum mean ratio, the spread of
per-task ratios, and how many selected features lie outside the true support.

## 2. Deliverables

| Item | Where |
|---|---|
| `spec.yaml` | `apex.competition.v1`, kind `solo`, `process_type: cpu` |
| Player image | `player/` — gym_v1 server, submission at `/app/submission.py` |
| Referee image | `referee/` — design generator, holdout, reference solver, scoring |
| `input_schema` | `input.schema.json`, fixture at `fixtures/input.json` (200 tasks) |
| Baseline submission | `player/submission.py` — marginal screening; scores 0.4520 |
| Adversarial set | `tests/run_local.py` — all must score 0 |
| Round generator | none; the platform-injected per-round seed is sufficient (see §4) |
| Layer-2 screen | none; the Layer-1 AST screener plus the sandbox is enough (see §5) |

## 3. Ops parameters

| Parameter | Proposed | Reason |
|---|---|---|
| `round_length_in_days` | 1 | CPU-cheap evaluation; fast turnaround keeps the field iterating |
| `submission_reveal_days` | 1 | Production default; these are published heuristics with no IP to protect |
| `baseline_raw_score` | 0.0 | The first scoring submission becomes the de facto floor. Nothing here is worthless-but-valid, so no defensible non-zero floor exists |
| `lower_is_better` | false | Score is mean ratio of the reference's held-out error to the submission's; higher is better |
| `evaluate.timeout_s` | 1500 | Worst case is miner-chosen: 200 tasks x 5000 ms deadline = 1000 s if every call stalls, plus startup. Sits at 67% of budget. The deadline is 5000 ms rather than 3000 because each observation carries a 400-column design and is about 1 MB of JSON |
| `referee.timeout_s` | 1800 | Covers the same 1000 s worst case plus generation, scoring and 200 record writes |
| `submission_fee` | platform default | Nothing competition-specific |

**Timeout arithmetic:** measured referee-side compute over the whole 200-task fixture is
about 20 s on 2 heavily contended cores. The binding term is entirely the per-call deadline,
not our work.

## 4. Round variation & evaluation sizing

**Sizing:** 200 tasks, inside the 100–400 band for CPU work.

**Difficulty is stationary, conditions rotate.** Three strata at fixed proportions —
screen (70), wider (70), faint (60) — vary the training-row count between 100 and 136 and
the signal-to-noise ratio between 4 and 8. `p = 400`, `k = 12`, block size 10, rho 0.6 and
support size 12 are fixed, because they are what makes this the wide regime. What rotates
every round is the draw within each stratum, derived from the platform-injected `SEED`
through a BLAKE2b task RNG. No round generator is needed.

**Measured on the fixture at seed 12345** (full 200 tasks, `tests/run_local.py`):

| submission | raw score |
|---|---|
| baseline (shipped, marginal screening) | 0.4520 |
| reference run as a submission (parity check) | 1.0000 |
| forward stepwise + CV swap search (not shipped) | 1.2256 |
| random-stride selection | 0.2424 |
| every adversarial submission | 0.0000 |

**Headroom, stated two ways, because only one of them is the research margin:**

* stronger − baseline = **+0.7736**. Part of this is a miner catching up to the textbook
  algorithm the reference already runs.
* stronger − reference = **+0.2256**. This is the honest number: 22.6% above forward
  stepwise. It is structural rather than budgetary — the swap search is capped at 4 passes
  over a 50-candidate pool and had converged — and it comes from cross-validation
  rejecting false positives that training residual sum of squares happily accepts, which
  is exactly the failure mode of this regime.

**Axes deliberately held back from launch rounds:** `p` above 400, support sizes below
`k`, and rho above 0.8 at this dimension. These
are the unseen regions that will later reveal whether a leader generalised.

## 5. Threat-model questionnaire

**Attack the referee instead of the task.** Every player response goes through one boundary
function that validates type, dtype kind, dimensionality, emptiness, finiteness,
integrality, duplication, range and budget, and returns a *reason string* rather than
raising. `dtype.kind in "biuf"` is used rather than `issubdtype(..., np.number)` —
`timedelta64` subclasses `signedinteger`, passes the latter, and then raises on `floor`.
Range is checked *before* `astype`, because a `uint64` near its maximum wraps silently into
a valid index. A `timedelta64` submission is in the adversarial set and scores 0.0000.

**Fail profitably.** Every failure path resolves to ratio 0.0 for that task: player fault,
transport exception, malformed response, empty selection, over-budget selection. A
submission that raises, stalls to the deadline or returns nothing scores exactly 0.0.

**Exploit the aggregation.** All 200 tasks are required and a rejected task contributes 0.0
rather than dropping out of the denominator, so banking easy tasks and failing hard ones
strictly loses. Per-task ratio is clamped at 5.0, so no single task can carry the mean. The
numerator is the reference's error, which is bounded by construction.

**Reach the answer without solving — this is the port's main change.** In the legacy
in-process form the holdout split was *readable from the instance*, and the legacy
docstring says so plainly: "in-process scoring makes real hiding impossible". Here the
submission runs in a separate sandbox and the observation is built field by field: it
carries `X`, `y`, `k` and `p` and nothing else. The holdout design, the holdout response,
the true support, the coefficient vector and the noise variance never leave the referee.
Selecting against the scoring split is no longer possible, so the competition now pays for
estimating population risk rather than for reading it.

**The seed.** Tasks carry conditions only. All randomness derives from the platform's
`SEED` through `blake2b("apex-sparsereg-wide-v1|seed|index|label")`, with separate labels
per structure. The per-task record carries conditions and errors, never the seed and
nothing that narrows a future round's draw.

**Degenerate solutions.** Empty, constant, all-features (over budget), malformed, NaN,
duplicate-index, out-of-range, negative-index, raising and `timedelta64` submissions all
score 0.0000 against a baseline of 0.4520. The one partial case is a random-stride
selection at 0.2424 — a genuine if poor attempt, not an exploit, and far below the
baseline.

**Layer-2 screen: not needed.** `artifact_type: code`; the attack surface is bounded by the
sandbox (no egress, 2 CPU, 2 GiB, 1500 s) plus the Layer-1 AST screener with `socket` and
`subprocess` added to the forbidden modules. There is nothing in the player sandbox worth
reaching.

## 6. GPU justification

Not applicable — `process_type: cpu`, `gpu_count: 0`.

## 7. What happens next

Blocking before onboarding: **image digests are placeholders.** They fill in after the
first tagged release builds and pushes both images via `.github/workflows/release.yml`,
which also produces the cosign signature the platform verifies. `apex-dev screen` reports
this and will pass once the digests are real.
