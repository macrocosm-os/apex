# Competition Onboarding Manifest: `maxsat_overconstrained`

## 1. Goal statement & alignment plan

**What a winning solution should be:** a Max-SAT *optimiser*. Past the satisfiability
threshold no assignment satisfies every clause, so there is no solution to find — every
improvement has to be paid for by giving something else up. A winner should be the kind of
method you would reach for on any over-constrained combinatorial problem: a local search
that keeps an incumbent and explores around it, clause weighting, or a hybrid with an exact
component on the hard core. Not a formula-specific trick.

**Why this is a different competition from `maxsat_critical`, not a bigger one.** At the
transition the question is "is there a satisfying assignment and can you find it"; here the
question is "how close to the optimum can you get, knowing you will not reach it". The two
reward different algorithms, and it shows in the measurements: on the critical competition a
WalkSAT probe stops improving once given more compute, while here it keeps improving (§4).

**Checks derived from it:**

1. A winner's margin should hold across all three size strata, not come from one.
2. A winner should beat the shipped Jeroslow-Wang reference, which shrinks the formula as it
   assigns — so beating it requires search, not better counting.
3. Per-task ratios should be broadly distributed, not one spiked task carrying the mean.

**Secondary diagnostics, tracked and not ranked on:** per-stratum mean ratio, the spread of
per-task ratios, and the number of clauses left unsatisfied (the raw quantity the score is
an affine transform of).

## 2. Deliverables

| Item | Where |
|---|---|
| `spec.yaml` | `apex.competition.v1`, kind `solo`, `process_type: cpu` |
| Player image | `player/` — gym_v1 server, submission at `/app/submission.py` |
| Referee image | `referee/` — formula generation, reference solver, scoring |
| `input_schema` | `input.schema.json`, fixture at `fixtures/input.json` (200 tasks) |
| Baseline submission | `player/submission.py` — scores 0.5800, > 0 as required |
| Adversarial set | `tests/run_local.py` + `tests/adversarial/` — all must score ~0 |
| Round generator | none; the platform-injected per-round seed is sufficient (see §4) |
| Layer-2 screen | none; the Layer-1 AST screener plus the sandbox is enough (see §5) |

## 3. Ops parameters

| Parameter | Proposed | Reason |
|---|---|---|
| `round_length_in_days` | 1 | CPU-cheap evaluation; fast turnaround keeps the field iterating |
| `submission_reveal_days` | 1 | Production default. Published heuristics; no IP worth protecting |
| `baseline_raw_score` | 0.0 | A random assignment already scores ~0.02 by construction (see §4), so no defensible non-zero floor exists |
| `lower_is_better` | false | Score is mean ratio to the reference; higher is better |
| `evaluate.timeout_s` | 900 | 200 tasks × 2000 ms deadline = 400 s worst case if every call stalls, plus startup. ~45% of budget |
| `referee.timeout_s` | 1200 | Measured referee-only work is 24–42 s for 200 tasks; the binding term is the 400 s of per-call deadline |
| `submission_fee` | ≈$1 | Platform default |

**Timeout arithmetic:** measured end-to-end on 2 cores, the referee's own work (generation +
Jeroslow-Wang reference + scoring + 200 record writes) is 24–42 s for the 200-task fixture.
The slowest *submission* call measured was 1057 ms (the WalkSAT headroom probe at its shipped
flip budget), against the 2000 ms deadline.

## 4. Round variation & evaluation sizing

**Sizing:** 200 tasks per evaluation, inside the 100–400 band for CPU.

**Measured on the 200-task fixture (seed 12345, 2 cores):**

| Submission | raw_score |
|---|---|
| Jeroslow-Wang + WalkSAT (stronger, not shipped) | **1.0938** |
| shipped baseline (majority literal) | **0.5800** |
| uniform random assignment | 0.0254 |
| all-true | 0.0222 |
| everything else in the adversarial set | 0.0000 |

**Headroom = 1.0938 − 0.5800 = +0.5138.**

**Is the headroom structural or a compute budget? Both, and that is the point.** Measured on
three n=600 instances at ratio 5.20, the same WalkSAT probe at rising flip budgets:

| flips per variable | mean ratio | slowest call |
|---|---|---|
| 60 (shipped probe) | 1.1017 | 530 ms |
| 400 | 1.1201 | 2588 ms |
| 3000 | 1.1241 | 25 s |

It keeps improving, and the all-clauses-satisfied ceiling of ~1.16 is **not reachable** —
these formulas are unsatisfiable with high probability, so the true optimum sits strictly
below it and nobody will ever touch the top of the scale. That is the healthy case: a real
optimisation gap that better algorithms (not merely more flips — note the sharply
diminishing returns) can keep eating into. Contrast `maxsat_critical`, where the identical
probe does *not* improve with more compute because it has already satisfied everything.

**Difficulty is stationary, conditions rotate.** The three size strata (400–540, 550–700,
710–900 variables) are held at fixed proportions — 70/70/60 of 200 — every round. What
rotates is the formula draw within each stratum, derived from the platform-injected `SEED`.

**`clause_ratio` is floored in the schema at 5.0.** Below roughly 4.26 a random 3-CNF formula
is satisfiable and this stops being Max-SAT proper; the legacy port's `sparse-n1200-r3.00`
track was exactly that mistake. The floor of 5.0 keeps every instance comfortably past the
threshold, by construction rather than by convention.

**Axes deliberately held back from launch rounds:** `num_vars` above 900, and ratios above
5.5 (the schema admits up to 8.0, where the problem becomes dominated by the hard core).

## 5. Threat-model questionnaire

**Attack the referee instead of the task.** Every player response is normalised through a
single boundary function that validates type, dtype kind, dimensionality, length, finiteness
and 0/1-ness, and returns a *reason string* rather than raising. `dtype.kind in "biuf"` is
used rather than `issubdtype(..., np.number)` — `timedelta64` subclasses `signedinteger` and
passes the latter, then raises on the integrality test. Membership is checked before any
cast, so a `uint64` near its maximum cannot wrap into a valid value.

**Fail profitably.** Every failure path resolves to ratio 0.0 for that task: player fault,
transport exception, malformed response, wrong length. Verified over the full 200-task
fixture for empty, constant, short, malformed, NaN, out-of-range, string, 2-D and raising
submissions, none of which crashed the referee.

**Exploit the aggregation.** All 200 tasks are required and a rejected task contributes 0.0
rather than dropping out of the denominator. Per-task ratio is clamped at 5.0 above and
floored at 0.0 below; the floor matters because the affine shift makes a sub-random
assignment negative.

**Reach the answer without solving.** The submission runs in a separate sandbox and sees only
the formula it was handed. The reference assignment is computed referee-side and never
transmitted. The per-task record carries conditions (`num_vars`, `clause_ratio`) and never
the seed. Randomness derives from the platform `SEED` through BLAKE2b with per-structure
labels, so there is no seed on the wire to predict.

**Degenerate solutions.** The affine shift does most of the work: all-true, all-false and
uniform-random assignments satisfy ~7/8 of the clauses by construction, so they land at ~0.02
rather than ~0.88. Measured: random 0.0254, all-true 0.0222, against a baseline of 0.5800.

**Known weakness.** The two Max-SAT competitions share a generator and a submission format,
so a miner's code will port between them with a parameter change. That is intended — they
are different problems, not different secrets — but it means the two leaderboards will
correlate and should not be read as independent evidence of generalisation.

**Layer-2 screen: not needed.** `artifact_type: code`, attack surface bounded by the sandbox
(no egress, 2 CPU, 2 GiB, 900 s) plus the Layer-1 AST screener with `socket` and `subprocess`
added to the forbidden modules.

## 6. GPU justification

Not applicable — `process_type: cpu`, `gpu_count: 0`.

## 7. What happens next

Blocking before onboarding: **image digests are placeholders.** They fill in after the first
tagged release builds and pushes both images via `.github/workflows/release.yml`.
`apex-dev screen` reports exactly this and nothing else.
