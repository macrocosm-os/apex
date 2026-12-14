# Competition Onboarding Manifest: `maxsat_critical`

## 1. Goal statement & alignment plan

**What a winning solution should be:** a local-search Max-SAT solver that can *revise* a
decision — one that notices a clause it sacrificed early and repairs it, rather than fixing
every variable once from a static statistic. A winner should be the kind of method you would
reach for on any constraint-satisfaction problem near its phase transition (WalkSAT, novelty
variants, probSAT, or something better), not a formula-specific trick.

**Checks derived from it:**

1. A winner's margin should hold across all three size strata, not come from one.
2. A winner should beat the shipped Jeroslow-Wang reference, which already shrinks the
   formula as it assigns — so beating it requires search, not better counting.
3. Per-task ratios should be broadly distributed, not one spiked task carrying the mean.

**Secondary diagnostics, tracked and not ranked on:** per-stratum mean ratio, the spread of
per-task ratios, and the fraction of tasks where the submission satisfies *every* clause
(a cluster at the instance ceiling means the field has saturated — see §4).

## 2. Deliverables

| Item | Where |
|---|---|
| `spec.yaml` | `apex.competition.v1`, kind `solo`, `process_type: cpu` |
| Player image | `player/` — gym_v1 server, submission at `/app/submission.py` |
| Referee image | `referee/` — formula generation, reference solver, scoring |
| `input_schema` | `input.schema.json`, fixture at `fixtures/input.json` (200 tasks) |
| Baseline submission | `player/submission.py` — scores 0.5895, > 0 as required |
| Adversarial set | `tests/run_local.py` + `tests/adversarial/` — all must score ~0 |
| Round generator | none; the platform-injected per-round seed is sufficient (see §4) |
| Layer-2 screen | none; the Layer-1 AST screener plus the sandbox is enough (see §5) |

## 3. Ops parameters

| Parameter | Proposed | Reason |
|---|---|---|
| `round_length_in_days` | 1 | CPU-cheap evaluation; fast turnaround keeps the field iterating |
| `submission_reveal_days` | 1 | Production default. These are published heuristics; no IP worth protecting |
| `baseline_raw_score` | 0.0 | The first scoring submission becomes the de facto floor. A random assignment already scores ~0.02 by construction (see §4), so no defensible non-zero floor exists |
| `lower_is_better` | false | Score is mean ratio to the reference; higher is better |
| `evaluate.timeout_s` | 900 | Worst case is miner-chosen: 200 tasks × 2000 ms deadline = 400 s if every call stalls, plus startup. ~45% of budget |
| `referee.timeout_s` | 1200 | Measured referee-only work is 13–16 s for 200 tasks; the binding term is the 400 s of per-call deadline, leaving large margin for a throttled host |
| `submission_fee` | ≈$1 | Platform default |

**Timeout arithmetic:** measured end-to-end on 2 cores, the referee's own work (formula
generation + Jeroslow-Wang reference + scoring + 200 record writes) is 13–16 s for the
200-task fixture. The slowest *submission* call measured was 648 ms (the WalkSAT headroom
probe), against the 2000 ms deadline.

## 4. Round variation & evaluation sizing

**Sizing:** 200 tasks per evaluation, inside the 100–400 band for CPU.

**Measured on the 200-task fixture (seed 12345, 2 cores):**

| Submission | raw_score |
|---|---|
| Jeroslow-Wang + WalkSAT (stronger, not shipped) | **1.1045** |
| shipped baseline (majority literal) | **0.5895** |
| all-true | 0.0228 |
| uniform random assignment | 0.0232 |
| everything else in the adversarial set | 0.0000 |

**Headroom = 1.1045 − 0.5895 = +0.5150.** It is structural, not a compute budget: the
WalkSAT probe uses 648 ms of a 2000 ms deadline and does not improve measurably with more
flips (tested at 60, 300 and 1000 flips per variable — identical mean ratio).

**The ceiling, stated plainly.** Scores are reported above the random floor of 7m/8, so a
task's maximum possible ratio is `(m/8) / reference`, which on this fixture sits around
**1.13**. The WalkSAT probe already reaches ~1.10 of that. So the headroom over the shipped
baseline is large, but the band *above a competent local search* is roughly **2% of the
reference**, and it is small because at ratio 4.26 almost every clause is satisfiable — the
problem's own geometry, not a flaw in the port. Expect the leaderboard to climb quickly to
~1.10 and then contest fractions of a percent. The 1% takeover threshold is right at the
edge of that band; a maintainer should watch for a plateau and be ready to rotate in larger
`num_vars` (the schema admits up to 2000) to reopen it, since search cost at the transition
grows sharply with size while the ceiling does not move.

**Difficulty is stationary, conditions rotate.** The three size strata (400–540, 550–700,
710–900 variables) are held at fixed proportions — 70/70/60 of 200 — every round. What
rotates is the formula draw within each stratum, derived from the platform-injected `SEED`.
No round generator is needed because the conditions are fixed in the fixture and only the
draws move.

**`clause_ratio` is floored in the schema at 4.0 and capped at 4.6.** This is deliberate and
load-bearing. The legacy port carried a `sparse-n1200-r3.00` track; under-constrained random
3-SAT is trivially satisfiable, so at ratio 3.0 every solver satisfies everything, every
ratio is the ceiling and the task carries no signal. The schema makes that unreachable
rather than merely discouraged.

**Axes deliberately held back from launch rounds:** `num_vars` above 900, and ratios in
4.5–4.6. These are the unseen regions that will later reveal whether a leader generalised.

## 5. Threat-model questionnaire

**Attack the referee instead of the task.** Every player response is normalised through a
single boundary function that validates type, dtype kind, dimensionality, length, finiteness
and 0/1-ness, and returns a *reason string* rather than raising. `dtype.kind in "biuf"` is
used rather than `issubdtype(..., np.number)` — `timedelta64` subclasses `signedinteger` and
passes the latter, then raises on the integrality test. Membership is checked before any
cast, so a `uint64` near its maximum cannot wrap into a valid value.

**Fail profitably.** Every failure path resolves to ratio 0.0 for that task: player fault,
transport exception, malformed response, wrong length. A submission that raises, stalls to
the deadline, or returns nothing scores exactly 0.0 — verified over the full 200-task fixture
for empty, constant, short, malformed, NaN, out-of-range, string, 2-D and raising
submissions, none of which crashed the referee.

**Exploit the aggregation.** All 200 tasks are required and a rejected task contributes 0.0
rather than dropping out of the denominator, so banking easy tasks and failing hard ones
strictly loses. Per-task ratio is clamped at 5.0 above and floored at 0.0 below — the floor
matters here because the affine shift makes a sub-random assignment *negative*, and without
it a submission could drag its own mean below what a non-answer scores, which is harmless
but makes the metric non-monotone at the bottom.

**Reach the answer without solving.** The submission runs in a separate sandbox from the
referee and sees only the formula it was handed. There is no ground truth in the player
sandbox: the reference assignment is computed referee-side and never transmitted. The
per-task record carries conditions (`num_vars`, `clause_ratio`) and never the seed or
anything that narrows a future round's draws. Randomness is derived from the platform `SEED`
through BLAKE2b with per-structure labels, so there is no seed on the wire to predict.

**Degenerate solutions.** The affine shift does most of the work here: all-true, all-false
and uniform-random assignments all satisfy ~7/8 of the clauses by construction, so they land
at 0.02 rather than at 0.88. Measured: all-true 0.0228, random 0.0232, against a baseline of
0.5895. Those two are genuine-if-worthless attempts rather than exploits, and they sit 25×
below the baseline.

**Known weakness we could not close.** The problem has a hard ceiling (§4). A submission that
reaches the satisfiable optimum cannot be improved on, and at these sizes a well-implemented
WalkSAT reaches it on most tasks. This competition will saturate; it is a good 1–3 month
competition, not an indefinite one. Declared rather than discovered.

**Layer-2 screen: not needed.** `artifact_type: code`, with the attack surface bounded by the
sandbox (no egress, 2 CPU, 2 GiB, 900 s) plus the Layer-1 AST screener with `socket` and
`subprocess` added to the forbidden modules. There is nothing in the player sandbox worth
reaching.

## 6. GPU justification

Not applicable — `process_type: cpu`, `gpu_count: 0`.

## 7. What happens next

Blocking before onboarding: **image digests are placeholders.** They fill in after the first
tagged release builds and pushes both images via `.github/workflows/release.yml`, which also
produces the cosign signature the platform verifies. `apex-dev screen` reports exactly this
and nothing else.
