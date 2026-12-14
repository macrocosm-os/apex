# Competition Onboarding Manifest: `set_cover_staircase`

## 1. Goal statement & alignment plan

**What a winning solution should be:** a cover heuristic with a destructive move. The shipped baseline is Chvatal greedy with redundancy elimination — the textbook ln(n) approximation — and its defining weakness is that it never reconsiders a commitment. A winner should be the kind of method you would reach for on any covering or facility-location problem: remove and repair, LP-guided rounding, local search over the chosen family.

**Checks derived from it:**

1. A winner's margin should hold across all four strata, not come from one. Measured on the
   fixture, the gap between the shipped baseline and a stronger solver is present in every
   stratum (table in section 4).
2. A winner should beat the shipped reference, which is already greedy at three density exponents, then remove-and-repair, capped at REFERENCE_MAX_PASSES = 6 and REFERENCE_MAX_REMOVALS_PER_PASS = 120 — so
   beating it requires search the reference does not do, not merely noticing the constraint
   exists.
3. Per-task ratios should be broadly distributed rather than one spiked task carrying the
   mean. The baseline's per-task ratio on the fixture runs 0.5657 to 1.0000 with a
   standard deviation of 0.1094.

**Secondary diagnostics, tracked and not ranked on:** per-stratum mean ratio, the spread of per-task ratios, the number of sets in the cover, and the fraction of tasks where a submission ties the reference exactly. A cluster at exactly
1.000 suggests the reference algorithm was reimplemented rather than improved on.

## 2. Deliverables

| Item | Where |
|---|---|
| `spec.yaml` | `competitions/set_cover_staircase/spec.yaml`, `apex.competition.v1`, kind `solo`, `process_type: cpu` |
| Player image | `player/` — gym_v1 server, submission at `/app/submission.py` |
| Referee image | `referee/` — instance generation, feasibility, reference solver, scoring |
| `input_schema` | `input.schema.json`, fixture at `fixtures/input.json` (200 tasks) |
| Baseline submission | `player/submission.py` — scores 0.8046, > 0 as required |
| Adversarial set | `tests/run_local.py` (+ `tests/adversarial/`) — all must score 0 |
| Round generator | none; the platform-injected per-round seed is sufficient (see section 4) |
| Layer-2 screen | none; the Layer-1 AST screener plus the sandbox is enough (see section 5) |

## 3. Ops parameters

| Parameter | Proposed | Reason |
|---|---|---|
| `round_length_in_days` | 1 | CPU-cheap evaluation; fast turnaround keeps the field iterating |
| `submission_reveal_days` | 1 | Production default. These are published heuristics; the solution carries no IP worth protecting |
| `baseline_raw_score` | 0.0 | The first scoring submission becomes the de facto floor. Nothing here is worthless-but-valid, so no defensible non-zero floor exists |
| `lower_is_better` | false | Score is the mean ratio of the reference objective to the submission's, so higher is better even though the underlying objective (total weight of the chosen sets, less is better) is a minimisation |
| `evaluate.timeout_s` | 900 | Worst case is miner-chosen: 200 tasks x 2000 ms deadline = 400 s if every call stalls, plus startup. Sits at ~45% of budget |
| `referee.timeout_s` | 1200 | Covers that same 400 s worst case plus 61 s of measured reference-solver work, scoring and 200 record writes, with margin for a throttled host |
| `submission_fee` | ~$1 | Platform default |

**Timeout arithmetic, measured on 2 cores over the full 200-task fixture:** the reference
solver costs 60.7 s in total (303 ms/task) and the shipped baseline answers
in 20 ms/task. The binding term is entirely the per-call deadline a miner chooses to
burn, not our work. Nothing in `raw_score` is measured in wall-clock time: `DEADLINE_MS` and
the two `timeout_s` values are boundaries only, so a throttled host changes which responses
arrive, never what an arrived response is worth.

## 4. Round variation & evaluation sizing

**Sizing:** 200 tasks per evaluation, inside the guide's 100-400 band for CPU work.

**Measured headroom (the real numbers, full fixture, seed 12345):**

| Stratum | tasks | baseline | stronger solver | headroom |
|---|---|---|---|---|
| stair-small | 60 | 0.7881 | 1.0000 | +0.2119 |
| stair-mid | 70 | 0.8035 | 0.9976 | +0.1941 |
| stair-large | 40 | 0.8445 | 0.9942 | +0.1497 |
| stair-deep | 30 | 0.7869 | 1.0000 | +0.2131 |
| **all** | **200** | **0.8046** | **0.9980** | **+0.1934** |

Headroom is **+0.1934** against a 1% takeover threshold — roughly 19x the
decision boundary, and it is structural rather than a compute budget: the stronger solver is
the baseline plus a class of move the baseline does not have, not the baseline given more
time.

**Difficulty is stationary, conditions rotate.** The four strata are held at fixed
proportions every round. What rotates is the instance draw within each stratum, derived from
the platform-injected `SEED` through a BLAKE2b task RNG. No round generator is needed,
because the conditions are fixed in the spec and only the draws move.

**Axes deliberately held back from launch rounds:** universes above 2000 elements, instance families where the planted per-block cover is absent entirely, and noise priced below the fair rate. These are the unseen regions
that will later reveal whether a leader generalised or fitted.

**One thing the maintainer should know:** The reference solver's candidate covers are scored from the CSR layout with vectorised uncovered-counts rather than by re-simulating coverage set by set. That is what keeps a 200-task round in the low minutes; a per-set Python loop in that inner position is the difference between a referee that finishes and one that does not.

## 5. Threat-model questionnaire

**Attack the referee instead of the task.** Every player response is normalised through a
single boundary function that validates type, dtype kind, dimensionality, finiteness,
integrality, duplication and range, and returns a *reason string* rather than raising.
`dtype.kind in "biuf"` is used rather than `issubdtype(..., np.number)` — `timedelta64`
subclasses `signedinteger`, passes the latter, and then raises on `floor`. Range is checked
*before* any cast, because a `uint64` near its maximum wraps silently into a plausible index.

**Fail profitably.** Every failure path resolves to ratio 0.0 for that task: player fault,
transport exception, malformed response, infeasible answer. A submission that raises, stalls
to the deadline or returns nothing scores exactly 0.0 — verified by `tests/run_local.py`,
including a submission that raises inside the player call. The `play_game` loop catches
`PlayerError` and a broad `Exception` around the player call, so no submission can turn
itself into a referee failure charged to the designer.

**Exploit the aggregation.** All 200 tasks are required and a rejected task contributes 0.0
rather than dropping out of the denominator, so banking easy tasks and failing hard ones
strictly loses. Per-task ratio is clamped at 5.0 so no single task can carry the mean. The
denominator is the submission's own objective and is checked to be positive before the
division.

**Reach the answer without solving.** The submission runs in a separate sandbox from the
referee and sees only the observation it was handed, built field by field — never the
instance object, the generator's internals, the reference solver's answer or the seed. The
per-task record carries only the task's conditions and never the seed, so a miner reading
published records cannot narrow a future draw.

**Degenerate solutions.** Empty, constant, structurally wrong, malformed, NaN, duplicate-index,
out-of-range and raising submissions all score 0.0000 against a baseline of 0.8046. The
one partial case is **take every set** at 0.1364: selecting the entire collection. It is a complete cover, so it is a genuine if maximally wasteful answer rather than a degenerate exploit, and it sits far below the baseline.

**Known weaknesses, stated plainly.** (a) The reference solver is remove-and-repair; a
submission implementing the same move lands near 1.000. (b) **On 15 of the 200 fixture tasks
the baseline ties the reference exactly** (ratio 1.0000) — on those the reference's repair
found nothing at all, so those tasks carry no signal and silently reward nobody. That is 7.5%
of the round contributing a constant, and it is the single biggest known weakness here. It
comes from the `span` and `rho` draws occasionally producing a chain greedy never walks. The
fix, if it bites, is to reject such draws at generation time; we have not done that because
rejection sampling in the generator is a reproducibility hazard that needs its own care. (c)
Per-task spread is the widest of the six (0.1094), which cuts both ways: more signal, but
also more variance round to round.

**Layer-2 screen: not needed.** `artifact_type: code` is used because the solution space is
algorithmic rather than a model artifact, but the attack surface is bounded by the sandbox
(no egress, 2 CPU, 2 GiB, 900 s) plus the Layer-1 AST screener with `socket` and `subprocess`
added to the forbidden modules. There is nothing in the player sandbox worth reaching.

## 6. GPU justification

Not applicable — `process_type: cpu`, `gpu_count: 0`.

## 7. What happens next

Blocking before onboarding: **image digests are placeholders.** They fill in after the first
tagged release builds and pushes both images via `.github/workflows/release.yml`, which also
produces the cosign signature the platform verifies. `apex-dev screen --repo
competitions/set_cover_staircase` reports exactly those two errors and nothing else today; it passes once
the digests are real.

This competition is one of three sharing a problem but not an instance family
(`set_cover_shadow` and `set_cover_mixed`). They are separate competitions on purpose: the three generators plant different traps, and the repair move that escapes one does not escape the other — a one-set repair unpicks a shadow, while a staircase chain only comes apart under a ban-and-rebuild. Pooling them would let a solver that handles one family ride the other's instances.
