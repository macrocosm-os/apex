# Competition Onboarding Manifest: `cur_decomposition_coherent`

Ported from the legacy openkit `cur_decomposition` challenge, track `coherent-250x300`.

> **Read §4 first.** The measured headroom on this competition is thin — about 2.4% over
> the shipped baseline and 6.6% over the reference — and ten times the reference search
> budget does not widen it. It is not dead, but it is the weakest of the seven ported
> competitions and it should be onboarded, if at all, behind
> `cur_decomposition_heavy_tail`.

## 1. Goal statement & alignment plan

**What a winning solution should be:** a column-and-row selection rule that picks mutually
*well-conditioned* columns rather than individually energetic ones, and that chooses the
two axes jointly rather than independently. A winner should be the kind of method you
would reach for on any interpretable-factorisation problem — rank-revealing pivoting,
volume maximisation, a determinantal rule — not a constant tuned to 250x300.

**Checks derived from it:**

1. A winner's margin should hold across all three strata (spiked / clean / rough), not come
   from one.
2. A winner should beat top-k rank-k leverage scores, which is the shipped reference and is
   the standard CUR rule.
3. Per-task ratios should be broadly distributed, not one spiked task carrying the mean.

**Secondary diagnostics, tracked and not ranked on:** per-stratum mean ratio, the spread of
per-task ratios, and how many of the generator's spiked columns a selection picks up.

## 2. Deliverables

| Item | Where |
|---|---|
| `spec.yaml` | `apex.competition.v1`, kind `solo`, `process_type: cpu` |
| Player image | `player/` — gym_v1 server, submission at `/app/submission.py` |
| Referee image | `referee/` — matrix generator, reference selection, scoring |
| `input_schema` | `input.schema.json`, fixture at `fixtures/input.json` (200 tasks) |
| Baseline submission | `player/submission.py` — largest-norm selection; scores 1.0414 |
| Adversarial set | `tests/run_local.py` — all must score 0 |
| Round generator | none; the platform-injected per-round seed is sufficient (see §4) |
| Layer-2 screen | none; the Layer-1 AST screener plus the sandbox is enough (see §5) |

## 3. Ops parameters

| Parameter | Proposed | Reason |
|---|---|---|
| `round_length_in_days` | 1 | CPU-cheap evaluation; fast turnaround keeps the field iterating |
| `submission_reveal_days` | 1 | Production default; these are published selection rules with no IP to protect |
| `baseline_raw_score` | 0.0 | The first scoring submission becomes the de facto floor |
| `lower_is_better` | false | Score is the mean ratio of the reference's relative Frobenius error to the submission's; higher is better |
| `evaluate.timeout_s` | 1500 | Worst case is miner-chosen: 200 tasks x 5000 ms deadline = 1000 s if every call stalls, plus startup. Sits at 67% of budget. The deadline is 5000 ms because each observation is a 250x300 matrix, about 1.7 MB of JSON |
| `referee.timeout_s` | 1800 | Covers the same 1000 s worst case plus one economy SVD per task, scoring and 200 record writes |
| `submission_fee` | platform default | Nothing competition-specific |

**Timeout arithmetic:** measured referee-side compute over the whole 200-task fixture is
about 18 s on 2 heavily contended cores. The binding term is entirely the per-call
deadline.

## 4. Round variation & evaluation sizing

**Sizing:** 200 tasks, inside the 100–400 band for CPU work.

**Difficulty is stationary, conditions rotate.** Three strata at fixed proportions —
spiked (70), clean (70), rough (60) — vary the spectral decay exponent between 0.75 and
0.85, the noise floor between 0.02 and 0.05, and the number of spiked columns between 3
and 10. `m = 250`, `n = 300` and `k = 20` are fixed, which keeps the observation payload
predictable. What rotates every round is the matrix draw, derived from the
platform-injected `SEED` through a BLAKE2b task RNG. No round generator is needed.

**Measured on the fixture at seed 12345** (full 200 tasks, `tests/run_local.py`):

| submission | raw score |
|---|---|
| baseline (shipped, largest-norm selection) | 1.0414 |
| reference run as a submission (parity check, 40-task subset) | 1.0000 |
| pivoted QR + budgeted swap search (not shipped) | 1.0657 |
| first k indices on each axis | 0.0921 |
| evenly spaced indices on each axis | 0.0927 |
| every adversarial submission | 0.0000 |

Note the shipped baseline scores **above** the reference. That is not a mistake: on these
spiked instances largest-norm selection beats top-k leverage, because leverage spends picks
on the spiked columns that carry leverage without carrying information. The reference is
still the textbook rule and still the denominator; it simply is not the best of the two
simple rules here.

**Headroom — the honest numbers:**

* stronger − baseline = **+0.0243** (2.3%).
* stronger − reference = **+0.0657** (6.6%).
* **It is not a budget gap.** The legacy `MAX_SWAP_EVALUATIONS = 1200` cap is preserved in
  `tests/run_local.py`. Raising it tenfold, to 12000, was measured on a 20-task subset:
  1.0624 → 1.0648, a gain of 0.0024. The swap search has converged; ten times the compute
  buys a quarter of one percent.
* So the 2.4% is what *this* stronger method finds, and more search does not extend it. A
  genuinely different algorithm might; this manifest cannot demonstrate one, and that is
  the candid position. Against a 1% takeover threshold a 2.4% margin is only about two and
  a half times the decision boundary, which is thin enough that round-to-round draw noise
  will matter.

**Recommendation.** Onboard `cur_decomposition_heavy_tail` first — it measures +0.042 over
its baseline on the same method — and treat this competition as a second instance of the
same problem rather than an independent one. If only one CUR competition is wanted, it
should be the heavy-tail one.

**Axes deliberately held back from launch rounds:** alpha below 0.7, `k` above 20 at this
shape, and asymmetric column/row budgets.

## 5. Threat-model questionnaire

**Attack the referee instead of the task.** Every player response goes through one boundary
function per axis that validates type, dtype kind, dimensionality, emptiness, the budget,
finiteness, integrality, duplication and range, and returns a *reason string* rather than
raising. `dtype.kind in "biuf"` is used rather than `issubdtype(..., np.number)` —
`timedelta64` subclasses `signedinteger`, passes the latter, and then raises on `floor`.
Range is checked *before* `astype`, because a `uint64` near its maximum wraps silently into
a valid index. Both the mapping form and the two-element sequence form are accepted, so a
correct answer is never rejected over its encoding.

**Fail profitably.** Every failure path resolves to ratio 0.0 for that task: player fault,
transport exception, malformed response, an empty axis, an over-budget axis, one axis
missing. A submission that raises, stalls to the deadline or returns nothing scores exactly
0.0.

**Exploit the aggregation.** All 200 tasks are required and a rejected task contributes 0.0
rather than dropping out of the denominator. Per-task ratio is clamped at 5.0.

**Reach the answer without solving.** The observation carries the matrix, `k`, `m` and `n`,
built field by field. The spectral parameters, the planted left and right subspaces, the
positions of the spiked columns and the cached Frobenius norm stay in the referee. There is
no ground truth in the player sandbox: the reference selection is computed referee-side and
never transmitted.

**The seed.** Tasks carry conditions only. All randomness derives from the platform's
`SEED` through `blake2b("apex-cur-coherent-v1|seed|index|label")`, with separate labels for
the two bases, the noise and the spikes. The per-task record carries conditions and errors,
never the seed.

**The reference solver's cost is on the scoring path and is bounded.** The referee's
reference is one economy SVD per task, not a search. The searching solver — pivoted QR plus
swap refinement, which is what the legacy `MAX_SWAP_EVALUATIONS = 1200` was capping — lives
only in `tests/run_local.py` and is never run by the referee. That is deliberate: at k = 20
a single uncapped swap pass costs a pair of QRs over the whole matrix per trial, and on the
scoring path it would put the referee's own work on the critical timeout.

**Degenerate solutions.** Empty, constant, all-columns (over budget), malformed, NaN,
duplicate-index, out-of-range, negative-index, one-axis-only, raising and `timedelta64`
submissions all score 0.0000 against a baseline of 1.0414. The partial cases — first-k and
evenly-spaced indices at 0.092 — are genuine if poor attempts, not exploits.

**Layer-2 screen: not needed.** `artifact_type: code`; the attack surface is bounded by the
sandbox (no egress, 2 CPU, 2 GiB, 1500 s) plus the Layer-1 AST screener with `socket` and
`subprocess` added to the forbidden modules.

## 6. GPU justification

Not applicable — `process_type: cpu`, `gpu_count: 0`.

## 7. What happens next

Blocking before onboarding: **image digests are placeholders.** They fill in after the
first tagged release builds and pushes both images via `.github/workflows/release.yml`,
which also produces the cosign signature the platform verifies. `apex-dev screen` reports
this and will pass once the digests are real.

Also blocking, in the reviewer's judgement rather than the tool's: the headroom in §4. A
2.4% margin that does not widen with ten times the compute is defensible to ship only if
the maintainer accepts that this competition may be won quickly and then stall.
