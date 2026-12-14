# Competition Onboarding Manifest: `bin_packing_triplet`


## 1. Goal statement & alignment plan

**What a winning solution should be:** a packing heuristic that reasons about *exact completions* — that can ask "which items
together close this bin with no slack?" rather than "what is the largest thing that still fits?".
A winner should be the kind of method you would reach for on any grouping problem (cutting stock,
VM placement, shift assembly), not something tuned to a single size distribution.

**Checks derived from it:**

1. A winner's margin should hold across all three strata, not come from one.
2. A winner should beat the shipped reference, which already does first-fit-decreasing plus a
   bin-elimination polish — so beating it requires a different construction rule, not a longer
   run of the same one.
3. Per-task ratios should be broadly distributed rather than one spiked task carrying the mean.

**Secondary diagnostics, tracked and not ranked on:** per-stratum mean ratio, the spread of
per-task ratios, and the fraction of tasks where the submission ties the reference exactly
(a cluster at exactly 1.000 suggests the reference algorithm was reimplemented rather than
improved on).

## 2. Deliverables

| Item | Where |
|---|---|
| `spec.yaml` | `apex.competition.v1`, kind `solo`, `process_type: cpu` |
| Player image | `player/` — gym_v1 server, submission at `/app/submission.py` |
| Referee image | `referee/` — instance generation, feasibility, reference solver, scoring |
| `input_schema` | `input.schema.json`, fixture at `fixtures/input.json` (200 tasks) |
| Baseline submission | `player/submission.py` — conflict-aware first-fit-decreasing, scores **1.0000** |
| Adversarial set | `tests/adversarial/` + `tests/run_local.py` — all must score 0 |
| Headroom probe | `tests/stronger.py` — NOT shipped to miners, NOT in either image |
| Round generator | none; the platform-injected per-round seed is sufficient (see §4) |
| Layer-2 screen | none; the Layer-1 AST screener plus the sandbox is enough (see §5) |

## 3. Ops parameters

| Parameter | Proposed | Reason |
|---|---|---|
| `round_length_in_days` | 1 | CPU-cheap evaluation; fast turnaround keeps the field iterating |
| `submission_reveal_days` | 1 | Production default. These are published heuristics; the solution carries no IP worth protecting |
| `baseline_raw_score` | 0.0 | The first scoring submission becomes the de facto floor. Nothing here is worthless-but-valid, so no defensible non-zero floor exists |
| `lower_is_better` | false | Fewer bins is better, so the per-task ratio inverts to reference_bins / submitted_bins; the raw score itself is higher-is-better |
| `evaluate.timeout_s` | 1200 | Worst case is miner-chosen: 200 tasks x 4 s deadline = 800 s if every call stalls, plus startup |
| `referee.timeout_s` | 1800 | Covers the same worst case plus instance generation, the reference solver and 200 record writes, with margin for a throttled host |
| `submission_fee` | ~$1 | Platform default |

**Timeout arithmetic.** Measured referee-side work on 2 cores over the full 200-task fixture is
**1.4-1.6 s** with an instant submission — the binding term is the per-call deadline, not our
work. Instance generation and the reference solver together are a few milliseconds per task.

## 4. Round variation & evaluation sizing

**Sizing:** 200 tasks per evaluation, inside the 100-400 band for CPU work.

**Difficulty is stationary, conditions rotate.** The three strata are item counts (small 150-234, mid 240-324, large 330-420), held at fixed proportions 70/70/60 of 200 every round. What rotates between rounds is the
instance draw within each stratum, derived from the platform-injected `SEED` through a BLAKE2b
per-task RNG. No round generator is needed: the conditions are fixed in the fixture and only the
draws move.

**Measured headroom.** Over the full 200-task fixture:

```
baseline  (shipped, player/submission.py)   1.0000
stronger  (tests/stronger.py)               1.1392
headroom  (stronger - baseline)             +0.1392
```

Headroom is **+0.1392**, and it is structural rather than a compute budget: the stronger solver
runs in about 20 ms per task, well inside the 4 s deadline. The gap comes from asking a question
first-fit never asks, not from searching longer. Note also that the stronger solver lands within
2-3% of the volume lower bound, so most of the *remaining* room above it is small — a miner who
reimplements exact-completion search will reach roughly 1.14 and then grind for fractions.

**Per-stratum measurements:**

```
stratum   reference bins   baseline bins   stronger bins   volume bound   ratio_strong
small              74.87           74.87           65.87          64.00         1.1367
mid               109.77          109.77           96.19          94.00         1.1412
large             145.70          145.70          127.83         125.00         1.1397
```

**Axes deliberately held back from launch rounds:** item counts above 450, non-triplet (uniform) size families, and bin capacities other than 1000. Those are the unseen regions that later reveal whether a leader generalised or fitted the triplet structure.

## 5. Threat-model questionnaire

**Attack the referee instead of the task.** Every player response goes through a single boundary
function that validates type, dtype kind, dimensionality, finiteness, integrality, duplication
and range, and returns a *reason string* rather than raising. `dtype.kind in "biuf"` is used
rather than `np.issubdtype(..., np.number)`: `timedelta64` subclasses `signedinteger` and passes
the latter, then raises on `np.floor`. That is a bug the legacy verifier had; the fix is carried
forward here and is asserted by the `timedelta dtype` case in `tests/run_local.py`, which scores
0.0000 without touching the referee. Range is checked *before* `astype`, because a `uint64` near
its maximum wraps silently into a plausible in-range index.

**Fail profitably.** Every failure path resolves to ratio 0.0 for that task: player fault,
transport exception, malformed response, infeasible answer. The player call is wrapped in
`except PlayerError` *and* a broad `except Exception`, because an exception escaping `play_game`
would be a referee failure charged to the designer rather than to the submission — which would
make crashing the scorer pay better than answering badly. A submission that raises scores exactly
0.0000, verified below.

**Exploit the aggregation.** All 200 tasks are required and a rejected task contributes 0.0 rather
than dropping out of the denominator, so banking easy tasks and failing hard ones strictly loses.
Per-task ratio is clamped at 5.0 so no single task can carry the mean.

**Reach the answer without solving.** The submission runs in a separate sandbox from the referee and sees only the item sizes, the
bin capacity and the conflict edge list for the task in front of it. The reference packing is
computed referee-side and never transmitted; neither is the volume lower bound, the round seed
or anything derived from it. The per-task record carries conditions and the two bin counts, and
nothing that narrows a future round's draws. Item indices are shuffled after generation, so the
planted perfect packing cannot be read off the index order — without that shuffle the whole
competition would be a formatting exercise.

**Degenerate solutions.** Measured over the full 200-task fixture:

```
baseline (shipped)   raw_score   1.0000   scored 200/200
stronger (headroom)  raw_score   1.1392   scored 200/200
empty                raw_score   0.0000   scored   0/200
constant             raw_score   0.0000   scored   0/200
all one bin          raw_score   0.0000   scored   0/200
random-ish           raw_score   0.0000   scored   0/200
malformed            raw_score   0.0000   scored   0/200
nan                  raw_score   0.0000   scored   0/200
wrong length         raw_score   0.0000   scored   0/200
duplicates           raw_score   0.0000   scored   0/200
out of range         raw_score   0.0000   scored   0/200
timedelta dtype      raw_score   0.0000   scored   0/200
raises               raw_score   0.0000   scored   0/200
```

Every degenerate case scores exactly 0.0000 and none of them crashes the referee. The
`raises` case is the important one: it is a submission that throws on every task, and it
resolves to 200 scored zeros rather than an exception out of `play_game`. "random-ish"
(items cycled over three bins) is infeasible on capacity for every task, so it is rejected
rather than scored low — there is no partially-credited degenerate answer in this
competition, because any feasible packing is a real attempt.

**Layer-2 screen: not needed.** `artifact_type: code` is used because the solution space is
algorithmic rather than a model artifact, but the attack surface is bounded by the sandbox (no
egress, 2 CPU, 2 GiB) plus the Layer-1 AST screener with `socket` and `subprocess` added to the
forbidden modules. There is nothing in the player sandbox worth reaching.

## 6. GPU justification

Not applicable — `process_type: cpu`, `gpu_count: 0`.

## 7. What happens next

Blocking before onboarding: **image digests are placeholders.** They fill in after the first
tagged release builds and pushes both images via `.github/workflows/release.yml`, which also
produces the cosign signature the platform verifies. `apex-dev screen` reports exactly these two
findings and nothing else, and will pass once the digests are real.

**Known weaknesses, stated plainly:**

- **The shipped baseline ties the reference exactly, on every task (1.0000).** The reference is
  first-fit-decreasing plus two bin-elimination passes; on triplet sizes the elimination pass
  never finds a legal rehoming, so it degenerates to plain FFD, which is what the baseline is.
  The reference is therefore weaker than it looks on paper. It is still a real algorithm and the
  right denominator, but a maintainer should not read "baseline = 1.0000" as evidence that the
  reference is doing work.
- The optimum is known by construction (n/3 bins). A sufficiently good solver converges on it
  and the leaderboard saturates near ratio 1.17; the competition has a finite lifetime measured
  in how long it takes someone to implement exact-completion search well.
- The instance family is narrow. Every task is a Falkenauer triplet instance, so a solution that
  hardcodes "look for triples summing to 1000" wins without generalising. The held-back axes
  above exist to detect exactly that, but they are not in the launch rounds.
