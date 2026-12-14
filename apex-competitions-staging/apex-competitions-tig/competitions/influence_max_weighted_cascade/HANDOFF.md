# Competition Onboarding Manifest: `influence_max_weighted_cascade`


## 1. Goal statement & alignment plan

**What a winning solution should be:** a seed-selection method that estimates *marginal* spread cheaply and accurately — one that can
tell how much a candidate adds to what the chosen set already reaches, under a probability model
where popularity is a liability. A winner should be a method you would reach for on any
submodular coverage problem under uncertainty, not a degree ranking with a constant tacked on.

**Checks derived from it:**

1. A winner's margin should hold across all three strata, not come from one — see the
   per-stratum table in §4, where it currently does not for every competition in this family.
2. A winner should beat the shipped reference, DegreeDiscount, which already corrects for
   first-order overlap — so beating it requires looking past one hop.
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
| Baseline submission | `player/submission.py` — top-out-degree selection, scores **0.9968** |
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
| `lower_is_better` | false | Score is mean ratio of your spread to the reference's spread; higher is better |
| `evaluate.timeout_s` | 2400 | Worst case is miner-chosen: 200 tasks x 10 s deadline = 2000 s if every call stalls, plus startup |
| `referee.timeout_s` | 3000 | Covers the same worst case plus instance generation, the reference solver and 200 record writes, with margin for a throttled host |
| `submission_fee` | ~$1 | Platform default |

**Timeout arithmetic.** Measured referee-side work on 2 cores over the full 200-task fixture is
**37.6 s** with an instant submission — the binding term is the per-call deadline, not our
work. The binding cost is the referee's 128 live-edge samples per task (~0.15 s each). The stronger
solver takes about 7 s per task on two contended cores against a 10 s deadline, so a share of this
competition's headroom is a compute budget, not only an idea.

## 4. Round variation & evaluation sizing

**Sizing:** 200 tasks per evaluation, inside the 100-400 band for CPU work.

**Difficulty is stationary, conditions rotate.** The three strata are graph densities (mean out-degree 6 with k=10, 8 with k=10, 10 with k=15) with node counts sweeping 600-1200 inside each, held at fixed proportions 70/70/60 of 200 every round. What rotates between rounds is the
instance draw within each stratum, derived from the platform-injected `SEED` through a BLAKE2b
per-task RNG. No round generator is needed: the conditions are fixed in the fixture and only the
draws move.

**Measured headroom.** Over the full 200-task fixture:

```
baseline  (shipped, player/submission.py)   0.9968
stronger  (tests/stronger.py)               1.0495
headroom  (stronger - baseline)             +0.0527
```

Headroom is **+0.0527** over the full fixture — real, but it is not evenly spread. The sparse
stratum carries it (+0.0816); the thick stratum contributes essentially nothing (+0.0076), where
greedy on a solver's own Monte Carlo barely beats a degree ranking because the graph is dense
enough that most seed sets reach the same giant component. Treat the thick stratum as ballast,
not as signal.

**Per-stratum measurements:**

```
stratum   out-degree   k    reference spread   baseline   stronger   headroom
sparse         6        10              178.6     0.9968     1.0784    +0.0816
mid            8        10              168.3     0.9966     1.0280    +0.0314
thick         10        15              197.0     0.9916     0.9992    +0.0076

(subsample: 10 tasks per stratum. Full-fixture figures are in the block above.)
```

**Axes deliberately held back from launch rounds:** mean out-degree above 12 (measured dead: at degree 16 the stronger solver scored *below* DegreeDiscount), seed budgets above 30, graphs above 2000 nodes, and non-uniform random digraph families.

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

**Reach the answer without solving.** The submission runs in a separate sandbox from the referee and sees only the graph, its edge
probabilities and the seed budget. **The live-edge samples it is scored against never leave the
referee.** That is the load-bearing choice here: publishing them would convert the task into a
deterministic maximum-coverage problem on a known instance, which the reference solver's own
greedy already answers, and the competition would become an exercise in re-deriving the scorer.
The reference seed set is computed referee-side and never transmitted, and the per-task record
carries conditions, edge count and the two spreads, never the seed or the samples.

**Degenerate solutions.** Measured over the full 200-task fixture:

```
baseline (shipped)   raw_score   0.9968   scored 200/200
stronger (headroom)  raw_score   1.0495   scored 200/200
empty                raw_score   0.0000   scored 200/200   (legal, spreads to nobody)
constant             raw_score   0.0000   scored   0/200
first k              raw_score   0.6913   scored 200/200   (a genuine if poor attempt)
random-ish           raw_score   0.6897   scored 200/200   (a genuine if poor attempt)
too many             raw_score   0.0000   scored   0/200   (k + 5 seeds)
malformed            raw_score   0.0000   scored   0/200
nan                  raw_score   0.0000   scored   0/200
duplicates           raw_score   0.0000   scored   0/200
out of range         raw_score   0.0000   scored   0/200
timedelta dtype      raw_score   0.0000   scored   0/200
raises               raw_score   0.0000   scored   0/200
```

Every degenerate case scores exactly 0.0000 and none crashes the referee. Two notes. The `empty`
case is counted as *scored* 200/200 rather than rejected: an empty seed set is a legal answer that
spreads to nobody, so it earns 0.0 on merit. The `first k` and `random-ish` cases score ~0.69 —
genuine if poor attempts rather than degenerate exploits, and far enough below the 0.9968 baseline
that the gap between "picked something" and "picked well" is clearly visible. That gap is the
healthiest in this family.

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

- **One of three strata is dead.** The thick stratum (out-degree 10, k=15) shows +0.0076 headroom:
  within noise of zero. It contributes 60 of 200 tasks that mostly reward nothing. Either drop it
  or replace it with a sparser setting before launch.
- **Part of the headroom is compute, not insight.** The stronger solver needs ~160 Monte Carlo
  samples and ~7 s per task to show its margin; at 96 samples the same algorithm drops to about
  +0.018. A miner with a faster machine scores better for that reason alone, which is a weaker
  kind of competition than the bin-packing family.
- The reference, DegreeDiscount, is strong relative to the shipped baseline (top-degree) — the
  baseline scores 0.9968, so the *shipped* starting point is already within 0.3% of the yardstick.
  There is almost no credit for the first obvious improvement; the field starts near the bar.
- Spread is estimated, not exact. The score is the mean over 128 fixed live-edge draws, so a
  per-task ratio carries sampling noise of roughly 1-2%. Over 200 tasks that averages to ~0.1%,
  comfortably under a 1% takeover threshold, but a single task's record should not be read as a
  precise measurement.
