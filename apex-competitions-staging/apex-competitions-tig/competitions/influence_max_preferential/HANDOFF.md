# Competition Onboarding Manifest: `influence_max_preferential`

> **Read §4 and §7 before onboarding this one.** Headroom is positive (+0.0463) but the usable
> dynamic range is thin: an arbitrary seed set already scores 0.9483 against the reference. This is
> the weakest of the six ported competitions.


## 1. Goal statement & alignment plan

**What a winning solution should be:** a seed-selection method that reasons about *overlap between hubs* — that can tell when a second
hub mostly re-reaches what the first already covers. A winner should be a method you would reach
for on any coverage problem over a heavy-tailed degree distribution.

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
| Baseline submission | `player/submission.py` — top-out-degree selection, scores **0.9706** |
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
**55.1 s** with an instant submission — the binding term is the per-call deadline, not our
work. The binding cost is the referee's 128 live-edge samples per task. The stronger solver takes about
7 s per task on two contended cores against a 10 s deadline.

## 4. Round variation & evaluation sizing

**Sizing:** 200 tasks per evaluation, inside the 100-400 band for CPU work.

**Difficulty is stationary, conditions rotate.** The three strata are seed budgets (k = 25, 40, 60) at attachment 4 and uniform edge probability 0.10, with node counts sweeping 900-1500 inside each, held at fixed proportions 70/70/60 of 200 every round. What rotates between rounds is the
instance draw within each stratum, derived from the platform-injected `SEED` through a BLAKE2b
per-task RNG. No round generator is needed: the conditions are fixed in the fixture and only the
draws move.

**Measured headroom.** Over the full 200-task fixture:

```
baseline  (shipped, player/submission.py)   0.9706
stronger  (tests/stronger.py)               1.0169
headroom  (stronger - baseline)             +0.0463
```

Headroom is **+0.0463** over the full fixture and it is consistent across strata, rising with the
seed budget. It is not zero — the competition is not dead — but see the dynamic-range problem in
the degenerate-solution block below and in §7. The seed budget is the only lever that helped:
dropping the edge probability to 0.03 collapses headroom to +0.0010 (measured), because at low
probability the degree ranking *is* the greedy answer.

**Per-stratum measurements:**

```
stratum    k    reference spread   baseline   stronger   headroom
k25       25              290.3     0.9763     1.0155    +0.0392
k40       40              317.3     0.9685     1.0153    +0.0468
k60       60              353.5     0.9636     1.0177    +0.0541

(subsample: 10 tasks per stratum. Full-fixture figures are in the block above.)
```

**Axes deliberately held back from launch rounds:** edge probabilities below 0.05 (measured near-dead at 0.03), seed budgets above 80, attachment parameters above 8, and graphs above 2000 nodes.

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
baseline (shipped)   raw_score   0.9706   scored 200/200
stronger (headroom)  raw_score   1.0169   scored 200/200
empty                raw_score   0.0000   scored 200/200   (legal, spreads to nobody)
constant             raw_score   0.0000   scored   0/200
first k              raw_score   0.9513   scored 200/200   (a genuine if poor attempt)
random-ish           raw_score   0.9483   scored 200/200   (a genuine if poor attempt)
too many             raw_score   0.0000   scored   0/200   (k + 5 seeds)
malformed            raw_score   0.0000   scored   0/200
nan                  raw_score   0.0000   scored   0/200
duplicates           raw_score   0.0000   scored   0/200
out of range         raw_score   0.0000   scored   0/200
timedelta dtype      raw_score   0.0000   scored   0/200
raises               raw_score   0.0000   scored   0/200
```

Every malformed, duplicate, over-budget, non-finite, wrong-dtype and raising case scores exactly
0.0000 and none crashes the referee. **But the two non-degenerate controls are the problem.**
`random-ish` — a plain stride across the node indices, carrying no idea at all — scores **0.9483**
against a shipped baseline of 0.9706 and a stronger solver's 1.0169. The entire competition lives
in a band about 7 points wide, and roughly two thirds of what the best solver earns is available
to a submission that picks arbitrary nodes. The cascade saturates: at p = 0.10 on a scale-free
graph, almost any seed inside the giant component reaches most of what any other does.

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

- **The dynamic range is thin, and this is the headline weakness.** An arbitrary seed set scores
  0.9483; the best solver measured scores 1.0169. A miner who does nothing clever banks ~93% of the
  maximum. The incentive gradient is correspondingly weak, and small scoring noise is large
  relative to the differences being ranked.
- Headroom (+0.0463) is positive and consistent, so the competition is **not dead** — but it is the
  weakest of the six, and I would not launch it alone. If it ships, it should ship alongside
  `influence_max_community`, which is the same family done well (+0.0795, with `random-ish` at
  0.7931 instead of 0.9483).
- The parameter space was searched for a better setting and did not yield one: lowering the edge
  probability removes the saturation but also removes the headroom (+0.0010 at p=0.03), because
  without saturation hubs simply are the answer and DegreeDiscount finds them. High probability and
  low probability fail for opposite reasons. I could not close this.
- As with the rest of the family, part of the remaining headroom is a Monte Carlo compute budget
  rather than an idea.
