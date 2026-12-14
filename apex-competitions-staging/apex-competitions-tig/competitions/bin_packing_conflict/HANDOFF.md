# Competition Onboarding Manifest: `bin_packing_conflict`

> **Read §4 and §7 before onboarding this one.** The conflict dimension that distinguishes it from
> `bin_packing_triplet` is measurably almost inert at the densities shipped: the achievable gap is
> the same in both. It is defensible to launch, but it is close to a duplicate.


## 1. Goal statement & alignment plan

**What a winning solution should be:** a packing heuristic that reasons about *exact completions under a compatibility constraint* —
that can ask which mutually compatible items together close a bin with no slack. A winner should
be a method you would reach for whenever grouping is constrained (VM placement with anti-affinity,
shift assembly with conflicts), not something tuned to one density.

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
**4.9-7.8 s** with an instant submission — the binding term is the per-call deadline, not our
work. The conflict check walks the sparse edge list rather than the dense matrix, which is what a hostile submission could otherwise make expensive.

## 4. Round variation & evaluation sizing

**Sizing:** 200 tasks per evaluation, inside the 100-400 band for CPU work.

**Difficulty is stationary, conditions rotate.** The three strata are conflict densities (0.03, 0.15, 0.45) with item counts sweeping 300-420 inside each, held at fixed proportions 70/70/60 of 200 every round. What rotates between rounds is the
instance draw within each stratum, derived from the platform-injected `SEED` through a BLAKE2b
per-task RNG. No round generator is needed: the conditions are fixed in the fixture and only the
draws move.

**Measured headroom.** Over the full 200-task fixture:

```
baseline  (shipped, player/submission.py)   1.0000
stronger  (tests/stronger.py)               1.1394
headroom  (stronger - baseline)             +0.1394
```

Headroom is **+0.1394**, structural, and essentially identical to the plain triplet competition.
That identity is the finding: across a fifteen-fold change in conflict density the reference needs
140.0 -> 141.0 bins and the stronger solver 122.8 -> 124.1. **Random conflicts at these densities
barely constrain the problem**, because with ~140 open bins there is almost always some bin an
item may legally join; what sets the bin count is the size distribution, not the conflict graph.

**Per-stratum measurements:**

```
stratum   density   reference bins   stronger bins   volume bound   ratio_strong   conflict edges
sparse      0.03           140.04          122.83         120.00         1.1402            1953
mid         0.15           140.26          122.91         120.00         1.1410            9758
dense       0.45           141.00          124.07         120.00         1.1364           29336
```

**Axes deliberately held back from launch rounds:** densities above 0.60, structured (rather than uniform) conflict graphs, and item counts above 450. Measured behaviour above 0.60: headroom falls to +0.088 at density 0.75, +0.049 at 0.85 and +0.015 at 0.92, as the constraint starts to dictate the packing for both solvers. That regime is excluded deliberately — it makes the competition harder and *less* rewarding at the same time.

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
stronger (headroom)  raw_score   1.1394   scored 200/200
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

- **The conflict dimension is close to inert.** Measured over the full fixture, this competition's
  headroom (+0.1394) is within 0.0002 of `bin_packing_triplet`'s (+0.1392), and the reference bin
  count moves by less than 1% across a fifteen-fold density change. A miner who solves
  `bin_packing_triplet` has, for practical purposes, solved this one too. If the intent was three
  genuinely different problems, this is the one to reconsider — merging it into the triplet
  competition as an extra stratum would lose almost nothing.
- The same ceiling applies as in the triplet competition: the stronger solver is within 2-3% of
  the volume bound, so the usable range above it is small.
- **The shipped baseline ties the reference exactly (1.0000) on every task,** for the same reason
  as in the triplet competition: the reference's bin-elimination polish never fires on these
  instances, so it reduces to the FFD the baseline already does.
