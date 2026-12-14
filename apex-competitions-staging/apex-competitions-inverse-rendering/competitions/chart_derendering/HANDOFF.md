# Competition Onboarding Manifest: `chart_derendering`

Archetype: **inverse rendering**. A procedural generator produces an artefact from ground
truth it keeps, renders it to a lossy observation, and the miner is asked to recover the
ground truth. The generator is the verifier.

The four properties that make the archetype worth having, and how this competition keeps them:

| Property | How it holds here |
|---|---|
| Ground truth is procedural, so unlimited and never leaked | Every chart is drawn from a table generated this round from the platform `SEED`. Nothing is loaded from disk or from a public corpus. |
| Verification is objective | The score is an arithmetic comparison between two tables. No judge model, no rubric, no human. |
| No public benchmark to wrap, so benchmark-maxing is impossible | Public chart-to-table benchmarks exist (ChartQA, DePlot's chart-to-table split, ChartAnchor and others) and this competition deliberately wraps none of them. Pre-training on them is a legitimate method; there is no held-out split here to overfit to, because the test set does not exist until the round starts. |
| The score is on a dimension the input does not contain | The input is pixels. The score is numbers in the units of a y axis. No pixel is scored. |

## 1. Goal statement & alignment plan

**What a winning solution should be:** something that can look at an unfamiliar chart and
recover the table that produced it — how many series, what they are called, how many points
each has, and what the numbers are in the units the chart is actually drawn in. A winner
should transfer to a chart style it has never seen, because the style of every chart in a
round is drawn at random and no style repeats.

**Checks derived from it:**

1. A winner's margin should hold across all four strata (bars, lines, scatter, log axes),
   not come from one.
2. A winner should move the recorded *content* component, not only the structure one: a
   submission can reach roughly a quarter of the available credit without recovering a single
   calibrated value, and should not stop there.
3. Per-task ratios should be broadly distributed, not one spiked task carrying the mean.

**Secondary diagnostics, tracked and not ranked on:** per-stratum mean ratio, the recorded
`submitted_structure` and `submitted_content` split per task, and the spread of per-task
ratios.

## 2. Deliverables

| Item | Where |
|---|---|
| `spec.yaml` | `apex.competition.v1`, kind `solo`, `process_type: cpu` |
| Player image | `player/` — gym_v1 server, submission at `/app/submission.py` |
| Referee image | `referee/` — chart generation, ground-truth tables, scoring |
| `input_schema` | `input.schema.json`, fixture at `fixtures/input.json` (150 tasks) |
| Baseline submission | `player/submission.py` — scores 0.1753, > 0 as required |
| Adversarial set | `tests/adversarial/` (documented) + `tests/run_local.py` |
| Round generator | none; the platform-injected per-round seed is sufficient (see §4) |
| Layer-2 screen | none; the Layer-1 AST screener plus the sandbox is enough (see §5) |

## 3. Ops parameters

| Parameter | Proposed | Reason |
|---|---|---|
| `round_length_in_days` | 1 | Evaluation is cheap on the referee side; fast turnaround keeps the field iterating |
| `submission_reveal_days` | 1 | Production default |
| `baseline_raw_score` | 0.0 | The first scoring submission becomes the de facto floor. Nothing here is worthless-but-valid |
| `lower_is_better` | false | Score is mean ratio to the reference; higher is better |
| `evaluate.timeout_s` | 3600 | Worst case is miner-chosen: 150 tasks × 20 000 ms deadline = 3000 s if every call stalls, plus startup |
| `referee.timeout_s` | 4200 | The same 3000 s worst case plus the referee's own work and 150 record writes |
| `submission_fee` | ≈$1 | Platform default |

**Timeout arithmetic, measured.** The referee's own work — generating 150 charts with
matplotlib, building 150 reference tables and scoring 150 responses — is **31.3 s on 2
cores** (the `malformed` sweep, which runs the full generator and scorer with no player
work). That is **0.7% of the 4200 s referee budget** and 1% of the player budget. The binding
term is entirely the per-call deadline, not our work.

**The 20-second per-task deadline is the real ops decision.** It is long for a CPU
competition and it is what makes the round length 3000 s in the worst case. It is set there so
that the deadline does not by itself rule any approach in or out — a tight deadline would be a
method choice disguised as an ops parameter.

## 4. Round variation & evaluation sizing

**Sizing: 150 tasks.** This is the guide's floor for GPU/model-shaped work rather than the
100–400 CPU band, because the expected solution is model-shaped even though the sandbox is
CPU-sized (see §6). Measured across the fixture the baseline scores 0.1753 and a probe
granted axis calibration scores 1.3053 — the signal is two orders of magnitude above a 1%
takeover threshold.

**Difficulty is stationary, conditions rotate.** Four strata are held at fixed proportions
every round: 54 bar-family tasks, 48 line, 30 scatter, 18 log-axis. What rotates is the data,
the labels, the palette, the font, the gridlines, the tick rotation, the legend placement and
the tick formatting, all derived from the platform-injected `SEED`. No round generator is
needed because the conditions are fixed in the fixture and only the draws move.

**The reference extractor is a normaliser, not a target — and this is the design decision
most worth arguing with.** It is built by degrading the ground-truth table (label characters
dropped, values jittered by 2.2% of the axis span, a series occasionally dropped or
truncated) rather than by reading the image. Two honest reasons and one honest cost:

- A short dependency-free extractor written by us would be a weak bar that a lookup table
  could clear, and a strong one would *be* the competition.
- Degrading a known table gives a denominator that is stable round to round, reproducible
  from the seed, and expressed in the same axis-relative units the submission is judged in.
- The cost: the denominator is **not achievable by any known method today**. It sits at mean
  quality 0.7811, so a perfect extraction scores about 1.28 and the baseline scores 0.1753.
  The ratio is therefore a *normaliser*, not a "fraction of a reachable bar". Anyone reading
  the leaderboard should read 1.0 as "as good as a 2%-error oracle", not as "solved".

**Axes deliberately held back from launch rounds:** pie and area charts, charts with broken
axes or inset panels, dual y axes, error bars, more than five series, and point counts above
12. These are the unseen regions that will later reveal whether a leader generalised.

**One thing the maintainer should know:** an earlier revision of the scoring gave a flat 25%
of each task's credit to "structure" (series count and point count) independently of content.
That was wrong. A submission returning one constant series of six values scored 0.248 against
a baseline of 0.341 — a fixed guess was within 30% of a real extractor, because structure
credit is free on single-series tasks. The fix was to fold point count into the per-pair match
score at weight 0.04 and add a scale-invariant **shape** term at 0.23, which a constant series
cannot earn because a flat series has no shape. The same constant submission now scores
0.0516 against a baseline of 0.1753.

## 5. Threat-model questionnaire

**Attack the referee instead of the task.** Every response goes through `normalise_table`,
which validates container type, per-series type, dtype kind, dimensionality, length, finiteness
and magnitude, and returns a *reason string* rather than raising. `dtype.kind in "biuf"` is
used rather than `issubdtype(..., np.number)` — `timedelta64` subclasses `signedinteger` and
passes the latter, then raises on the arithmetic. Magnitude is range-checked before any
arithmetic, because a value near the float64 maximum becomes an infinity inside the error
computation. Series count and point count are capped (32 / 256) so a pathological reply cannot
make the O(m·k) assignment expensive. The scoring call itself is additionally wrapped, so a
response that survives normalisation and still breaks scoring is a zero for the task, not a
dead round.

**Fail profitably.** Every failure path resolves to ratio 0.0 for that task: player fault,
transport exception, malformed response, scoring failure. A submission that raises, that
stalls to the deadline, or that returns nothing scores exactly 0.0 — measured, not assumed.

**Exploit the aggregation.** All 150 tasks are required and a rejected task contributes 0.0
rather than dropping out of the denominator, so banking easy tasks and failing hard ones
strictly loses. Per-task ratio is clamped at 5.0 so no single task can carry the mean. The
denominator is the reference quality, which is bounded below by construction.

**Reach the answer without solving.** The submission runs in a separate sandbox from the
referee and sees only a base64 PNG per task. There is no ground truth in the player sandbox,
no axis limits, no series count, no magnitude hint — the task conditions themselves are never
transmitted to the player, only to the referee. The per-task record written to `/data/history/`
carries conditions and never the seed or anything that narrows a future round's draws.

**Guess the generator.** A miner who reads this repository knows the generator's shape: the
word lists for labels and categories, the five palettes, the three font families, the value
model (level + trend + seasonality + noise, rounded to 2–5 significant figures). **This is a
real and unclosed exploit surface.** A submission can restrict its label guesses to the known
24-word series vocabulary and its value guesses to the known rounding grid, and that is worth
something — label credit is 0.18 of a pair, and the rounding grid narrows the numeric search.
It is not closable while the generator ships in a public repository, and we judged a secret
generator worse: nobody could then tell whether the competition was well posed. Mitigation
available if it becomes a problem: move the word lists and the value model into a
referee-image-only module not committed to the repo, and rotate them per round. Not done now,
because the exploit is bounded (0.18 of the credit, and only if the chart's actual label is
guessed, which still needs the image).

**Degenerate solutions.** Measured over the full 150-task fixture at seed 12345:

| Submission | raw score |
|---|---|
| baseline (shipped) | **0.1753** |
| random-ish (fixed 5-point ramp) | 0.0670 |
| constant (one flat 6-point series) | 0.0516 |
| duplicates (same series five times) | 0.0447 |
| echoes the input back | 0.0330 |
| maximal (32 series × 256 zeros) | 0.0022 |
| empty / malformed / NaN / out of range / wrong types / raises | 0.0000 |

The baseline is 2.6× the strongest degenerate submission. That margin is thinner than one
would like and it is thin for an honest reason: the shipped baseline is *also* mostly a
structure recogniser — it recovers the outline of a table and almost none of its units. The gap
between 0.175 and 1.305 is where the competition actually lives.

**Layer-2 screen: not needed.** `artifact_type: code` with `max_size_mb: 32` — large enough
that a compact model artifact can be embedded in the submission file, which is deliberate
(see §6). The attack surface is bounded by the sandbox (no egress, 2 CPU, 2 GiB) plus the
Layer-1 AST screener with `socket` and `subprocess` added to the forbidden modules.

## 6. GPU justification — and the honest compromise

The shipped spec is `process_type: cpu`, `gpu_count: 0`, `cpu_limit: 2`, `mem_limit: 2Gi`.

That is **not** what this competition wants. It wants a GPU. Here is why it does not have one:

`apex-dev screen` calls `load_spec()` with the default env, which is `stage`, and the stage
ceilings are `cpu_limit 2 / mem 2Gi / gpu: False`. A GPU-sized spec therefore fails `screen`
outright, not with a placeholder-digest finding but with `invalid_spec`. Verified:

```
$ apex-dev preflight --spec <gpu-variant>.yaml --env prod
✓ spec valid: chart_derendering v0.1.0 (kind=solo, env=prod)
✓ preflight passed
$ apex-dev preflight --spec <gpu-variant>.yaml --env stage
✗ spec invalid:
resources.cpu_limit 4 exceeds stage ceiling 2
```

The brief requires `screen` to come back with nothing but the two placeholder-digest errors,
so the shipped spec is stage-sized. To activate on a prod GPU pool, change exactly four lines
and preflight with `--env prod`:

```yaml
process_type: gpu          # was: cpu
resources:
  cpu_limit: 4             # was: 2
  mem_limit: 4Gi           # was: 2Gi
  gpu_count: 1             # was: 0
```

**What is lost at the stage size, stated plainly.** The player image ships `numpy`, `pillow`
and `onnxruntime`, and the submission may be 32 MB. On 2 CPU cores with no GPU, that admits
classical image processing and a small embedded model running on CPU; it does not admit a
large model. The competition is still well posed — the baseline, the degenerate set and the
headroom probe were all measured in exactly this configuration — but the strongest methods
available to the field are narrower than the problem deserves. **If this competition is
onboarded at the stage size, say so to miners.** If it is onboarded on prod with a GPU, the
20-second deadline and the 150-task count were chosen with that in mind and need no change.

## 7. Headroom — the real number

Measured on the full 150-task fixture at seed 12345:

| | raw score |
|---|---|
| baseline (shipped) | 0.1753 |
| probe, 2.0%-of-span error on every value | 1.0898 |
| probe, 0.5%-of-span error on every value | 1.3053 |

**Headroom = 1.3053 − 0.1753 = 1.1300**, or 0.9145 against the looser probe.

**What the probe is, exactly.** It is handed the true table and adds gaussian noise scaled to
the axis span; it does not look at the image at all. It is therefore an **upper-bound probe**,
not an achievable-today submission, and it measures one specific thing: *what it is worth to
recover a series in the chart's own units rather than only its shape*. A submission that lands
every value within 2% of the axis span scores about 1.09. Nobody has built that here, and this
document should not be read as claiming otherwise.

This manifest deliberately does not say how that should be done. The method is the competition,
and naming a favoured one would narrow the search space for free.

The honest summary: headroom is **structural, not a compute budget**. The gap is not "run the
baseline longer" — the baseline cannot produce a calibrated number at all, by any amount of
compute — and the 1.13 gap is the whole value of closing that.

## 8. What happens next

Blocking before onboarding: **image digests are placeholders.** They fill in after the first
tagged release builds and pushes both images via `.github/workflows/release.yml`, which also
produces the cosign signature the platform verifies. `apex-dev screen` reports this and will
pass once the digests are real.

Not blocking, but worth a decision before launch: §6 (stage vs prod sizing) and the generator
disclosure in §5.
