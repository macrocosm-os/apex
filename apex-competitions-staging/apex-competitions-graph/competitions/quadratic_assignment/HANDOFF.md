# Competition Onboarding Manifest: `quadratic_assignment`

## 1. Goal statement & alignment plan

**What a winning solution should be:** a layout search that reasons about *pairwise
structure* — one that can see that moving a single facility is only worth what the whole
layout around it pays, and that can climb out of a local optimum it has walked into. A
winner should be the kind of method you would reach for on any quadratic placement problem
(chip floorplanning, keyboard layout, hospital department siting, dataflow mapping), not a
constant tuned to one instance family.

**Checks derived from it:**

1. A winner's margin should hold across all three strata (tight/mid/wide), not come from one.
2. A winner should beat the shipped reference, which already runs pairwise exchange to a
   local optimum — so beating it requires escaping local optima, not merely reaching one.
3. Per-task ratios should be broadly distributed, not one spiked task carrying the mean.

**Secondary diagnostics, tracked and not ranked on:** per-stratum mean ratio, the spread of
per-task ratios, and the fraction of tasks where the submission ties the reference exactly
(a cluster at exactly 1.000 suggests the reference algorithm was reimplemented rather than
improved on).

## 2. Deliverables

| Item | Where |
|---|---|
| `spec.yaml` | `competitions/quadratic_assignment/`, `apex.competition.v1`, kind `solo`, `process_type: cpu` |
| Player image | `player/` — gym_v1 server, submission at `/app/submission.py` |
| Referee image | `referee/` — instance generation, reference solver, scoring |
| `input_schema` | `input.schema.json`, fixture at `fixtures/input.json` (200 tasks) |
| Baseline submission | `player/submission.py` — scores 0.4715, > 0 as required |
| Adversarial set | `tests/adversarial/` + `tests/run_local.py` — all must score 0 |
| Headroom/budget probe | `tests/budget_recheck.py` — the 2.5x-reference-budget re-measurement |
| Round generator | none; the platform-injected per-round seed is sufficient (see §4) |
| Layer-2 screen | none; the Layer-1 AST screener plus the sandbox is enough (see §5) |

## 3. Ops parameters

| Parameter | Proposed | Reason |
|---|---|---|
| `round_length_in_days` | 1 | CPU-cheap evaluation; fast turnaround keeps the field iterating |
| `submission_reveal_days` | 1 | Production default. These are published heuristics; no IP worth protecting |
| `baseline_raw_score` | 0.0 | See the caveat in §5: any valid permutation already earns ~0.41, but that is a property of the problem, not a defensible non-zero floor to pay for |
| `lower_is_better` | false | Score is mean ratio of reference cost to submitted cost; higher is better |
| `evaluate.timeout_s` | 900 | Worst case is miner-chosen: 200 tasks x 2500 ms deadline = 500 s if every call stalls, plus startup. Sits at ~58% of budget |
| `referee.timeout_s` | 1200 | Covers the same 500 s worst case plus instance generation, reference solving and 200 record writes, with margin for a throttled host |
| `submission_fee` | ~$1 | Platform default |

**Timeout arithmetic:** measured end-to-end referee time on 2 cores is **10.7 s for all 200
tasks** with a fast submission (the reference solver is 0.002 s at n=36 and 0.06 s at n=100).
The binding term is entirely the per-call deadline, not our work.

## 4. Round variation & evaluation sizing

**Sizing:** 200 tasks per evaluation, inside the guide's 100–400 band for CPU. Measured
across the fixture, the shipped baseline scores **0.4715** and a deliberately stronger
solver (converged exchange + simulated annealing + re-descent) scores **1.0154** — a
**headroom of 0.5439** against a 1% takeover threshold, so the signal is roughly fifty
times the decision boundary.

**Difficulty is stationary, conditions rotate.** The three strata (tight: n 36–60, 4–6 flow
clusters, 3% cross-cluster density; mid: n 64–100, 6–10 clusters, 5%; wide: n 108–138,
10–14 clusters, 8%) are held at fixed proportions — 70/70/60 of 200 — every round. What
rotates is the instance draw within each stratum, derived from the platform-injected `SEED`.
No round generator is needed because the conditions themselves are fixed in the spec and only
the draws move.

**Axes deliberately held back from launch rounds:** n above 150, non-square grids, asymmetric
flow matrices, and distance metrics other than Manhattan. These are the unseen regions that
will later reveal whether a leader generalised or fitted.

**One thing the maintainer should know:** the flow matrices are *clustered* and the distance
matrices come from a physical grid, on purpose. Uniform random flow and distance — the
textbook QAP instance — is close to degenerate: with no cluster structure, every permutation
is nearly as good as every other, the spread between a random layout and a good one collapses,
and the leaderboard measures noise. Three tracks in this programme have already died that way.
Headroom was measured on the structured generator *before* anything else in this package was
written.

## 5. Threat-model questionnaire

**Attack the referee instead of the task.** Every player response is normalised through a
single boundary function that validates type, dtype kind, dimensionality, length, finiteness,
integrality, range and permutation-ness, and returns a *reason string* rather than raising.
`dtype.kind in "biuf"` is used rather than `issubdtype(..., np.number)` — `timedelta64`
subclasses `signedinteger` and passes the latter, then raises on `floor`. Range is checked
*before* `astype`, because a `uint64` near its maximum wraps silently into a valid index. A
`timedelta64` submission is in the adversarial set and scores 0.0000.

**Fail profitably.** Every failure path resolves to ratio 0.0 for that task: player fault,
transport exception, malformed response, non-permutation. A submission that raises, that
stalls to the deadline, or that returns nothing scores exactly 0.0 — verified over the full
200-task fixture. `play_game` catches `PlayerError` *and* a broad `Exception` around the
player call, so a submission cannot convert its own failure into a referee failure (which the
platform charges to us, not to it).

**Exploit the aggregation.** All 200 tasks are required and a rejected task contributes 0.0
rather than dropping out of the denominator, so banking easy tasks and failing hard ones
strictly loses. Per-task ratio is clamped at 5.0 so no single task can carry the mean. A
zero-cost layout, which would divide by zero, is treated as a rejected task rather than as a
jackpot; it is unreachable on a generated instance anyway.

**Reach the answer without solving.** The submission runs in a separate sandbox from the
referee and sees only the flow and distance matrices it was handed for that task. The
reference permutation and its cost are computed referee-side and never transmitted. The
per-task record carries conditions (`n`, `cluster_count`, `inter_density`) and never the seed,
the reference permutation, or anything that narrows a future round's draws. All randomness
derives from the platform `SEED` through a BLAKE2b task RNG, so a miner cannot precompute an
instance it has not been given.

**Degenerate solutions.** Empty, constant, malformed, NaN, duplicate-index, out-of-range,
wrong-length, `timedelta64` and raising submissions all score **0.0000** against a baseline of
**0.4715**.

**The known weakness — the floor is not zero.** The identity permutation scores **0.4102** and
a fixed arithmetic shuffle scores **0.4090**, against a shipped baseline of 0.4715. That is
intrinsic to QAP: a random layout costs only about 2.4x a locally optimal one, so any valid
permutation collects ~0.41 for free, and the shipped construction heuristic is worth only
~0.06 above doing nothing. It is not an exploit — it cannot be pushed any higher without
actually solving — but it means the *bottom* of the leaderboard will be compressed around
0.41 and early rounds will not separate a lazy submission from a slightly-less-lazy one. The
top of the ladder is where the signal is: 0.41 to 1.02+ is a 2.5x spread.

**Is the headroom structural or a compute budget?** Re-measured with the reference given 2.5x
its budget (the converged layout perturbed and re-descended 1.5n extra times):
the stronger solver's ratio falls from **1.0239 to 0.9833** on the sampled tasks, i.e. the
boosted reference is 4.1% better than the shipped one. Because the baseline is scored against
the same reference, headroom scales by the same factor: **0.5439 becomes ~0.522**. So the
ladder from the baseline up to the reference — the bulk of the competition — is structural
and survives a 2.5x reference budget almost intact. **Candidly: the thin slice *above* 1.0 is
not.** My stronger solver beats the shipped reference by 2.4% but loses to the boosted
reference by 1.7%, which says the margin at the very top is partly bought with compute. The
shipped reference is run to convergence precisely so that more time buys it nothing on its own
axis; what the boost adds is restarts, which is the axis a strong miner also has. Expect the
leaderboard to be decided between roughly 1.00 and 1.15, not above 2.

**Layer-2 screen: not needed.** `artifact_type: code` is used because the solution space is
algorithmic rather than a model artifact, but the attack surface is bounded by the sandbox
(no egress, 2 CPU, 2 GiB, 900 s) plus the Layer-1 AST screener with `socket` and `subprocess`
added to the forbidden modules. There is nothing in the player sandbox worth reaching.

## 6. GPU justification

Not applicable — `process_type: cpu`, `gpu_count: 0`.

## 7. What happens next

Blocking before onboarding: **image digests are placeholders.** They fill in after the first
tagged release builds and pushes both images via `.github/workflows/release.yml`, which also
produces the cosign signature the platform verifies. `apex-dev screen` reports this and will
pass once the digests are real.

Verified locally: `apex-dev preflight` passes; `apex-dev screen` is down to the two
placeholder-digest errors; the full adversarial set runs over the 200-task fixture without a
single referee crash.
