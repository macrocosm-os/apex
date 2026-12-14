# Competition Onboarding Manifest: `squares_in_squares_n10`

> ## Read this first: this is a record chase, not an optimisation competition
>
> **The problem instance is identical in every task, in every round, forever.** The packing problem is a
> fixed mathematical object. There is no instance distribution, no difficulty rotation and nothing
> for the round seed to vary. A round's 200 "tasks" are **restarts against the same instance**, not
> distinct problems, and the only thing that changes between them is a nonce a submission may seed
> its own RNG from.
>
> Three consequences the platform team must price in before onboarding:
>
> 1. **It will converge and then stall, permanently.** Scores climb toward the best solution anyone
>    can find and then stop. Once an incumbent sits at the best known result, no one can beat it by
>    the 1% raw-score takeover margin, possibly forever — and on some of these boards *provably*
>    forever, because the ceiling is a theorem.
> 2. **The rational submission is a hardcoded constant.** Search done offline is unbounded; search
>    done inside the 2000 ms per-task deadline is not. A miner who finds a good solution once will
>    embed it as a literal and return it on every task, scoring identically every time. The
>    evaluation is a *verification* harness, not a search harness, and nothing in this design
>    changes that. The 200-task count therefore buys no statistical power here; it is set at 200
>    only because the platform guide asks for 100-400.
> 3. **Emission policy for a stalled board is an OPEN QUESTION for the platform team.** This design
>    does not answer it. A board whose top score cannot change is still paying out every round. The
>    options we can see — decay emissions on a stalled board, retire the competition at its ceiling,
>    require a strict improvement to hold the top slot, or accept it as the cost of an open-problem
>    board — are all policy, not competition design, and the choice is not ours to make.
>
> **Verdict for this competition: DEAD ON ARRIVAL as a research board.**
>
> The shipped reference *is* the proved optimum. The maximum attainable raw score is exactly 1.000
> and it is reached by a closed-form construction that takes ten lines. The board hits its
> permanent ceiling as soon as one miner writes it down, and no takeover is possible afterwards,
> ever, because no better packing exists.
>
> This was picked as one of the two squares tracks with the most headroom, which it is — n=5 is
> also proved optimal and equally dead. The honest conclusion is that only n=17 of the three
> candidate tracks has any research content at all. Ship n=10 as a calibration board or not at all.

## 1. Goal statement & alignment plan

**The task:** place 10 unit squares at free rotations so that no two overlap and the smallest axis-aligned square containing them all is as small as possible.

**What a winning solution should be:** a solver that genuinely finds good solutions to this
problem — by search, by construction, or by reproducing a published record. There is no
generalisation story available here and we will not pretend otherwise: there is one instance, so
"did it generalise" is not a question this board can ask. What it can ask is whether the submitted
object is correct, which the referee checks exactly.

**Checks derived from it:**

1. The submitted object must verify. Exact separating-axis test on every pair, with any residual interpenetration rescaled away before measurement (see section 5).
2. The score must be a property the referee *measures*, never one the submission *claims*.
3. A submission that fails, stalls or returns garbage must score zero, not be dropped.

**Secondary diagnostics, tracked and not ranked on:** the best single result across the round
(`best_submitted_*` in the result metadata), the spread of per-task ratios, and the fraction of
tasks that tie the reference exactly. A flat line at exactly 1.000 across all 200 tasks is the
signature of a hardcoded constant, which is expected here rather than suspicious.

## 2. Deliverables

| Item | Where |
|---|---|
| `spec.yaml` | `competitions/squares_in_squares_n10/spec.yaml`, `apex.competition.v1`, kind `solo`, `process_type: cpu` |
| Player image | `player/` — gym_v1 server, submission at `/app/submission.py` |
| Referee image | `referee/` — instance, feasibility rule, reference solver, scoring |
| `input_schema` | `input.schema.json`, fixture at `fixtures/input.json` (200 tasks) |
| Baseline submission | `player/submission.py` — the axis-aligned ceil(sqrt(n)) = 4 grid, side 4.000000; scores **0.92678** |
| Adversarial set | `tests/run_local.py` — all score 0.0000, none crashes the referee |
| Round generator | none; there is nothing to generate (see the banner above) |
| Layer-2 screen | none; the Layer-1 AST screener plus the sandbox is enough (see section 5) |

## 3. Ops parameters

| Parameter | Proposed | Reason |
|---|---|---|
| `round_length_in_days` | 1 | CPU-cheap evaluation. See the banner: on a stalled board, a short round means paying out an unchanged result more often, which is exactly the policy question above |
| `submission_reveal_days` | 1 | Platform default. Note that revealing a record decomposition/packing/clique hands it to every other miner, after which the board is permanently tied at that value |
| `baseline_raw_score` | 0.0 | The first scoring submission becomes the de facto floor |
| `lower_is_better` | false | Raw score is a mean ratio to the reference; higher is better. Note that the underlying objective is lower-is-better; the referee inverts it, so the spec's `lower_is_better: false` is correct |
| `evaluate.timeout_s` | 900 | Worst case is miner-chosen: 200 tasks x 2000 ms deadline = 400 s if every call stalls, plus startup. Sits at ~45% of budget |
| `referee.timeout_s` | 1200 | Covers the same 400 s worst case plus under 1 ms of one-time setup and 200 record writes, with margin for a throttled host |
| `submission_fee` | platform default | Nothing competition-specific |

**Measured referee cost.** One-time setup (instance build plus the reference solver) is
under 1 ms; it is `functools.lru_cache`d so it cannot be paid twice in one process. Per-task
referee work is about 1 ms (separating-axis over every pair). The binding term is entirely the per-call deadline, not our work.

**The shipped baseline fits the deadline:** the grid construction is a few microseconds per task.

## 4. Round variation & evaluation sizing

**Sizing:** 200 tasks per evaluation, inside the guide's 100-400 band for CPU.

**There is no round variation, and this section cannot pretend otherwise.** The standard pattern —
hold conditions fixed, rotate the draw within them — does not apply, because there are no
conditions to rotate and no draw to make. Every task in `fixtures/input.json` carries the same
conditions and differs only in its `restart` index and `task_name`. The platform-injected `SEED`
feeds exactly one thing: a per-task 63-bit nonce, via BLAKE2b, handed to the submission as a
legitimate round-specific source of randomness for restarting a search.

**Rule 4 (conditions, never seeds) is respected, and is nearly vacuous here.** The round input
carries no seed and no generator input, and the referee derives all of its randomness from `SEED`.
But there is no hidden instance to protect: the instance is a published mathematical object, so
"a miner who can predict the seed can precompute" has no force — a miner can precompute anyway,
and will. The nonce is safe to hand over *because* the instance is public. **Do not copy this
nonce-in-the-observation pattern into a competition with a hidden instance.**

**Scoring.** Each task scores `reference_side / submitted_side` (lower side is better, so the ratio inverts), clamped at 5.0; the raw score is the mean over all
200 tasks. Every task counts in the denominator — a rejected, failed or malformed task contributes
0.0 rather than dropping out, so banking easy tasks and failing the rest strictly loses. Nothing in
the score is measured in wall-clock time; `deadline_ms` and `timeout_s` are boundaries only.

**Measured scores on the 200-task fixture (`tests/run_local.py`, seed 12345):**

| Submission | raw score |
|---|---|
| shipped baseline (the axis-aligned ceil(sqrt(n)) = 4 grid, side 4.000000) | **0.92678** |
| reference (side 3 + 1/sqrt(2) = 3.707107) | 1.00000 |
| strongest submission we could write | 1.00000 — the optimal construction itself; there is provably nothing stronger |
| every adversarial submission | 0.00000 |

**Headroom, honestly.**

- From the shipped baseline to the reference: **+0.07322**. Real, and worth one takeover.
- From the reference to the best result known to humanity: ****+0.00000** — *zero: the reference is the proved optimum***.
- From the shipped baseline to the best result known to humanity: ****+0.07322****.

The second number is the one that matters, and it is zero. Nothing a miner can do takes this
board above 1.000, because 1.000 is a theorem. The first number is real but is spent once.

## 5. Threat-model questionnaire

**Attack the referee instead of the task.** Every player response goes through a single boundary
function that validates type, dtype kind, dimensionality, shape, finiteness, integrality,
duplication and range, and returns a *reason string* rather than raising. `dtype.kind in "biuf"` is
used rather than `issubdtype(..., np.number)` — `timedelta64` subclasses `signedinteger`, passes
the latter, then raises on the first `floor` or float operation. Range is checked *before* any
`astype`, because a `uint64` near its maximum wraps silently into a valid-looking index.

**Fail profitably.** Every failure path resolves to ratio 0.0 for that task: player fault,
transport exception, malformed response, infeasible answer. The player call is wrapped in both
`except PlayerError` and a broad `except Exception`, because an exception escaping `play_game`
would be a referee failure charged to the designer rather than to the submission — which would make
crashing the scorer pay better than answering badly. Verified: empty, constant, random placements, all-coincident, malformed type, NaN, duplicate placements, out-of-range coordinates, wrong shape, huge angles and a submission that raises all score 0.0000 and
none crashes the referee.

**Exploit the aggregation.** All 200 tasks are required and a rejected task contributes 0.0 rather
than leaving the denominator. Per-task ratio is clamped at 5.0 so no single task can carry the
mean. The denominator is the reference objective, computed once referee-side and bounded below by
construction.

**Reach the answer without solving it.** The submission runs in a separate sandbox and sees only
the observation: the number of squares, the overlap tolerance, the coordinate and angle caps, the restart index and the nonce. No reference solution, no reference value and no record is ever
transmitted. The per-task record written to `/data/history/` carries conditions and the nonce's
effects but never the seed.

Note what is *not* a threat here: precomputation. A submission that hardcodes a known record is
playing the game as designed, not exploiting it. See the banner.

**Carrying state between tasks is legitimate and expected.** The player image is one process for
the whole evaluation, so a submission can cache its graph, cache its answer, or keep a running best
across tasks. The shipped baseline does exactly this, and the stronger solver we measured does too.
This is not an exploit — it is the only sensible way to spend a 200-restart budget on one instance.

**Tolerance and exactness.** **The tolerance is closed by construction, not by choosing a number.** The obvious attack on a
packing competition is to exploit a loose feasibility epsilon: submit a packing that overlaps by
just under the tolerance and claim a container it does not fit in. This referee does not pay for
that. Before measuring, it *rescales any layout that is not feasible at exact arithmetic*:

a layout with any interpenetration left in has its centres spread by the smallest factor that separates every pair on some axis, and is measured after that. Scaling centres leaves the squares unit sized and the angles untouched, so it is a pure measurement correction.

So interpenetration costs exactly what it bought, and the epsilon is worth nothing. The tolerance
survives only as the outright rejection threshold, so that a layout which is genuinely wrong is
thrown out rather than silently rescaled into a bad score.

Measured, on the reference packing shrunk by 4.9e-10 (just inside the tolerance):

| | value |
|---|---|
| reference, measured | 3.707106781186547 |
| shrunk, measured naively (what a loose verifier would pay) | 3.707106779860065 |
| gain a loose verifier would have paid | +1.33e-09 |
| shrunk, measured by this referee | 3.707106781186547 (rescale 1.000000000490) |

The defended measurement returns the reference value exactly, i.e. the attack gains **zero**. Shrinking
by 9.99e-10 — still under 1e-9 — is rejected outright, and so is anything larger.

Two further points on exactness. The submission never states its own side: the referee
measures it from the geometry, so there is no claim to falsify, only geometry to check. And
coordinates are range-checked (|x|, |y| <= 1e6 and |theta| <= 1e4, with theta wrapped into [0, 2pi) before any trigonometry — cos(1e6) has already lost ten significant figures, and a feasibility rule evaluated at that precision is not a feasibility rule) *before* any arithmetic that could lose precision.

**Degenerate solutions.** empty, constant, random placements, all-coincident, malformed type, NaN, duplicate placements, out-of-range coordinates, wrong shape, huge angles and a submission that raises — all 0.0000, against a baseline of 0.92678.

**Layer-2 screen: not needed.** `artifact_type: code` is right because the solution space is
algorithmic, and the attack surface is bounded by the sandbox (no egress, 2 CPU, 2 GiB, 900 s) plus
the Layer-1 AST screener with `socket` and `subprocess` added to the forbidden modules. There is
nothing in the player sandbox worth reaching.

## 6. GPU justification

Not applicable — `process_type: cpu`, `gpu_count: 0`.

## 7. What happens next

**Blocking before onboarding: image digests are placeholders.** They fill in after the first tagged
release builds and pushes both images via `.github/workflows/release.yml`, which also produces the
cosign signature the platform verifies. `apex-dev screen` reports exactly these two findings and
nothing else, and will pass once the digests are real.

**Also blocking, but a decision rather than a task:** the emission policy for a stalled board, per
the banner. This competition will reach a state where its top score cannot improve. That is a
property of the problem, not a defect in the port, and it needs a platform-level answer before the
board goes live.

## Appendix: the record this board is chasing

| | |
|---|---|
| Reference solver (the denominator) | the cross-gap construction: a 3x3 grid split by two gaps of width 1/sqrt(2) with one square tilted 45 degrees into the cross |
| Reference result | side 3 + 1/sqrt(2) = 3.707107 |
| Best known result | 3.707107 |
| Status of the best known result | **proved optimal** (Stromquist 2003, per Friedman's survey DS7) |

The reference solver lives in the referee image only and is never shipped to miners.
