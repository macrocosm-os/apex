# Competition Onboarding Manifest: `circle_packing_n21`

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
> **Verdict for this competition: a real but vanishingly narrow board: 0.158% of score separates the reference from the best known packing.**
>
> Worse than n=20 on the only axis that matters. The entire remaining research gap is **0.158% of
> raw score**, six times smaller than the 1% takeover margin. A miner who finds the world-record
> 21-circle packing cannot take the board from a miner running an ordinary local search.
>
> Note also that the reference value is itself noisy at this scale: re-running the same reference
> solver from three different fixed random streams gave 5.2602, 5.2605 and 5.2806 — a spread of
> 0.4%, which is *larger than the entire gap to the record*. The denominator is not precise enough
> to measure the thing the competition is about. It is deterministic, so it is fair, but it is not
> meaningful at the resolution the research question lives at.

## 1. Goal statement & alignment plan

**The task:** place the centres of 21 unit circles so that no two overlap and the smallest circle containing them all is as small as possible.

**What a winning solution should be:** a solver that genuinely finds good solutions to this
problem — by search, by construction, or by reproducing a published record. There is no
generalisation story available here and we will not pretend otherwise: there is one instance, so
"did it generalise" is not a question this board can ask. What it can ask is whether the submitted
object is correct, which the referee checks exactly.

**Checks derived from it:**

1. The submitted object must verify. Exact pairwise separation, with any residual interpenetration rescaled away before measurement (see section 5).
2. The score must be a property the referee *measures*, never one the submission *claims*.
3. A submission that fails, stalls or returns garbage must score zero, not be dropped.

**Secondary diagnostics, tracked and not ranked on:** the best single result across the round
(`best_submitted_*` in the result metadata), the spread of per-task ratios, and the fraction of
tasks that tie the reference exactly. A flat line at exactly 1.000 across all 200 tasks is the
signature of a hardcoded constant, which is expected here rather than suspicious.

## 2. Deliverables

| Item | Where |
|---|---|
| `spec.yaml` | `competitions/circle_packing_n21/spec.yaml`, `apex.competition.v1`, kind `solo`, `process_type: cpu` |
| Player image | `player/` — gym_v1 server, submission at `/app/submission.py` |
| Referee image | `referee/` — instance, feasibility rule, reference solver, scoring |
| `input_schema` | `input.schema.json`, fixture at `fixtures/input.json` (200 tasks) |
| Baseline submission | `player/submission.py` — best hexagonal-lattice packing over a scan of lattice offsets, radius 5.582576; scores **0.94231** |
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
| `referee.timeout_s` | 1200 | Covers the same 400 s worst case plus about 8 s (the 320-restart reference solver) of one-time setup and 200 record writes, with margin for a throttled host |
| `submission_fee` | platform default | Nothing competition-specific |

**Measured referee cost.** One-time setup (instance build plus the reference solver) is
about 8 s (the 320-restart reference solver); it is `functools.lru_cache`d so it cannot be paid twice in one process. Per-task
referee work is about 1 ms (exact smallest-enclosing-circle plus the pairwise check). The binding term is entirely the per-call deadline, not our work.

**The shipped baseline fits the deadline:** the 49-offset lattice scan measures at about 4 ms per task, far inside 2000 ms.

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

**Scoring.** Each task scores `reference_radius / submitted_radius` (lower radius is better, so the ratio inverts), clamped at 5.0; the raw score is the mean over all
200 tasks. Every task counts in the denominator — a rejected, failed or malformed task contributes
0.0 rather than dropping out, so banking easy tasks and failing the rest strictly loses. Nothing in
the score is measured in wall-clock time; `deadline_ms` and `timeout_s` are boundaries only.

**Measured scores on the 200-task fixture (`tests/run_local.py`, seed 12345):**

| Submission | raw score |
|---|---|
| shipped baseline (best hexagonal-lattice packing over a scan of lattice offsets, radius 5.582576) | **0.94231** |
| reference (radius 5.260543) | 1.00000 |
| strongest submission we could write | 1.00000 — the reference packing; our strongest in-budget solver is the reference solver itself |
| every adversarial submission | 0.00000 |

**Headroom, honestly.**

- From the shipped baseline to the reference: **+0.05769**. Real, and worth one takeover.
- From the reference to the best result known to humanity: ****+0.00158****.
- From the shipped baseline to the best result known to humanity: ****+0.05927****.

The second number is the one that matters, and it is 0.158% — below the 1% raw-score takeover
margin. Once an incumbent reaches the reference, a miner who rediscovers the world record **cannot take
the board from them**. The first number is real, is worth one takeover, and is then spent.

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
crashing the scorer pay better than answering badly. Verified: empty, constant, random centres, all-coincident, malformed type, NaN, duplicate centres, out-of-range coordinates, wrong shape and a submission that raises all score 0.0000 and
none crashes the referee.

**Exploit the aggregation.** All 200 tasks are required and a rejected task contributes 0.0 rather
than leaving the denominator. Per-task ratio is clamped at 5.0 so no single task can carry the
mean. The denominator is the reference objective, computed once referee-side and bounded below by
construction.

**Reach the answer without solving it.** The submission runs in a separate sandbox and sees only
the observation: the number of circles, the contact tolerance, the coordinate cap, the restart index and the nonce. No reference solution, no reference value and no record is ever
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

a layout whose closest centre pair is `d < 2` is scaled up by `2/d` before its enclosing radius is measured.

So interpenetration costs exactly what it bought, and the epsilon is worth nothing. The tolerance
survives only as the outright rejection threshold, so that a layout which is genuinely wrong is
thrown out rather than silently rescaled into a bad score.

Measured, on the reference packing shrunk by 4.9e-10 (just inside the tolerance):

| | value |
|---|---|
| reference, measured | 5.260543477831008 |
| shrunk, measured naively (what a loose verifier would pay) | 5.260543475741247 |
| gain a loose verifier would have paid | +2.09e-09 |
| shrunk, measured by this referee | 5.260543477831008 (rescale 1.000000000490) |

The defended measurement returns the reference value exactly, i.e. the attack gains **zero**. Shrinking
by 9.99e-10 — still under 1e-9 — is rejected outright, and so is anything larger.

Two further points on exactness. The submission never states its own radius: the referee
measures it from the geometry, so there is no claim to falsify, only geometry to check. And
coordinates are range-checked (|x|, |y| <= 1e6) *before* any arithmetic that could lose precision.

**Degenerate solutions.** empty, constant, random centres, all-coincident, malformed type, NaN, duplicate centres, out-of-range coordinates, wrong shape and a submission that raises — all 0.0000, against a baseline of 0.94231.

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
| Reference solver (the denominator) | multi-start separation sweep with a shrink continuation, 320 restarts |
| Reference result | radius 5.260543 |
| Best known result | 5.252242 |
| Status of the best known result | best known (classical tables; Graham, Lubachevsky, Nurmela & Ostergard, and Packomania). We could not verify this value from a primary source offline — Wikipedia's table stops before n=21 — so treat it as approximate |

The reference solver lives in the referee image only and is never shipped to miners.
