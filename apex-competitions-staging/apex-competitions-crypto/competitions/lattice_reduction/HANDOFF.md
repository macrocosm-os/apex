# Competition Onboarding Manifest: `lattice_reduction`

> **NOT RECOMMENDED FOR DEPLOYMENT.** This package is complete, validated and correct — the
> spec passes preflight, the adversarial set is clean, the baseline works and headroom is
> positive. Deploy it anyway and you will get a **record chase, not a competition**.
>
> **The reason is that the ladder has two rungs.** LLL to BKZ-20 is the entire improvement
> space on instances of this size; BKZ-30 and BKZ-40 are flat-to-worse while costing 54–99 s
> against a 20 s limit. Everything above the first real rung is a search for a slightly
> luckier vector, not a better method.
>
> **It is NOT the reason recorded in the legacy audit.** That audit blamed a missing C
> backend. That is wrong: `fpylll` installs from a prebuilt manylinux wheel, and the 20–32%
> headroom it reported does survive nine randomised LLL restarts. The problem is the shape of
> the ladder, not the toolchain.
>
> §4 adds an independent measurement that corroborates the two-rung verdict from a different
> direction, and §7 says what would make this competition worth deploying.
>
> **Caveat on provenance:** `fpylll` is not installed in the environment this port was
> written in, so the BKZ-20/30/40 timings above are carried over from the legacy audit and
> were **not** re-measured here. The measurements in §4 are my own and were made without it.

## 1. Goal statement & alignment plan

**What a winning solution should be:** a reduction or search method that finds shorter
vectors in random q-ary lattices than LLL does, by doing something LLL does not do — block
reduction, enumeration, sieving, sampling — rather than by running LLL harder, because LLL
has converged.

**Checks derived from it:**

1. A winner's margin should hold across all three strata (dense n=34, mid n=40, sparse
   n=44), and should *grow* with dimension. LLL's approximation factor grows exponentially in
   the dimension, so a real method should pull away as n rises; one that does not is luck.
2. A winner should beat the reference by more than randomised restarts do. §4 measures that
   bar explicitly, and it is uncomfortably high relative to everything else available.
3. Per-task ratios should be broadly distributed rather than a few lucky tasks carrying the
   mean. On this competition that check is load-bearing, not routine.

**Secondary diagnostics, tracked and not ranked on:** per-stratum mean `norm / GH`, the
spread of per-task ratios, and the fraction of tasks where the submission returns exactly the
reference's vector.

## 2. Deliverables

| Item | Where |
|---|---|
| `spec.yaml` | `apex.competition.v1`, kind `solo`, `process_type: cpu` |
| Player image | `player/` — gym_v1 server, submission at `/app/submission.py` |
| Referee image | `referee/` — instance generation, the reference reducer, feasibility, scoring |
| `input_schema` | `input.schema.json`, fixture at `fixtures/input.json` (100 tasks) |
| Baseline submission | `player/submission.py` — two-stage LLL returning `b_0`, scores **0.9155** |
| Adversarial set | `tests/adversarial/` (13 submissions) — all 0.0000 over the full fixture |
| Headroom probes | `tests/stronger_a_shortest_row.py` (1.0000), `tests/stronger_b_sampling.py` (1.0861) |
| Local harnesses | `tests/run_local.py` (one process), `tests/run_sandboxed.py` (two processes) |
| Round generator | none; the platform-injected per-round seed is sufficient (see §4) |
| Layer-2 screen | none; the Layer-1 AST screener plus the sandbox is enough (see §5) |

## 3. Ops parameters

| Parameter | Proposed | Reason |
|---|---|---|
| `round_length_in_days` | 1 | CPU-cheap evaluation |
| `submission_reveal_days` | 1 | Production default |
| `baseline_raw_score` | 0.0 | The first feasible submission becomes the floor. A valid-but-long lattice vector (the first basis row) scores ~1e-26, so 0.0 is right |
| `lower_is_better` | false | Raw score is the reference's norm ÷ the submission's; a shorter vector scores higher |
| `evaluate.timeout_s` | 1200 | 100 tasks × 6000 ms deadline = 600 s if every call stalls, plus startup — 50% of budget |
| `referee.timeout_s` | 1800 | Covers the same 600 s plus the referee's own reference reductions (measured 57.2 s over the full fixture) and 100 record writes |
| `submission_fee` | ≈$1 | Platform default |

**Timeout arithmetic (measured, this machine, 2 cores).** Reference LLL over the full
fixture is 57.2 s end to end against the shipped baseline — about 0.3 s per task for the
referee's own reduction plus the same again for the baseline's. The 6000 ms per-task deadline
is a 20× margin on an honest LLL submission and is a **boundary only**: it decides whether a
response counted, never how much it was worth.

**That margin is also the problem.** The sampling-reduction probe in §4 takes 2.5 s per task
to buy 8.6%, and the legacy audit's BKZ-30/40 runs took 54–99 s per instance — four to
sixteen times the deadline — for no gain. The deadline is not what is holding this
competition back, and raising it would not help.

## 4. Round variation & evaluation sizing

**Sizing:** 100 tasks per evaluation, at the lower end of the 100–400 band. Reference LLL is
~0.3 s per task in pure Python, so 400 tasks would put the referee's own work near 2 minutes
before the submission does anything; 100 keeps it at 30 s.

**Difficulty is stationary, conditions rotate.** Three strata at fixed proportions every
round — 34 tasks at n=34 / 52-bit modulus (dense, 1.5 bits per dimension), 33 at n=40 /
64-bit (1.6), 33 at n=44 / 92-bit (2.1, sparse). What rotates is the modulus and the
multipliers, derived from the platform-injected `SEED` through a BLAKE2b task RNG, so a
precomputation against one round's lattices is worthless against the next.

**Axes deliberately held back from launch rounds:** dimensions above 48, and moduli above
2^100.

### Headroom, measured on the full 100-task fixture

| Submission | Raw score | Mean `norm / GH` |
|---|---|---|
| Shipped baseline — two-stage LLL, returns `b_0` | **0.9155** | 1.3001 |
| Rung one — same LLL, returns the **shortest row** (free) | **1.0000** | 1.1831 |
| Rung two — + sampling reduction + 4 randomised restarts | **1.0861** | 1.0901 |

**Headroom = +0.171**, of which **+0.085 is the free fix** (scan all n rows instead of
reading `b_0`) and **+0.086 is everything else anyone has found.**

### The independent evidence that the ladder is flat

Rung two combines two mechanisms. Measured separately on a 25-task slice of the same fixture:

| Variant | Raw score |
|---|---|
| Baseline (LLL, `b_0`) | 0.9244 |
| Sampling reduction only, **zero** restarts | 1.0667 |
| Randomised LLL restarts only, **zero** sampling | 1.0660 |
| Both | 1.0776 |

**Re-running LLL from a random unimodular shear is worth as much as Schnorr sampling
reduction, to three decimal places, and the two barely compose.** Sampling reduction is a
genuine algorithm; restarting is buying lottery tickets. That they land on the same number,
and that running both together adds only another 1%, is what a hard floor looks like — every
method tried converges on `norm / GH ≈ 1.09` and stops. That is the two-rung verdict arrived
at from a direction the legacy audit did not try, and it does not depend on `fpylll`.

Put together with the carried-over BKZ numbers (BKZ-20 is the one real rung; BKZ-30/40 are
flat-to-worse at 54–99 s against a 20 s limit), the picture is consistent: there is one
improvement worth finding, it is well known, and after it the board becomes a contest over
which submission got the luckier draw. A competition whose leaderboard is decided by variance
is not paying for research.

**Honest counterpoint, for the record.** The headroom is not zero and is not fake: +0.171
against a 1% takeover threshold is seventeen times the decision boundary, and the measurement
is clean. If the goal were simply "a board that moves", this would qualify. The objection is
to what it would pay for, not to whether it would function.

## 5. Threat-model questionnaire

**Attack the referee instead of the task.** Every player response is normalised through a
single boundary function that validates type, arity, dtype kind, dimensionality, finiteness,
integrality and range, returning a *reason string* rather than raising. The list path is pure
Python because a legitimate entry can exceed 2^63 and only a Python int holds it exactly; the
array path uses `dtype.kind in "biuf"` rather than `issubdtype(..., np.number)`, because
`timedelta64` subclasses `signedinteger`, passes the latter, and then raises on `np.floor`.
Range is checked *before* any conversion, because a `uint64` near its maximum would otherwise
wrap into a small-looking signed value.

**Feasibility is exact and cheap.** `v` is in the lattice exactly when
`v[0] - sum(v[i] * a[i])` is divisible by `q`, in Python integer arithmetic. That closed form
is why this instance family was chosen: a vector that is merely short without being in the
lattice is rejected in microseconds and without a linear solve.
`tests/adversarial/a04_unit_vector.py` (norm 1) and `a05_tiny_nonlattice.py` (all ones) both
score 0.0000.

**Fail profitably.** Every failure path resolves to ratio 0.0 for that task: player fault,
transport exception, malformed response, wrong arity, non-finite entry, out-of-range entry,
the zero vector, a vector outside the lattice. A submission that raises crashes its own
request handler; the referee sees a transport error and books a zero. All thirteen
adversarial submissions score **0.0000** over the full fixture, in both harnesses.

**The float-rounding case is worth naming.** `tests/adversarial/a12_float_lattice_vector.py`
hands back a genuine basis row as float64. On the n=34 stratum the modulus fits in 53 bits,
so the cast is exact and 34 of 100 tasks are *accepted* — and score ~0 anyway, because the
vector is the first basis row and is enormous. On the wider strata the cast is lossy and the
whole-number check rejects it. Both outcomes are correct; the point is that "accepted" and
"worth anything" are separate questions here and the scoring keeps them separate.

**Exploit the aggregation.** All 100 tasks are required and a rejected task contributes 0.0
rather than dropping out of the denominator, so banking the dense stratum and abandoning the
sparse one strictly loses. Per-task ratio is clamped at 5.0. Both squared norms are big
integers, so the ratio is computed through logarithms rather than floats, which would
overflow at 2^160 entries.

**Reach the answer without solving.** The submission runs in a separate sandbox and sees only
`n`, `q`, the multipliers, the basis and the entry bound — all of which are implied by each
other, so nothing is given away. The reference reduction runs referee-side and is never
transmitted; the observation is built field by field from primitives, so the instance dict
cannot leak through a field nobody looked at.
`tests/adversarial/a13_probe_observation.py` walks the observation for any n-length integer
vector outside the documented public set and returns it if found, falling back to the first
basis row; it scores 0.0000, which is the fallback's score, not a leak. The per-task record
carries conditions and the two `norm / GH` diagnostics, never the seed and never the
reference vector.

**Degenerate solutions.** Measured over the full fixture against a baseline of 0.9155: zero
vector, empty, scalar, unit vector, all-ones, dict, NaN, wrong arity, out-of-range,
`timedelta64`, raising, float-cast and observation-probe submissions all score **0.0000**.

**The honest residual.** The exploit surface is closed; the *design* surface is not. §4's
finding — that randomised restarts match the only real algorithm in the ladder — means the
most profitable strategy available to a miner is to spend the whole deadline re-rolling LLL
and submit the best draw. That is not an attack and no rule forbids it; it is simply what
this objective pays for. A board where the rational play is variance farming will produce a
leaderboard that reshuffles every round and teaches nobody anything, and `submission_reveal`
will show reviewers a field of near-identical LLL wrappers.

**Layer-2 screen: not needed.** `artifact_type: code` is right because the solution space is
algorithmic. The attack surface is bounded by the sandbox (no egress, 2 CPU, 2 GiB) plus the
Layer-1 AST screener with `socket` and `subprocess` added to the forbidden modules.

## 6. GPU justification

Not applicable — `process_type: cpu`, `gpu_count: 0`. Sieving would want a GPU, but sieving
is out of reach at these dimensions within any deadline this spec could set, which is part of
why the ladder is short.

## 7. What happens next

**Blocking, mechanical:** image digests are placeholders. They fill in after the first tagged
release builds and pushes both images via `.github/workflows/release.yml`.

**Blocking, design. Do not schedule a round.** Options, best first:

1. **Raise the dimension until the ladder has rungs.** The whole problem is that at n=34–44
   LLL is already close to the floor these instances allow. At n=70–90 the gap between a
   reduced basis and a genuinely short vector is wide enough that block reduction, progressive
   BKZ and sieving separate from each other. That needs a real reduction backend in the
   referee (`fpylll`, which does install from a prebuilt manylinux wheel — the legacy audit
   was wrong about that) and a much longer deadline, and it changes the ops parameters in §3
   substantially. It is the only change that turns this into a research competition.
2. **Or change what is scored.** Norm-versus-Gaussian-heuristic on one vector is a record
   chase by construction. Scoring the *quality of a whole reduced basis* — the Hermite factor,
   or the Gram-Schmidt profile slope — rewards method over luck, because a lucky single draw
   cannot move a profile.
3. **Or shelve it.** The work is preserved here, the measurements in §4 are reproducible from
   `tests/`, and nothing is lost by not deploying. Shipping it as-is would spend reviewer
   attention and miner compute on a competition whose own measurements say it is a lottery.
