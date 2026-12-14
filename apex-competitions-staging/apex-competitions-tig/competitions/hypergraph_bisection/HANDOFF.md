# Competition Onboarding Manifest: `hypergraph_bisection`

## 1. Goal statement & alignment plan

**What a winning solution should be:** a partitioner that can *repair* a global decision —
one that recovers when the first ordering puts a cluster on the wrong side of the cut,
rather than committing to one sweep. A winner should be the kind of method you would reach
for on any balanced graph or hypergraph bisection (multilevel coarsening, Fiduccia-Mattheyses
with gain buckets, spectral plus refinement), not a trick tuned to the planted generator.

**Why bisection is its own competition and not a dial on k-way.** With two parts the balance
constraint is loose (5% of n/2 is tens of vertices), so almost every single-vertex move is
legal and the problem is about *which* moves to make. With eight parts under a 3% tolerance
almost no move is legal on its own and progress needs swaps. Different algorithms win; the
measurements in §4 of the two competitions differ accordingly.

**Checks derived from it:**

1. A winner's margin should hold across all three condition strata, not come from one.
2. A winner should beat the reference, which is a BFS ordering *plus* one boundary
   refinement sweep — so beating it requires more than noticing refinement exists.
3. Per-task ratios should be broadly distributed, not one spiked task carrying the mean.

**Secondary diagnostics, tracked and not ranked on:** per-stratum mean ratio, the raw cut
count, and the fraction of tasks rejected for balance (a high rate means the field is
gaming the limit rather than partitioning).

## 2. Deliverables

| Item | Where |
|---|---|
| `spec.yaml` | `apex.competition.v1`, kind `solo`, `process_type: cpu` |
| Player image | `player/` — gym_v1 server, submission at `/app/submission.py` |
| Referee image | `referee/` — instance generation, balance check, reference solver, scoring |
| `input_schema` | `input.schema.json`, fixture at `fixtures/input.json` (200 tasks) |
| Baseline submission | `player/submission.py` — scores 0.4785, > 0 as required |
| Adversarial set | `tests/run_local.py` + `tests/adversarial/` — all must score ~0 |
| Round generator | none; the platform-injected per-round seed is sufficient (see §4) |
| Layer-2 screen | none; the Layer-1 AST screener plus the sandbox is enough (see §5) |

## 3. Ops parameters

| Parameter | Proposed | Reason |
|---|---|---|
| `round_length_in_days` | 1 | CPU-cheap evaluation |
| `submission_reveal_days` | 1 | Production default; published heuristics, no IP to protect |
| `baseline_raw_score` | 0.0 | A random balanced partition scores 0.006 by construction, so no defensible non-zero floor exists |
| `lower_is_better` | false | Score is mean ratio to the reference on a shifted, higher-is-better objective |
| `evaluate.timeout_s` | 900 | 200 tasks × 2000 ms deadline = 400 s worst case, plus startup. ~45% of budget |
| `referee.timeout_s` | 1200 | Measured referee-only work is 12–23 s for 200 tasks |
| `submission_fee` | ≈$1 | Platform default |

**Timeout arithmetic:** measured end-to-end on 2 cores, the referee's own work (generation +
BFS + one refinement pass + scoring + 200 record writes) is 12–23 s for the 200-task
fixture. The slowest *submission* call measured was 296 ms (the multi-start headroom probe),
against the 2000 ms deadline.

## 4. Round variation & evaluation sizing

**Sizing:** 200 tasks per evaluation, inside the 100–400 band for CPU.

**Measured on the 200-task fixture (seed 12345, 2 cores):**

| Submission | raw_score |
|---|---|
| multi-start BFS + refinement to convergence (stronger, not shipped) | **1.3821** |
| shipped baseline (BFS ordering, sliced) | **0.4785** |
| random balanced labels | 0.0060 |
| round-robin labels | 0.0060 |
| everything else in the adversarial set | 0.0000 |

**Headroom = 1.3821 − 0.4785 = +0.9036.** Structural rather than a compute budget: the probe
uses 296 ms of a 2000 ms deadline, and its gain comes from trying several BFS roots and
running the boundary sweep to convergence — two structural changes, not more iterations of
the same thing. It also beats the reference by 38%, so the leaderboard does not top out at
1.0 the moment someone adds a refinement pass.

**The objective is shifted by a random-partition floor, and that shift is load-bearing.**
A net of size *s* survives uncut only if all *s* of its vertices land in one part, so the
expected cut under a random assignment is `sum_nets (1 - k^(1-s))` — a closed-form constant
of the instance. Before the shift, a random balanced partition scored **0.19** against a
baseline of 0.35: nearly every net is cut whatever you do, so raw cut counts all sit just
under *m* and the entire competitive range compressed into a fraction of the scale. After
the shift, random scores 0.006. Same affine trick as the 7m/8 floor in the Max-SAT ports.

**Difficulty is stationary, conditions rotate.** Three strata — strongly clustered
(locality 0.85, 2 groups), misaligned (locality 0.75, 4 groups, so the natural clustering
does not line up with 2 parts) and wide-nets (net sizes to 12) — held at 70/70/60 of 200
every round. What rotates is the hypergraph draw within each stratum, from the
platform-injected `SEED`.

**Axes deliberately held back from launch rounds:** `n` above 800, `epsilon` below 0.03,
`locality` below 0.75, and `nets_per_vertex` above 3.5.

## 5. Threat-model questionnaire

**Attack the referee instead of the task.** Every player response goes through one boundary
function that validates type, dtype kind, dimensionality, length, finiteness, integrality
and range, and returns a *reason string* rather than raising. `dtype.kind in "biuf"` is used
rather than `issubdtype(..., np.number)` — `timedelta64` subclasses `signedinteger`, passes
the latter, then raises on `np.floor`. **This dtype fix is carried forward from the legacy
`_as_assignment`; it was applied there for exactly this reason and must not be reverted.**
Range is checked *before* `astype(np.int64)`, because a `uint64` label near its maximum
wraps silently into `[0, k)`.

**Fail profitably.** Every failure path resolves to ratio 0.0 for that task: player fault,
transport exception, malformed response, wrong length, over-full part. Verified over the
full 200-task fixture for empty, constant, short, malformed, NaN, all-one-part,
out-of-range, string, 2-D and raising submissions, none of which crashed the referee.

**Exploit the aggregation.** All 200 tasks are required and a rejected task contributes 0.0
rather than dropping out of the denominator. Per-task ratio is clamped at 5.0 above and
floored at 0.0 below (the shift makes a worse-than-random partition negative).

**Exploit the constraint.** Balance is checked in the referee against
`floor((1+epsilon)*n/k)` computed from the instance, not from anything the submission sends.
The trivial "everything in part 0" answer cuts nothing and is rejected outright, measured at
0.0000 over the fixture.

**Reach the answer without solving.** The submission runs in a separate sandbox and sees the
hypergraph and the balance limit — nothing else. The reference partition is computed
referee-side and never transmitted; the latent group labels that generated the clusters are
never transmitted either, which matters more than it looks, because they are very close to
an answer key. The per-task record carries conditions and never the seed.

**Degenerate solutions.** Random and round-robin labels are trivially balanced and score
0.0060 against a baseline of 0.4785 — genuine-if-worthless attempts rather than exploits.

**Known weakness.** The planted-cluster generator is simple, and a miner who models it
explicitly (estimate the latent groups, then bisect the group graph) may do very well
without doing general hypergraph partitioning. We did not close this: a generator with no
exploitable structure is also a generator with no signal. The defence is the held-back axes
in §4 — in particular `locality` down at 0.75 and more groups than parts, where the planted
structure stops lining up with a good bisection.

**Layer-2 screen: not needed.** `artifact_type: code`, attack surface bounded by the sandbox
(no egress, 2 CPU, 2 GiB, 900 s) plus the Layer-1 AST screener with `socket` and `subprocess`
forbidden.

## 6. GPU justification

Not applicable — `process_type: cpu`, `gpu_count: 0`.

## 7. What happens next

Blocking before onboarding: **image digests are placeholders.** They fill in after the first
tagged release builds and pushes both images via `.github/workflows/release.yml`.
`apex-dev screen` reports exactly this and nothing else.
