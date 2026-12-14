# Competition Onboarding Manifest: `hypergraph_kway`

## 1. Goal statement & alignment plan

**What a winning solution should be:** a k-way partitioner that can make progress when no
single move is legal — because under a 3% balance tolerance across eight parts, almost none
is. A winner should reason about *swaps* and about chains of moves that are jointly legal
and individually not, which is the step beyond single-vertex Fiduccia-Mattheyses that
multilevel partitioners take. Methods that transfer to any tightly-constrained assignment
problem, not tricks tuned to the planted generator.

**Why k-way is its own competition and not a dial on bisection.** With two parts and a 5%
tolerance there is tens of vertices of slack and nearly every single-vertex move is legal,
so the problem is choosing among legal moves. With eight parts at 3% the slack is one or two
vertices per part and the constraint binds on almost every move. The measurements bear this
out: the shipped baseline lands at 0.4615 here against 0.4785 on bisection, but the
headroom above it is far larger (+1.089 vs +0.904) and the probe needs 6× the time.

**Checks derived from it:**

1. A winner's margin should hold across all three condition strata, not come from one.
2. A winner should beat the reference, which is a BFS ordering plus one boundary refinement
   sweep — so beating it requires more than noticing refinement exists.
3. The fraction of tasks rejected for balance should be ~0 for a serious entry. A rising
   rejection rate means the field is probing the limit rather than partitioning.

**Secondary diagnostics, tracked and not ranked on:** per-stratum mean ratio, raw cut count,
and balance-rejection rate.

## 2. Deliverables

| Item | Where |
|---|---|
| `spec.yaml` | `apex.competition.v1`, kind `solo`, `process_type: cpu` |
| Player image | `player/` — gym_v1 server, submission at `/app/submission.py` |
| Referee image | `referee/` — instance generation, balance check, reference solver, scoring |
| `input_schema` | `input.schema.json`, fixture at `fixtures/input.json` (200 tasks) |
| Baseline submission | `player/submission.py` — scores 0.4615, > 0 as required |
| Adversarial set | `tests/run_local.py` + `tests/adversarial/` — all must score ~0 |
| Round generator | none; the platform-injected per-round seed is sufficient (see §4) |
| Layer-2 screen | none; the Layer-1 AST screener plus the sandbox is enough (see §5) |

## 3. Ops parameters

| Parameter | Proposed | Reason |
|---|---|---|
| `round_length_in_days` | 1 | CPU-cheap evaluation |
| `submission_reveal_days` | 1 | Production default; published heuristics, no IP to protect |
| `baseline_raw_score` | 0.0 | A random balanced partition scores 0.006 by construction |
| `lower_is_better` | false | Score is mean ratio to the reference on a shifted, higher-is-better objective |
| `evaluate.timeout_s` | 900 | 200 tasks × 3000 ms deadline = 600 s worst case, plus startup. ~67% of budget |
| `referee.timeout_s` | 1200 | Measured referee-only work is 34–40 s for 200 tasks |
| `submission_fee` | ≈$1 | Platform default |

**Timeout arithmetic and why the deadline is 3000 ms here and 2000 ms on bisection.** The
multi-start headroom probe's slowest call on this fixture was **1823 ms**, against the 2000 ms
deadline the bisection competition uses — close enough that a slightly larger instance or a
throttled host would truncate exactly the solver that proves the headroom exists. Raising the
per-task deadline to 3000 ms puts the worst case at 600 s of the 900 s evaluate budget (67%,
against 45% on bisection). That is the trade accepted: less margin on the evaluate timeout in
exchange for the measured headroom being realisable rather than theoretical. Referee-only work
is 34–40 s for the fixture, so `referee.timeout_s` is not the binding term.

## 4. Round variation & evaluation sizing

**Sizing:** 200 tasks per evaluation, inside the 100–400 band for CPU.

**Measured on the 200-task fixture (seed 12345, 2 cores):**

| Submission | raw_score |
|---|---|
| multi-start BFS + refinement to convergence (stronger, not shipped) | **1.5508** |
| shipped baseline (BFS ordering, sliced) | **0.4615** |
| random balanced labels | 0.0063 |
| round-robin labels | 0.0063 |
| everything else in the adversarial set | 0.0000 |

**Headroom = 1.5508 − 0.4615 = +1.0893.** Structural: the gain comes from trying several BFS
roots and running the boundary sweep to convergence, two structural changes rather than more
iterations of one thing. It beats the reference by 55%, so the board does not top out at 1.0
the moment someone adds a refinement pass. The probe uses 1823 ms of the 3000 ms deadline, so
this is near the edge of what fits — a miner wanting more passes will need a better inner
loop, which is the right thing to be competing on.

**The objective is shifted by a random-partition floor, and that shift is load-bearing — more
so here than on bisection.** A net of size *s* survives uncut only if all *s* of its vertices
land in one part, so the expected cut under a random assignment is `sum_nets (1 - k^(1-s))`,
a closed-form constant of the instance. With k=8 almost every net is cut whatever you do:
before the shift a random balanced partition scored **0.797** against a baseline of 0.878 —
a 9% spread for the entire field, far inside the noise of a 1% takeover rule. After the
shift, random scores 0.0063 against a baseline of 0.4615.

**Difficulty is stationary, conditions rotate.** Three strata — tight (8 latent groups
matching the 8 parts), misaligned (12 groups, so the natural clustering does not line up with
the part count) and wide-nets (net sizes to 12, locality 0.80) — held at 70/70/60 of 200 every
round. What rotates is the hypergraph draw within each stratum, from the platform-injected
`SEED`.

**Sizes are smaller than the legacy `k8-tight-balance` track (480–760 vertices, not 2000).**
That is a deliberate consequence of the 100–400 task rule: at n=2000 the referee's own
reference solve costs enough that 200 tasks does not fit the budget. The structural
properties that make this the hard tier — eight parts, 3% tolerance, the constraint binding
on most moves — are preserved; only the size is reduced. `n` up to 2000 remains in the schema
and is one of the held-back axes.

**Axes deliberately held back from launch rounds:** `n` above 800, `epsilon` below 0.03,
`locality` below 0.80, and `nets_per_vertex` above 4.0.

## 5. Threat-model questionnaire

**Attack the referee instead of the task.** Every player response goes through one boundary
function that validates type, dtype kind, dimensionality, length, finiteness, integrality and
range, and returns a *reason string* rather than raising. `dtype.kind in "biuf"` is used
rather than `issubdtype(..., np.number)` — `timedelta64` subclasses `signedinteger`, passes
the latter, then raises on `np.floor`. **This dtype fix is carried forward from the legacy
`_as_assignment`; it was applied there for exactly this reason and must not be reverted.**
Range is checked *before* `astype(np.int64)`, because a `uint64` label near its maximum wraps
silently into `[0, k)`.

**Fail profitably.** Every failure path resolves to ratio 0.0 for that task: player fault,
transport exception, malformed response, wrong length, over-full part. Verified over the full
200-task fixture for empty, constant, short, malformed, NaN, all-one-part, out-of-range,
string, 2-D and raising submissions, none of which crashed the referee.

**Exploit the aggregation.** All 200 tasks are required and a rejected task contributes 0.0
rather than dropping out of the denominator. Per-task ratio is clamped at 5.0 above and
floored at 0.0 below (the shift makes a worse-than-random partition negative).

**Exploit the constraint.** Balance is checked referee-side against
`floor((1+epsilon)*n/k)` computed from the instance, never from anything the submission sends.
"Everything in part 0" cuts nothing and is rejected outright, measured 0.0000 over the
fixture. At 3% tolerance the limit is only one or two vertices above `n/k`, so a submission
that rounds its part sizes carelessly will be rejected — that is the constraint doing its job,
and it is stated in the miner-facing README.

**Reach the answer without solving.** The submission runs in a separate sandbox and sees the
hypergraph and the balance limit — nothing else. The reference partition is computed
referee-side and never transmitted; the latent group labels that generated the clusters are
never transmitted either, which matters more than it looks, because with 8 groups and 8 parts
they are very close to an answer key. The per-task record carries conditions and never the
seed.

**Degenerate solutions.** Random and round-robin labels are trivially balanced and score
0.0063 against a baseline of 0.4615 — genuine-if-worthless attempts rather than exploits.

**Known weakness.** In the `tight` stratum the 8 latent groups match the 8 parts, so a miner
who recovers the groups (a clustering problem, not a partitioning one) gets most of the way
there. We did not close it: without planted structure there is no signal. The `misaligned`
stratum (12 groups) is the designed counterweight, and a leader whose margin lives only in
`tight` should be read as having solved the generator rather than the problem — that is what
the per-stratum diagnostic in §1 is for.

**Layer-2 screen: not needed.** `artifact_type: code`, attack surface bounded by the sandbox
(no egress, 2 CPU, 2 GiB, 900 s) plus the Layer-1 AST screener with `socket` and `subprocess`
forbidden.

## 6. GPU justification

Not applicable — `process_type: cpu`, `gpu_count: 0`.

## 7. What happens next

Blocking before onboarding: **image digests are placeholders.** They fill in after the first
tagged release builds and pushes both images via `.github/workflows/release.yml`.
`apex-dev screen` reports exactly this and nothing else.
