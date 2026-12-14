# Competition Onboarding Manifest: `graph_bandwidth`

## 1. Goal statement & alignment plan

**What a winning solution should be:** a layout search that can *repair* an ordering — that
lifts a vertex out of a bad position and reinserts it, rather than only generating orderings
from scratch by traversal. A winner should be the kind of method you would reach for on any
linear-arrangement problem (sparse matrix reordering for band solvers, VLSI placement, cache
locality of graph storage, scheduling with locality windows), not a constant tuned to one
instance family.

**Checks derived from it:**

1. A winner's margin should hold across all three strata (block size 5, 6, 8), not come
   from one.
2. A winner should beat the shipped reference, which already runs Cuthill-McKee from *every*
   start vertex in both orientations — so beating it requires a different kind of move, not
   a luckier start.
3. Per-task ratios should be broadly distributed, not one spiked task carrying the mean.

**Secondary diagnostics, tracked and not ranked on:** per-stratum mean ratio, the spread of
per-task ratios, and the fraction of tasks tying the reference exactly (a cluster at exactly
1.000 suggests the reference algorithm was reimplemented rather than improved on).

## 2. Deliverables

| Item | Where |
|---|---|
| `spec.yaml` | `competitions/graph_bandwidth/`, `apex.competition.v1`, kind `solo`, `process_type: cpu` |
| Player image | `player/` — gym_v1 server, submission at `/app/submission.py` |
| Referee image | `referee/` — graph generation, reference solver, scoring |
| `input_schema` | `input.schema.json`, fixture at `fixtures/input.json` (200 tasks) |
| Baseline submission | `player/submission.py` — scores 0.6898, > 0 as required |
| Adversarial set | `tests/adversarial/` + `tests/run_local.py` — all must score 0 |
| Headroom/budget probe | `tests/budget_recheck.py` — the 2.5x-reference-budget re-measurement |
| Round generator | none; the platform-injected per-round seed is sufficient (see §4) |
| Layer-2 screen | none; the Layer-1 AST screener plus the sandbox is enough (see §5) |

## 3. Ops parameters

| Parameter | Proposed | Reason |
|---|---|---|
| `round_length_in_days` | 1 | CPU-cheap evaluation; fast turnaround keeps the field iterating |
| `submission_reveal_days` | 1 | Production default. These are published heuristics; no IP worth protecting |
| `baseline_raw_score` | 0.0 | See the caveat in §5: any valid ordering already earns ~0.20–0.23, but that is a property of the objective, not a defensible non-zero floor to pay for |
| `lower_is_better` | false | Score is mean ratio of reference bandwidth to submitted bandwidth; higher is better |
| `evaluate.timeout_s` | 900 | Worst case is miner-chosen: 200 tasks x 2500 ms deadline = 500 s if every call stalls, plus startup. Sits at ~58% of budget |
| `referee.timeout_s` | 1200 | Covers the same 500 s worst case plus graph generation, the all-start reference and 200 record writes, with margin for a throttled host |
| `submission_fee` | ~$1 | Platform default |

**Timeout arithmetic:** measured end-to-end referee time on 2 cores is **26–48 s for all 200
tasks** with a fast submission (the all-start reference is 0.09–0.16 s per instance at
n=120–165). The binding term is entirely the per-call deadline, not our work.

## 4. Round variation & evaluation sizing

**Sizing:** 200 tasks per evaluation, inside the guide's 100–400 band for CPU. Measured
across the fixture, the shipped baseline scores **0.6898** and a deliberately stronger solver
(Cuthill-McKee seeds plus lift-and-reinsert simulated annealing on the critical edges) scores
**1.1438** — a **headroom of 0.4540** against a 1% takeover threshold.

**Difficulty is stationary, conditions rotate.** The three strata (n 120–140 with 5-vertex
blocks and 3% chords; n 135–155 with 6-vertex blocks and 5% chords; n 145–165 with 8-vertex
blocks at 90% internal density and 8% chords) are held at fixed proportions — 70/70/60 of
200 — every round. What rotates is the graph draw within each stratum, derived from the
platform-injected `SEED`. No round generator is needed because the conditions themselves are
fixed in the spec and only the draws move.

**Axes deliberately held back from launch rounds:** n above 200, block sizes above 10, chord
ratios above 0.1, and non-tree block topologies (grids and rings of blocks). These are the
unseen regions that will later reveal whether a leader generalised or fitted.

**The thing the maintainer must know: the graph family is the competition.** Bandwidth
minimisation has *no* headroom on the obvious instance families, and this was measured rather
than assumed:

| family tested | room above the all-start reference |
|---|---|
| random geometric graphs (mesh-like) | 2.0–4.0% |
| Barabási–Albert scale-free | 0.0–0.5% |
| clustered Erdős–Rényi (8 communities) | 0.0% |
| **tree of small dense blocks (shipped)** | **13–68%** |
| tree of large dense blocks (size ≥ 10) | 1.7–2.6% |

Mesh-like graphs are exactly what Cuthill-McKee was designed for, and on them it is
near-optimal; a competition built on them would have died like Erdős–Rényi max-cut. Small
dense blocks joined in a *tree* are hard for it because two separate things must come out
right — keeping each block contiguous and flattening the tree of blocks into a good linear
order — and a breadth-first traversal can only get the first one right. If anyone widens the
block size, re-measure before shipping: the headroom vanishes by block size 10.

## 5. Threat-model questionnaire

**Attack the referee instead of the task.** Every player response is normalised through a
single boundary function that validates type, dtype kind, dimensionality, length, finiteness,
integrality, range and permutation-ness, and returns a *reason string* rather than raising.
`dtype.kind in "biuf"` is used rather than `issubdtype(..., np.number)` — `timedelta64`
subclasses `signedinteger` and passes the latter, then raises on `floor`. Range is checked
*before* `astype`, because a `uint64` near its maximum wraps silently into a valid index. A
`timedelta64` submission is in the adversarial set and scores 0.0000.

**Fail profitably.** Every failure path resolves to ratio 0.0 for that task: player fault,
transport exception, malformed response, non-permutation, wrong length. A submission that
raises, that stalls to the deadline, or that returns nothing scores exactly 0.0 — verified
over the full 200-task fixture. `play_game` catches `PlayerError` *and* a broad `Exception`
around the player call, so a submission cannot convert its own failure into a referee failure
(which the platform charges to us, not to it).

**Exploit the aggregation.** All 200 tasks are required and a rejected task contributes 0.0
rather than dropping out of the denominator, so banking easy tasks and failing hard ones
strictly loses. Per-task ratio is clamped at 5.0 so no single task can carry the mean. A
zero-bandwidth layout, which would divide by zero, is treated as a rejected task rather than
as a jackpot; it requires an edgeless graph, which the generator cannot produce.

**Reach the answer without solving.** The submission runs in a separate sandbox from the
referee and sees only the edge list it was handed — not the block structure, not which
vertices share a block, not the reference layout or its bandwidth. All randomness derives
from the platform `SEED` through a BLAKE2b task RNG. The per-task record carries conditions
(`n`, `block_size`, `block_density`, `chord_ratio`) and never the seed or the reference
layout.

**One structural hint worth naming.** The generator labels blocks by contiguous vertex id, so
in the *raw* labelling vertices 0–4 share a block. A submission that returned the identity
ordering would exploit that if the blocks were all that mattered — and it does not: the
identity ordering scores **0.2311**, well below the baseline, because getting the blocks right
and the tree wrong is most of the way to a bad layout. The ceiling on that trick is visible and
low. If a future round wants it closed completely, permute the vertex labels in the generator
after construction; it costs nothing and was left out only to keep the generator legible.

**Degenerate solutions.** Empty, constant, malformed, NaN, duplicate-index, out-of-range,
wrong-length, `timedelta64` and raising submissions all score **0.0000** against a baseline of
**0.6898**. The two partial cases are the identity ordering at **0.2311** and a fixed
arithmetic shuffle at **0.1964** — genuine if poor attempts, not degenerate exploits, and both
roughly a third of the baseline.

**The known weakness — the floor is not zero.** As above, any valid permutation collects
~0.20 for free, because a random layout's bandwidth is only about five times a good one's and
the score is a ratio. The leaderboard's bottom is therefore compressed around 0.20, not 0.
The top is where the signal is: 0.20 to 1.14 measured is a 5.7x spread.

**Is the headroom structural or a compute budget?** Re-measured with the reference given 2.5x
its budget (every-start Cuthill-McKee in both orientations *plus* 1.5n extra
randomised-tiebreak layouts): the stronger solver's ratio falls from **1.1528 to 1.1179** on
the sampled tasks — the boosted reference is 3.1% better. Headroom scales by the same factor,
**0.4540 to ~0.440**. The advantage is structural: it comes from lifting a vertex out of a
layout and reinserting it, which no number of traversal restarts reproduces. The reference
already takes every start precisely so that the restart axis — which single-start
Cuthill-McKee is *very* sensitive to, worth 20–30% on its own — is exhausted and cannot be the
source of anyone's margin. An earlier draft of this competition used a single
pseudo-peripheral start as the reference; measured, that reference improved by 25% under a
2.5x budget, which would have made the whole board a compute contest. That draft was discarded.

**Layer-2 screen: not needed.** `artifact_type: code` is used because the solution space is
algorithmic rather than a model artifact, but the attack surface is bounded by the sandbox
(no egress, 2 CPU, 2 GiB, 900 s) plus the Layer-1 AST screener with `socket` and `subprocess`
added to the forbidden modules.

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
