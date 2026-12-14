# Competition Onboarding Manifest: `maximum_clique`

## 1. Goal statement & alignment plan

**What a winning solution should be:** a clique search that can *give something up* — that
drops vertices out of a good clique to get more back, rather than only ever growing one
greedily. A winner should be the kind of method you would reach for on any dense
subgraph-selection problem (community detection, de-duplication by mutual-match graphs,
protein interaction modules, scheduling conflict sets), not a constant tuned to one instance
family.

**Checks derived from it:**

1. A winner's margin should hold across all three strata, not come from one.
2. A winner should beat the shipped reference, which already expands greedily from *every*
   vertex — so beating it requires a move the reference structurally cannot make.
3. Per-task ratios should be broadly distributed, not one spiked task carrying the mean.

**Secondary diagnostics, tracked and not ranked on:** per-stratum mean ratio, the spread of
per-task ratios, the fraction of tasks that hit the known ceiling (see §5), and the fraction
of tasks tying the reference exactly (a cluster at exactly 1.000 suggests the reference
algorithm was reimplemented rather than improved on).

## 2. Deliverables

| Item | Where |
|---|---|
| `spec.yaml` | `competitions/maximum_clique/`, `apex.competition.v1`, kind `solo`, `process_type: cpu` |
| Player image | `player/` — gym_v1 server, submission at `/app/submission.py` |
| Referee image | `referee/` — instance generation, reference solver, clique verification, scoring |
| `input_schema` | `input.schema.json`, fixture at `fixtures/input.json` (200 tasks) |
| Baseline submission | `player/submission.py` — scores 0.6046, > 0 as required |
| Adversarial set | `tests/adversarial/` + `tests/run_local.py` — all must score 0 |
| Headroom/budget probe | `tests/budget_recheck.py` — the 2.5x-reference-budget re-measurement |
| Round generator | none; the platform-injected per-round seed is sufficient (see §4) |
| Layer-2 screen | none; the Layer-1 AST screener plus the sandbox is enough (see §5) |

## 3. Ops parameters

| Parameter | Proposed | Reason |
|---|---|---|
| `round_length_in_days` | 1 | CPU-cheap evaluation; fast turnaround keeps the field iterating |
| `submission_reveal_days` | 1 | Production default. These are published heuristics; no IP worth protecting |
| `baseline_raw_score` | 0.0 | A non-clique scores zero, so there is no valid-but-worthless answer to pay for. The floor really is 0 here |
| `lower_is_better` | false | Score is mean ratio of submitted clique size to reference size; higher is better |
| `evaluate.timeout_s` | 900 | Worst case is miner-chosen: 200 tasks x 2500 ms deadline = 500 s if every call stalls, plus startup. Sits at ~58% of budget |
| `referee.timeout_s` | 1200 | Covers the same 500 s worst case plus graph generation, the all-start reference and 200 record writes, with margin for a throttled host |
| `submission_fee` | ~$1 | Platform default |

**Timeout arithmetic:** measured end-to-end referee time on 2 cores is **~45 s for all 200
tasks** with a fast submission (the all-start reference is 0.18–0.27 s per instance at
n=196–252). The binding term is the per-call deadline, not our work.

## 4. Round variation & evaluation sizing

**Sizing:** 200 tasks per evaluation, inside the guide's 100–400 band for CPU. Measured
across the fixture, the shipped baseline scores **0.6046** and a deliberately stronger solver
(randomised multi-start greedy plus drop-and-regrow plateau search) scores **1.0233** — a
**headroom of 0.4187** against a 1% takeover threshold.

**Difficulty is stationary, conditions rotate.** The three strata (n 196–212 at edge
probability 0.80 with a 36-clique; n 216–232 at 0.80 with a 38-clique; n 236–252 at 0.78 with
a 36-clique) are held at fixed proportions — 70/70/60 of 200 — every round. What rotates is
the graph draw within each stratum, derived from the platform-injected `SEED`. No round
generator is needed because the conditions themselves are fixed in the spec and only the draws
move.

**Axes deliberately held back from launch rounds:** sparse graphs (edge probability below
0.5), n above 300, and planted cliques near the detection threshold (size ~sqrt(n)). These are
the unseen regions that will later reveal whether a leader generalised or fitted.

**Two things the maintainer should know.**

*First, the density is deliberate.* Sparse Erdős–Rényi graphs — the textbook max-clique
instance — are the degenerate case here, not the neutral one: the largest clique is around
2·log₂n vertices, every heuristic lands within one vertex of every other, and the leaderboard
measures nothing. Measured during design: at n=300, p=0.5, the gap between the reference and a
strong solver was negative-to-9%; at n=250, p=0.8 it was 16%. Dense graphs are where greedy
expansion is provably far from optimal, so that is where the competition lives.

*Second, the planted clique is camouflaged.* Writing a clique into a graph raises its members'
degrees, and an uncamouflaged planted clique is found by sorting vertices by degree. The
generator trims each planted vertex's surplus outside edges back towards the median degree, so
degree alone says nothing. Without that step this competition would be a one-line exploit.

## 5. Threat-model questionnaire

**Attack the referee instead of the task.** Every player response is normalised through a
single boundary function that validates type, dtype kind, dimensionality, finiteness,
integrality, duplication and range, and returns a *reason string* rather than raising.
`dtype.kind in "biuf"` is used rather than `issubdtype(..., np.number)` — `timedelta64`
subclasses `signedinteger` and passes the latter, then raises on `floor`. Range is checked
*before* `astype`, because a `uint64` near its maximum wraps silently into a valid index. A
`timedelta64` submission is in the adversarial set and scores 0.0000.

**Fail profitably.** Every failure path resolves to ratio 0.0 for that task: player fault,
transport exception, malformed response, a vertex set that is not a clique, an empty set. A
submission that raises, that stalls to the deadline, or that returns nothing scores exactly
0.0 — verified over the full 200-task fixture. `play_game` catches `PlayerError` *and* a broad
`Exception` around the player call, so a submission cannot convert its own failure into a
referee failure (which the platform charges to us, not to it).

**Claim a clique you do not have.** Every returned vertex set is verified as a clique against
the adjacency matrix before it scores — an unverified size claim is worth zero, not partial
credit. "All vertices" scores 0.0000.

**Exploit the aggregation.** All 200 tasks are required and a rejected task contributes 0.0
rather than dropping out of the denominator. Per-task ratio is clamped at 5.0. The empty set,
which is vacuously a clique, is scored 0.0 *and* counted as a rejected task, so it cannot
inflate the "scored" tally either.

**Reach the answer without solving.** The submission runs in a separate sandbox from the
referee and sees only the adjacency lists it was handed. The reference clique, its size and
the planted vertices are computed referee-side and never transmitted. All randomness derives
from the platform `SEED` through a BLAKE2b task RNG. The per-task record carries conditions
and never the seed or the planted set.

**The deliberate hint.** `planted_size` is a public task condition: a miner knows a clique of
that size exists, though not where. This is a stopping rule, not a solution — locating the
clique is the entire problem, and the referee's reference solver never reads the number. It is
disclosed here because it does have a consequence, below.

**The known weakness — there is a ceiling.** The planted clique is (almost always) the maximum
clique, so the best attainable per-task ratio is planted_size / reference_size. Measured over
40 sampled tasks that ceiling averages **1.1533** (range 1.000–1.500). The stronger solver is
at 1.0233, so about 13% of room remains — the board is not saturated today. But it *can*
saturate: a field that reliably finds the planted clique on every task converges on ~1.15 and
then separates only by the handful of tasks where the background graph hides something larger.
Plan for that: the held-back axes in §4 (sparser graphs, near-threshold planted sizes) exist
to move the ceiling up when it is reached.

**Degenerate solutions.** Empty, constant, all-vertices, random-stride, malformed, NaN,
duplicate-index, out-of-range, `timedelta64` and raising submissions all score **0.0000**
against a baseline of 0.6046. One case is non-zero: a hardcoded `[0..7]` scores **0.0011**,
because on 1 of 200 dense graphs those eight vertices happened to be mutually adjacent. That
is correct behaviour — it found a genuine (tiny) clique and was paid 0.22 on one task out of
200 — not an exploit; the expected value of hardcoding grows no further, since the chance that
k fixed vertices are mutually adjacent decays as p^(k(k-1)/2).

**Is the headroom structural or a compute budget?** Re-measured with the reference given 2.5x
its budget (every-vertex greedy *plus* 1.5n extra randomised-tiebreak restarts): the stronger
solver's ratio falls from **1.0318 to 1.0194** on the sampled tasks — the boosted reference is
1.2% better. Headroom scales by the same factor, **0.4187 to ~0.414**. The advantage is
structural: it comes from the drop-and-regrow move, which no number of greedy restarts
reproduces. The reference already starts from every vertex precisely so that the restart axis
is exhausted and cannot be the source of anyone's margin.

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
