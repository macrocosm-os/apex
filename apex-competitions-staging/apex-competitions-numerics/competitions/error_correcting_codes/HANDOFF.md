# Competition Onboarding Manifest: `error_correcting_codes`

Ported from the legacy openkit `error_correcting_codes` challenge. Its three tracks
(`n24-k10`, `n24-k12`, `n32-k11`) are dials on the same question — block length, dimension
and how many rows of the subcode are imposed — so they are strata of **one** competition
rather than three.

> **Read §4.** This competition had a headroom defect in an earlier design: the measured
> margin was the hill climber's luck and it collapsed to zero when the solver was given
> 2.5x its budget. The fix — drawing the fixed subcode from a code known to be good for
> the parameters — is present in the source that was ported and is carried over here
> (`referee/goodcodes.py`), and the 2.5x measurement has been **re-run** rather than
> assumed. It no longer collapses. Part of the margin is still compute; §4 says how much.

## 1. Goal statement & alignment plan

**What a winning solution should be:** a construction, not a longer climb. These are small,
classical parameters, and shortened, punctured, cyclic and quasi-cyclic constructions reach
distances no local search finds. A winner should be a method that uses coding theory —
algebraic structure, a known family, a clever completion of the imposed subcode — rather
than more restarts of bit flipping.

**Checks derived from it:**

1. A winner's margin should hold on all three strata. A margin that appears only on
   `n24-k10`, the most constrained, is a search-luck effect.
2. A winner should approach the per-instance ceiling (8 for [24, 10] and [24, 12], 12 for
   [32, 11]) rather than merely beating the reference. The ceiling is reachable on every
   instance **by construction**, which is the point of `goodcodes.py`, so distance/ceiling
   is the diagnostic that distinguishes method from compute.
3. Per-task distance should be stable round to round for the same method. Local search on
   this landscape is high-variance; a leader whose score moves by a point between rounds
   got lucky rather than good.

**Secondary diagnostics, tracked and not ranked on:** mean distance/ceiling per stratum,
the rejection rate for mismatched distance claims, and the fraction of tasks that tie the
reference exactly.

## 2. Deliverables

| Item | Where |
|---|---|
| `spec.yaml` | `apex.competition.v1`, kind `solo`, `process_type: cpu` |
| Player image | `player/` — gym_v1 server, submission at `/app/submission.py` |
| Referee image | `referee/` — subcode generator, known-good parent codes, reference solver, scoring |
| `input_schema` | `input.schema.json`, fixture at `fixtures/input.json` (200 tasks) |
| Baseline submission | `player/submission.py` — 2 restarts x 150 moves; scores 0.9825 |
| Adversarial set | `tests/run_local.py` — all must score 0 |
| Parent-code verification | `tests/test_goodcodes.py` — exhaustive minimum distance for every entry in `GOOD_CODES`, plus a cross-check of the vectorised `weight_profile` |
| Round generator | none; the platform-injected per-round seed is sufficient (see §4) |
| Layer-2 screen | none; the Layer-1 AST screener plus the sandbox is enough (see §5) |

## 3. Ops parameters

| Parameter | Proposed | Reason |
|---|---|---|
| `round_length_in_days` | 1 | CPU-cheap evaluation; fast turnaround keeps the field iterating |
| `submission_reveal_days` | 1 | Production default. A genuinely new construction is worth something, but it is a published-literature object, not a trade secret |
| `baseline_raw_score` | 0.0 | The first scoring submission becomes the de facto floor |
| `lower_is_better` | false | Score is the mean ratio of the submission's minimum distance to the reference's; higher is better |
| `evaluate.timeout_s` | 1200 | Worst case is miner-chosen: 200 tasks x 4000 ms deadline = 800 s if every call stalls, plus startup. Sits at 67% of budget |
| `referee.timeout_s` | 1500 | Covers the same 800 s worst case plus the reference search and 200 record writes |
| `submission_fee` | platform default | Nothing competition-specific |

**Timeout arithmetic:** the referee's own work is a real search, not a formula, so it was
measured: 0.22 s, 0.55 s and 0.35 s per task for [24,10], [24,12] and [32,11] on 2 heavily
contended cores, which is about 70 s over the 200-task fixture. 800 s of worst-case player
stalling plus 70 s of our own work plus record writes sits comfortably inside 1500 s.

This is only affordable because `weight_profile` in the referee is vectorised — all 2^k
codewords are formed at once by XOR-folding an index table, rather than by a Python
Gray-code walk. `tests/test_goodcodes.py` checks the vectorised version against the plain
walk on 200 random codes. The scalar version would have put the referee's own work at
roughly 20 minutes a round, on the critical timeout.

## 4. Round variation & evaluation sizing

**Sizing:** 200 tasks, inside the 100–400 band for CPU work.

**Difficulty is stationary, conditions rotate.** Three strata at fixed proportions —
[24,10] with 4 imposed rows (70), [24,12] with 3 (70), [32,11] with 3 (60) — and a floor on
the imposed subcode's own minimum weight. What rotates every round is which codewords of
the known-good parent are drawn as the fixed rows, derived from the platform-injected
`SEED` through a BLAKE2b task RNG. No round generator is needed.

**(n, k) is restricted by the input schema** to the three pairs with a recorded known-good
parent code. That is deliberate: without a parent, an instance has no reachable ceiling and
the competition is back to the defect described below. The referee also checks at runtime
and scores such a task 0 rather than raising, so a malformed round cannot be charged to the
field as a referee failure.

**The defect this competition had, and the state of the fix.** The first design drew the
fixed rows at random subject only to a weight floor. Random rows of weight n/2 almost never
sit inside a good code, so the best completion of a random subcode was well below the
record and nobody knew where. The ceiling was neither reachable nor known, and the measured
headroom turned out to be the climber's luck: giving the solver 2.5x its budget closed it
to zero. The fix, carried over from the source that was ported, draws the fixed rows as
codewords of a code known to be good for the parameters, so a completion at that code's
distance provably exists. `referee/goodcodes.py` holds the parents and
`tests/test_goodcodes.py` verifies each one's distance exhaustively — the table is asserted,
not trusted.

**Measured on the fixture at seed 12345** (full 200 tasks, `tests/run_local.py`):

| submission | raw score | mean distance / ceiling |
|---|---|---|
| baseline (shipped, 2 restarts x 150 moves) | 0.9825 | 0.721 |
| reference at its own budget, 1.0x (parity check) | 1.0014 | 0.735 |
| the same untargeted search at **2.5x** the reference budget | 1.0508 | 0.772 |
| targeted search at 15x the reference budget (not shipped) | 1.1117 | 0.815 |
| every adversarial submission | 0.0000 | 0.000 |

**Headroom, and how much of it is compute. This is the part to read.**

* stronger − baseline = **+0.1291**.
* stronger − reference at 1x = **+0.1103** (11.0%).
* stronger − reference at **2.5x** = **+0.0609** (6.1%).

So it does **not** collapse under the larger budget, which is what the earlier design did.
But it is honest to say that a substantial part of the 11.0% is bought with compute: 2.5x
the budget alone takes the untargeted search from 1.0014 to 1.0508, so roughly 45% of the
measured margin is budget and roughly 55% is the targeted move set.

**What makes the rest structural is the ceiling, not the ladder.** The budget ladder is
flattening — distance/ceiling goes 0.735 at 1x, 0.772 at 2.5x, 0.815 at 15x, so a further
6x of budget buys 4.3 points after 1.5x extra budget bought 3.7 — and even at 15x the
search sits at 81.5% of a distance that is reachable on *every* instance by construction.
That remaining 18.5 points is what this competition is paying for, and closing it needs
coding theory rather than a longer climb. The manifest cannot demonstrate that closure,
because a reference solver that reached the ceiling would be handing out the construction;
`goodcodes.py` is what guarantees the target exists.

**Caveat the maintainer should hold onto.** Because part of the margin is budget, early
rounds will reward whoever spends the most compute inside the per-call deadline, and the
leaderboard may move for reasons that are not method. The diagnostic that tells the two
apart is mean distance/ceiling: a compute winner plateaus near 0.82, a method winner goes
past it.

**Axes deliberately held back from launch rounds:** other (n, k) pairs with recorded good
codes, more imposed rows, and weight floors above the current ones.

## 5. Threat-model questionnaire

**Attack the referee instead of the task.** Every player response goes through one boundary
function that validates type, dtype kind, shape, finiteness, binariness and the claimed
distance's type and range, and returns a *reason string* rather than raising.
`dtype.kind in "biuf"` is used rather than `issubdtype(..., np.number)` — `timedelta64`
subclasses `signedinteger`, passes the latter, and then raises on the integrality check. A
`timedelta64` submission is in the adversarial set and scores 0.0000. Evaluation of a
parsed solution is additionally wrapped in a broad `except`, so even an unforeseen shape
resolves to a scored zero rather than a referee failure.

**Overclaim the distance.** The claimed distance is checked against an exact recomputation
and must match exactly — an overclaim and an underclaim are both rejected, because a claim
nobody checks is not a claim. `overclaimed distance` is in the adversarial set and scores
0.0000.

**Ignore the containment constraint.** The fixed rows must lie in the submitted code's row
space, checked by GF(2) echelon reduction. `ignores fixed rows` scores 0.0000. Rank
deficiency is rejected before that, so a degenerate generator cannot score either.

**Fail profitably.** Every failure path resolves to ratio 0.0 for that task. A submission
that raises, stalls to the deadline or returns nothing scores exactly 0.0.

**Exploit the aggregation.** All 200 tasks are required and a rejected task contributes 0.0
rather than dropping out of the denominator. Per-task ratio is clamped at 5.0.

**Reach the answer without solving.** The observation carries `n`, `k` and the fixed rows,
built field by field. The parent good code, the ceiling it guarantees, and the referee's
own search randomness never reach the player sandbox. The legacy in-process form passed
`instance.seed` to the submission so it could seed its own RNG deterministically; that is
removed, because a seed a miner can read is a seed a miner can precompute against. A
submission wanting determinism uses its own fixed seed, as the shipped baseline does.

**The seed.** Tasks carry conditions only. All randomness derives from the platform's
`SEED` through `blake2b("apex-ecc-v1|seed|index|label")`. The per-task record carries
conditions, distances and the ceiling, and never the seed.

**Known weakness, stated plainly.** The fixed rows are drawn from the *same* parent code
every round for a given (n, k) — the Golay code for [24, 12] and [24, 10], extended BCH for
[32, 11]. A miner who recognises the parent from the fixed rows can complete the subcode
back to the parent and score the ceiling exactly. That is not a bug — recognising the
structure *is* the coding theory this competition is paying for, and it is the intended
winning move — but it means the competition has a known best answer that, once found, is
reachable every round by everyone. Expect the board to converge on the ceiling and then
tie. When it does, the fix is more (n, k) pairs with different parent families, not a
different objective.

**Degenerate solutions.** Empty, constant, all-ones, zero-matrix, containment-ignoring,
overclaiming, malformed, NaN, non-binary, wrong-shape, out-of-range-distance, raising and
`timedelta64` submissions all score 0.0000 against a baseline of 0.9825.

**Layer-2 screen: not needed.** `artifact_type: code`; the attack surface is bounded by the
sandbox (no egress, 2 CPU, 2 GiB, 1200 s) plus the Layer-1 AST screener with `socket` and
`subprocess` added to the forbidden modules.

## 6. GPU justification

Not applicable — `process_type: cpu`, `gpu_count: 0`.

## 7. What happens next

Blocking before onboarding: **image digests are placeholders.** They fill in after the
first tagged release builds and pushes both images via `.github/workflows/release.yml`,
which also produces the cosign signature the platform verifies. `apex-dev screen` reports
this and will pass once the digests are real.
