# Competition Onboarding Manifest: `preimage_high_round`

> **NOT RECOMMENDED FOR DEPLOYMENT AS IT STANDS, AND NOT ALONGSIDE `preimage_low_round`.**
> Measured headroom above the shipped baseline is **−0.042 for the algorithmic improvement
> tried** and **+0.166 for eight times the compute**. On independent 200-task fixtures this
> competition and `preimage_low_round` score within 0.006 of each other at every point of
> comparison: they are the same competition at a different dial setting, not two attack
> regimes. See §4 for the measurements and §7 for what to change.

## 1. Goal statement & alignment plan

**What a winning solution should be:** a search that finds partial preimages of a full-
diffusion ARX hash using fewer hash evaluations than uniform best-of-N — a better candidate
stream, a better use of locality, anything that beats the birthday-style baseline at equal
work. At sixteen rounds there is no structure to exploit, so the only honest win is search
efficiency.

**Checks derived from it:**

1. A winner's margin should hold across all three strata, not come from one.
2. A winner should beat the shipped reference at *comparable* hash counts. A submission that
   only wins by hashing more has not found anything, and the budget is advisory (§5).
3. Per-task ratios should be broadly distributed, not one spiked task carrying the mean.

**Secondary diagnostics, tracked and not ranked on:** per-stratum mean ratio, the spread of
per-task ratios, and the fraction of tasks within ±1 bit of the reference.

## 2. Deliverables

| Item | Where |
|---|---|
| `spec.yaml` | `apex.competition.v1`, kind `solo`, `process_type: cpu` |
| Player image | `player/` — gym_v1 server, submission at `/app/submission.py` |
| Referee image | `referee/` — salt and target generation, the reference search, scoring |
| `input_schema` | `input.schema.json`, fixture at `fixtures/input.json` (200 tasks, 16 rounds) |
| Baseline submission | `player/submission.py` — scores **1.0005**, > 0 as required |
| Adversarial set | `tests/adversarial/` (12 submissions) — all 0.0 or a defensible near-zero |
| Headroom probes | `tests/stronger_structural.py`, `tests/stronger_budget.py` |
| Local harnesses | `tests/run_local.py` (one process), `tests/run_sandboxed.py` (two processes) |
| Round generator | none; the platform-injected per-round seed is sufficient (see §4) |
| Layer-2 screen | none; the Layer-1 AST screener plus the sandbox is enough (see §5) |

## 3. Ops parameters

| Parameter | Proposed | Reason |
|---|---|---|
| `round_length_in_days` | 1 | CPU-cheap evaluation; fast turnaround keeps the field iterating |
| `submission_reveal_days` | 1 | Production default. Nothing here carries IP worth protecting |
| `baseline_raw_score` | 0.0 | The first scoring submission becomes the floor. A *valid but worthless* submission still earns about 0.059 (§5), so a non-zero floor at that level would be defensible if the board is polluted |
| `lower_is_better` | false | Score is the mean ratio of matched leading bits to the reference's |
| `evaluate.timeout_s` | 1200 | 200 tasks × 2500 ms deadline = 500 s if every call stalls, plus startup — ~45% of budget |
| `referee.timeout_s` | 1800 | Covers the same 500 s plus the referee's reference searches (measured 23.5 s for 200 tasks on 2 cores) and 200 record writes |
| `submission_fee` | ≈$1 | Platform default |

**Timeout arithmetic (measured, this machine, 2 cores):** the referee's own work over the
full fixture is 23.5 s end to end against a fast submission — more than the 6-round
competition because sixteen rounds is more hashing per candidate. MiniARX runs at ~7.6 M
hashes/s at 16 rounds, so the fixture's 2^18 budget is ~35 ms per task against a 2500 ms
deadline: a 70× margin, which is the competition's central weakness (§5).

## 4. Round variation & evaluation sizing

**Sizing:** 200 tasks per evaluation, inside the 100–400 band for CPU.

**Difficulty is stationary, conditions rotate.** Three strata at fixed proportions every
round — 70 tasks at 8 targets / 2^18 budget, 65 at 4 targets / 2^18, 65 at 6 targets / 2^16.
What rotates is the salt and the targets within each stratum, derived from the
platform-injected `SEED` via a BLAKE2b task RNG. No round generator is needed. A table
precomputed against one round's salts is worthless against the next.

**Axes deliberately held back from launch rounds:** round counts above 20, budgets above
2^20, and target counts above 8.

### The thing the maintainer most needs to know

**This is not a different regime from `preimage_low_round`.** MiniARX reaches full diffusion
by four rounds, because one "round" here is two ChaCha quarter-rounds plus a word rotation on
a four-word state. Measured on 200 000 samples per row:

| Rounds | Mean avalanche weight (single input-bit flip) | Max single-bit differential bias |
|---|---|---|
| 4 | 32.02 / 64 | 0.0043 |
| 6 | 31.94 / 64 | 0.0044 |
| 10 | 32.03 / 64 | 0.0039 |
| 16 | 32.02 / 64 | 0.0045 |

Three standard errors is 0.0034 and 4096 (input bit, output bit) pairs were scanned, so a
maximum near 0.0043 is noise. Sixteen rounds buys nothing over six because six already buys
nothing over four.

The scores agree, on independent 200-task fixtures:

| | `preimage_low_round` (r6) | `preimage_high_round` (r16) |
|---|---|---|
| baseline | 1.0011 | **1.0005** |
| equal-budget hill climb | 0.9553 | **0.9586** |
| 8× budget, same algorithm | 1.1724 | **1.1668** |

**Headroom, stated plainly.** Against the shipped baseline of 1.0005:

* **algorithmic headroom = −0.042.** The equal-budget bit-flip hill climb is *worse* than
  uniform best-of-N. That is the expected result for a random function: there is no
  neighbourhood structure to climb.
* **budgetary headroom = +0.166.** The same algorithm at 8× the hash count.

The objective is matched leading bits, whose expectation grows as log2(evaluations), so even
the budget axis is log-compressed: a 1000× speedup buys roughly +0.55. This board rewards
CPU and compresses everything else.

## 5. Threat-model questionnaire

**Attack the referee instead of the task.** Every player response is normalised through a
single boundary function that validates type, arity, dtype kind, dimensionality, finiteness,
integrality and range, and returns a *reason string* rather than raising. The list path is
pure Python because a legitimate message reaches 2^64−1 and numpy's int64 path cannot hold
it; the array path uses `dtype.kind in "biuf"` rather than `issubdtype(..., np.number)`,
because `timedelta64` subclasses `signedinteger`, passes the latter, and then raises. Range
is checked *before* the uint64 cast, because a value at or past 2^64 wraps silently into a
valid-looking message.

**Fail profitably.** Every failure path resolves to ratio 0.0 for that task: player fault,
transport exception, malformed response, wrong arity, non-finite entry. Verified over the
full fixture in `tests/adversarial/`, and again over the HTTP path in `tests/run_sandboxed.py`
— where a raising submission kills the player's request handler and the referee simply books
a zero.

**Exploit the aggregation.** All 200 tasks are required and a rejected task contributes 0.0
rather than dropping out of the denominator. Per-task ratio is clamped at 5.0. The
denominator is the reference's matched-bit mean, bounded below because every target is the
digest of a real message.

**Reach the answer without solving.** The submission runs in a separate sandbox and sees only
targets, rounds, salt, work budget and the two width constants. The secret messages are
generated referee-side and never transmitted; the observation is built field by field from
primitives, so the instance object cannot leak through a field nobody looked at.
`tests/adversarial/a12_probe_observation.py` walks the observation for anything outside the
documented public set and returns what it finds; it scores 0.0588, the floor, not a leak. The
per-task record carries conditions and never the seed.

**The open weakness: `work_budget` is advisory.** It bounds the *reference* search, which
runs referee-side; the submission is bounded by a 2500 ms wall clock instead. A miner with a
faster inner loop evaluates more candidates and scores higher for it. This is the exploit
surface that is **not closed**, and §4 shows it is also the only surface with positive
headroom. Nothing in `raw_score` is measured in wall-clock time — the deadline only decides
whether a response counted — but the board still ranks throughput.

**Degenerate solutions.** Measured over the full 200-task fixture against a baseline of
1.0005: empty, scalar, malformed, NaN, wrong-arity, out-of-range, `timedelta64` and raising
submissions all score 0.0000. All-zero messages, one random draw per target, echoing the
targets back, and the observation probe score 0.055–0.059 — about one matched bit against the
reference's eighteen.

**Layer-2 screen: not needed.** The attack surface is bounded by the sandbox (no egress,
2 CPU, 2 GiB) plus the Layer-1 AST screener with `socket` and `subprocess` added to the
forbidden modules. There is nothing in the player sandbox worth reaching.

## 6. GPU justification

Not applicable — `process_type: cpu`, `gpu_count: 0`. The advisory-budget weakness in §5
would be considerably worse on GPU.

## 7. What happens next

**Blocking, mechanical:** image digests are placeholders. They fill in after the first tagged
release builds and pushes both images via `.github/workflows/release.yml`, which also
produces the cosign signature the platform verifies.

**Blocking, design.** Same three options as `preimage_low_round`, and the first is the one
worth doing:

1. **Make the hash a counted referee-side oracle,** as `discrete_log_prime` does with its
   group. The player asks for batches of hash evaluations over gym_v1 and is scored on
   matched bits per evaluation *charged*. That converts an unbounded compute race into a
   well-posed search-efficiency question and closes the advisory-budget hole outright. The
   architecture already exists in this repo.
2. **Or redesign the permutation** so that low round counts are genuinely weak (one
   quarter-round per round), which would make the low/high split mean something. The
   avalanche table in §4 is the test to re-run.
3. **Or ship exactly one of the two preimage competitions,** labelled honestly as a
   throughput board. Shipping both would put two near-identical compute races on the
   platform, which is worse than shipping neither.
