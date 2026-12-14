# Competition Onboarding Manifest: `preimage_low_round`

> **NOT RECOMMENDED FOR DEPLOYMENT AS IT STANDS.** Measured headroom above the shipped
> baseline is **negative for every algorithmic improvement tried** and **+0.17 for eight
> times the compute**. The premise this competition was split on — that six rounds of MiniARX
> is a different attack regime from sixteen — **does not hold for this hash**, and that is
> measured, not assumed (§4). Read §4 and §5 before scheduling a round. The package is
> complete, validated and correct; the problem is the *problem*, and §7 says what to change.

## 1. Goal statement & alignment plan

**What a winning solution should be:** a search that finds partial preimages of a
reduced-round ARX hash using fewer hash evaluations than uniform best-of-N — by exploiting
incomplete diffusion, by steering the candidate stream, or by any method that makes a
candidate more likely to agree with the target on its leading bits than a random one is.

**Checks derived from it:**

1. A winner's margin should hold across all three strata (8 targets, 4 targets, and the
   quarter-budget stratum), not come from one.
2. A winner should beat the shipped reference at *comparable* hash counts. A submission that
   only wins by hashing more has not found anything.
3. Per-task ratios should be broadly distributed, not one spiked task carrying the mean.

**Secondary diagnostics, tracked and not ranked on:** per-stratum mean ratio, the spread of
per-task ratios, and the fraction of tasks sitting within ±1 bit of the reference (a tight
cluster there means the reference search was reimplemented rather than improved on).

## 2. Deliverables

| Item | Where |
|---|---|
| `spec.yaml` | `apex.competition.v1`, kind `solo`, `process_type: cpu` |
| Player image | `player/` — gym_v1 server, submission at `/app/submission.py` |
| Referee image | `referee/` — salt and target generation, the reference search, scoring |
| `input_schema` | `input.schema.json`, fixture at `fixtures/input.json` (200 tasks) |
| Baseline submission | `player/submission.py` — scores **1.0011**, > 0 as required |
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
| `baseline_raw_score` | 0.0 | The first scoring submission becomes the de facto floor. Note that a *valid but worthless* submission still earns about 0.059 (see §5), so a non-zero floor would be defensible at that level if the board is ever polluted |
| `lower_is_better` | false | Score is the mean ratio of matched leading bits to the reference's; higher is better |
| `evaluate.timeout_s` | 1200 | Worst case is miner-chosen: 200 tasks × 2500 ms deadline = 500 s if every call stalls, plus startup. Sits at ~45% of budget |
| `referee.timeout_s` | 1800 | Covers the same 500 s plus the referee's own reference searches (measured 8.3 s for 200 tasks on 2 cores) and 200 record writes, with margin for a throttled host |
| `submission_fee` | ≈$1 | Platform default |

**Timeout arithmetic (measured, this machine, 2 cores):** the referee's own work over the
full 200-task fixture is 8.3 s end to end against a fast submission. The binding term is
entirely the per-call deadline, not our work. MiniARX runs at ~10–14 M hashes/s under numpy,
so the fixture's 2^18 budget is ~25 ms of work per task against a 2500 ms deadline — a 100×
margin, which is deliberate and is also the competition's central weakness (§5).

## 4. Round variation & evaluation sizing

**Sizing:** 200 tasks per evaluation, inside the 100–400 band for CPU.

**Difficulty is stationary, conditions rotate.** Three strata are held at fixed proportions
every round — 70 tasks at 8 targets / 2^18 budget, 65 at 4 targets / 2^18, 65 at 6 targets /
2^16. What rotates is the salt and the targets within each stratum, derived from the
platform-injected `SEED` via a BLAKE2b task RNG. No round generator is needed because the
conditions are fixed in the spec and only the draws move. A table precomputed against one
round's salts is worthless against the next.

**Axes deliberately held back from launch rounds:** round counts of 4 and 5, budgets above
2^20, and target counts above 8.

### The thing the maintainer most needs to know

**Six rounds and sixteen rounds are the same regime for this hash.** The split into
`preimage_low_round` and `preimage_high_round` assumed that shallow mixing leaves exploitable
differential structure. For MiniARX it does not, because one "round" here is two ChaCha
quarter-rounds plus a word rotation on a four-word state — a full double round. Measured:

| Rounds | Mean avalanche weight (single input-bit flip) | Max single-bit differential bias, 200 000 samples |
|---|---|---|
| 4 | 32.02 / 64 | 0.0043 |
| 6 | 31.94 / 64 | 0.0044 |
| 10 | 32.03 / 64 | 0.0039 |
| 16 | 32.02 / 64 | 0.0045 |

Three standard errors on that bias measurement is 0.0034, and 4096 (input bit, output bit)
pairs were scanned, so a maximum near 0.0043 is what pure noise produces. There is no
measurable deviation from a random function at four rounds, let alone six.

The two competitions' scores agree accordingly, on independent 200-task fixtures:

| | `preimage_low_round` (r6) | `preimage_high_round` (r16) |
|---|---|---|
| baseline | 1.0011 | 1.0005 |
| equal-budget hill climb | 0.9553 | 0.9586 |
| 8× budget, same algorithm | 1.1724 | 1.1668 |

**Headroom, stated plainly.** Against the shipped baseline:

* **algorithmic headroom = −0.046** (the equal-budget bit-flip hill climb is *worse* than
  uniform best-of-N; a random function has no exploitable neighbourhood);
* **budgetary headroom = +0.171** (the same algorithm at 8× the hash count).

The second number is real but it is a compute race, not research, and it is bounded by
log-scaling: the objective is matched leading bits, whose expectation grows as
log2(evaluations), so a 1000× speedup buys about 10 bits — roughly +0.55 on a baseline of
1.00. There is no way to make this board move quickly by being clever, and every way to make
it move by renting more CPU.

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
transport exception, malformed response, wrong arity, non-finite entry. A submission that
raises, stalls past the deadline or returns nothing scores exactly 0.0 — verified over the
full fixture in `tests/adversarial/`.

**Exploit the aggregation.** All 200 tasks are required and a rejected task contributes 0.0
rather than dropping out of the denominator, so banking easy tasks and failing hard ones
strictly loses. Per-task ratio is clamped at 5.0 so no single task can carry the mean. The
denominator is the reference's matched-bit mean, which is bounded below by construction
because every target is the digest of a real message.

**Reach the answer without solving.** The submission runs in a separate sandbox and sees only
the observation: targets, rounds, salt, work budget and the two width constants. The secret
messages the targets were hashed from are generated referee-side and never transmitted; the
observation is built field by field from primitives, so the instance object cannot leak
through a field nobody looked at. `tests/adversarial/a12_probe_observation.py` walks the
observation for anything outside the documented public set and returns whatever it finds; it
scores 0.0598, which is the floor, not a leak. The per-task record carries conditions and
never the seed.

**The open weakness: `work_budget` is advisory.** It bounds the *reference* search, which
runs referee-side, and it is only a suggestion to the submission, which is bounded by a
2500 ms wall clock instead. A miner with a faster inner loop — vectorised better, in C, on
more cores — simply evaluates more candidates and scores higher for it. This is the exploit
surface that is **not closed**, and §4 shows it is also the only surface with positive
headroom. It is not a scoring bug (nothing in `raw_score` is measured in wall-clock time; the
deadline only decides whether a response counted), but it does mean the board ranks compute.

**Degenerate solutions.** Measured over the full 200-task fixture against a baseline of
1.0011: empty, scalar, malformed, NaN, wrong-arity, out-of-range, `timedelta64` and raising
submissions all score 0.0000. All-zero messages, one random draw per target, echoing the
targets back as messages, and the observation probe all score 0.055–0.060 — a *valid but
worthless* answer earns about one matched bit against the reference's eighteen. That floor is
defensible rather than exploitable, but it is why `baseline_raw_score` deserves a second look
if the board is ever populated by non-attempts.

**Layer-2 screen: not needed.** `artifact_type: code` is right because the solution space is
algorithmic rather than a model artifact, and the attack surface is bounded by the sandbox
(no egress, 2 CPU, 2 GiB) plus the Layer-1 AST screener with `socket` and `subprocess` added
to the forbidden modules. There is nothing in the player sandbox worth reaching.

## 6. GPU justification

Not applicable — `process_type: cpu`, `gpu_count: 0`. Note that the advisory-budget weakness
in §5 would be considerably worse on GPU.

## 7. What happens next

**Blocking, mechanical:** image digests are placeholders. They fill in after the first tagged
release builds and pushes both images via `.github/workflows/release.yml`, which also
produces the cosign signature the platform verifies. `apex-dev screen` reports this and will
pass once the digests are real.

**Blocking, design.** Do not schedule a round until one of these is done:

1. **Make the hash a counted referee-side oracle,** exactly as `discrete_log_prime` does with
   its group. The player would ask for batches of hash evaluations over the gym_v1 protocol
   and be scored on *matched bits per evaluation charged*. That converts an unbounded compute
   race into a well-posed search-efficiency question, closes the advisory-budget hole
   completely, and gives the objective a denominator the miner cannot inflate. It is the
   single change that would make this competition worth deploying, and the architecture for
   it already exists in this repo.
2. **Or replace MiniARX with a construction that is actually weak at low round counts** — one
   quarter-round per round rather than two, so that diffusion is genuinely incomplete at 4–6
   rounds and the low/high split means something. The avalanche table in §4 is the test to
   re-run; a usable low-round target should show clear deviation from 32/64.
3. **Or ship only one of the two preimage competitions** and label it honestly as a
   throughput board. Shipping both as if they were different problems would put two
   near-identical compute races on the platform.
