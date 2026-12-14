# Competition Onboarding Manifest: `quantum_circuit_compilation`

Ported from the legacy openkit `quantum_circuit_compilation` challenge. Its three tracks
(`q3-depth60`, `q4-depth110`, `q5-depth180`) are dials on the same question — more wires,
longer circuits, redundancy slid further apart — so they are strata of **one** competition
rather than three competitions.

## 1. Goal statement & alignment plan

**What a winning solution should be:** a circuit optimiser that can see redundancy no
pairwise rule reaches — a *template* rewriter, a peephole over a canonicalised form, or a
search over equivalent circuits. A winner should be the kind of pass you would add to a
real compiler, not a rule fitted to this generator's three expansion moves.

**Checks derived from it:**

1. A winner's margin should hold on 3, 4 and 5 qubits. A margin that appears only at 5
   qubits is a commutation-distance effect; one that appears only at 3 is a locality
   effect.
2. A winner should beat peephole-plus-commutative-cancellation, which is the shipped
   reference and is what Qiskit already does. Beating it means finding redundancy that
   pairwise cancellation cannot express.
3. Gate counts should approach the planted core length (mean 39.2 on the fixture) without
   dropping below it on many tasks — a submission far below the core on a given task is
   worth inspecting, since the core itself is not claimed to be optimal.

**Secondary diagnostics, tracked and not ranked on:** per-stratum mean ratio, mean gate
count against the planted core length, and the rejection rate for circuits that do not
implement the target unitary.

## 2. Deliverables

| Item | Where |
|---|---|
| `spec.yaml` | `apex.competition.v1`, kind `solo`, `process_type: cpu` |
| Player image | `player/` — gym_v1 server, submission at `/app/submission.py` |
| Referee image | `referee/` — circuit generator, unitary check, reference optimiser, scoring |
| `input_schema` | `input.schema.json`, fixture at `fixtures/input.json` (200 tasks) |
| Baseline submission | `player/submission.py` — literal-adjacency peephole; scores 0.6389 |
| Adversarial set | `tests/run_local.py` — all must score 0 |
| Round generator | none; the platform-injected per-round seed is sufficient (see §4) |
| Layer-2 screen | none; the Layer-1 AST screener plus the sandbox is enough (see §5) |

## 3. Ops parameters

| Parameter | Proposed | Reason |
|---|---|---|
| `round_length_in_days` | 1 | CPU-cheap evaluation; fast turnaround keeps the field iterating |
| `submission_reveal_days` | 1 | Production default; these are published compiler passes with no IP to protect |
| `baseline_raw_score` | 0.0 | The first scoring submission becomes the de facto floor. Returning the circuit unchanged is valid and scores 0.4451, but it is not a defensible floor to pay for |
| `lower_is_better` | false | Score is the mean ratio of the reference's gate count to the submission's; higher is better |
| `evaluate.timeout_s` | 1200 | Worst case is miner-chosen: 200 tasks x 4000 ms deadline = 800 s if every call stalls, plus startup. Sits at 67% of budget |
| `referee.timeout_s` | 1500 | Covers the same 800 s worst case plus generation, two unitary simulations per task and 200 record writes |
| `submission_fee` | platform default | Nothing competition-specific |

**Timeout arithmetic:** measured referee-side compute over the whole 200-task fixture is
about 10 s on 2 heavily contended cores, including the reference optimiser and the unitary
check. The binding term is entirely the per-call deadline, not our work. Gate unitaries are
cached by `(gate, a, b, qubits)`, which is what keeps the check cheap on a hostile
submission at the 4x length cap.

## 4. Round variation & evaluation sizing

**Sizing:** 200 tasks, inside the 100–400 band for CPU work.

**Difficulty is stationary, conditions rotate.** Three strata at fixed proportions — 3
qubits (70), 4 qubits (70), 5 qubits (60) — with the planted core length and the obfuscated
target length each varied over a small grid around the legacy track values, and the slide
distance fixed per stratum at 2 / 4 / 7. What rotates every round is the circuit draw
within each stratum, derived from the platform-injected `SEED` through a BLAKE2b task RNG.
No round generator is needed.

**Measured on the fixture at seed 12345** (full 200 tasks, `tests/run_local.py`):

| submission | raw score | mean gates |
|---|---|---|
| baseline (shipped, literal peephole) | 0.6389 | 79.8 |
| reference run as a submission (parity check) | 1.0000 | 49.5 |
| template rewriting (not shipped) | 1.3732 | 37.5 |
| returning the circuit unchanged | 0.4451 | 113.2 |
| every adversarial submission | 0.0000 | — |

Planted core length averages 39.2 gates.

**Headroom, stated two ways:**

* stronger − baseline = **+0.7343**.
* stronger − reference = **+0.3732**. This is the honest number and it is **structural, not
  budgetary**, which is the strongest claim any of the seven ported competitions can make.
  Both the reference and the stronger solver are fixpoint iterations: they stop when no
  rewrite applies, so neither improves with more time, and `MAX_PASSES` is a safety rail
  rather than a budget. The entire 37.3% is one capability the reference lacks — the
  five-gate Hadamard-conjugated-CX template, which no pairwise cancellation rule can
  express.
* Note the stronger solver reaches 37.5 gates against a planted core of 39.2, i.e. it
  already finds circuits slightly shorter than the core the generator planted. That is not
  an error — the core is a random word, not a minimal one — but it does mean the remaining
  headroom above the stronger solver is unknown and probably smaller than 37%.

**Axes deliberately held back from launch rounds:** 6 qubits, circuits above 200 gates,
slide distances above 7, and expansion moves other than the three in the generator.

## 5. Threat-model questionnaire

**Attack the referee instead of the task.** Every player response goes through one boundary
function that validates type, dtype kind, shape, length, the 4x length cap, finiteness,
integrality, range, gate ids, qubit indices and CX control-target distinctness, and returns
a *reason string* rather than raising. `dtype.kind in "biuf"` is used rather than
`issubdtype(..., np.number)` — `timedelta64` subclasses `signedinteger`, passes the latter,
and then raises on `floor`. Range is checked *before* `astype`. The length cap is what
bounds the simulation work a hostile submission can impose: at 4x a 180-gate circuit the
check is 720 products of 32x32 matrices.

**Fail profitably.** Every failure path resolves to ratio 0.0 for that task: player fault,
transport exception, malformed response, a circuit that does not match the target unitary,
a circuit over the cap, a simulation that raises. A submission that raises, stalls to the
deadline or returns nothing scores exactly 0.0.

**Exploit the aggregation.** All 200 tasks are required and a rejected task contributes 0.0
rather than dropping out of the denominator. Per-task ratio is clamped at 5.0.

**Claim a shorter circuit than you have.** There is nothing to claim: the score is the
length of the circuit submitted, and the circuit is simulated and compared to the target to
1e-8 on every entry before it scores. Dropping a gate, reversing the circuit and both are
in the adversarial set and score 0.0000.

**Reach the answer without solving.** The observation carries the circuit and the qubit
count, and nothing else. The target unitary is not transmitted — it is exactly what the
given circuit computes, so the player can form it itself, and sending it would only add
payload. The planted core length is **not** transmitted either: it would tell a submission
how much further there is to go, which is information the referee has and a miner should
not.

**The seed.** Tasks carry conditions only. All randomness derives from the platform's
`SEED` through `blake2b("apex-qcc-v1|seed|index|label")`, with separate labels for the core
and the obfuscation. The per-task record carries conditions, lengths and the planted core
length, and never the seed.

**Known weakness, stated plainly.** The instances are planted by exactly three expansion
moves (one-gate rewrites, the Hadamard-conjugated CX flip, and slid cancelling pairs). A
submission that recognises and inverts those three moves specifically will do very well
without being a good circuit optimiser in general. That is the same trade the legacy
challenge made — uniformly random Clifford+T words have no redundancy and no headroom — and
it is the reason the alignment checks in §1 look for a margin that holds across qubit
counts rather than at one. If the leaderboard converges on an inverter of this generator,
the fix is more expansion moves, not a different objective.

**Degenerate solutions.** Empty, constant, dropped-gate, reversed, malformed, NaN,
wrong-width, bad-gate-id, out-of-range-qubit, negative-entry, over-the-cap, raising and
`timedelta64` submissions all score 0.0000 against a baseline of 0.6389. The one partial
case is returning the circuit unchanged at 0.4451 — always correct, always poor, not an
exploit.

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
