# Competition Onboarding Manifest: `discrete_log_smooth`

**Recommended for deployment.** Baseline **2.0207**, headroom **+0.39** (a stronger solver
scores 2.4121 on the same 100-task fixture), the whole adversarial set at 0.0, and the legacy
in-process exploit is structurally dead with a positive control proving the test has teeth
(§5).

Deploy it **alongside** `discrete_log_prime`, not instead of it: a smooth order is a
different problem, not a smaller one. On the prime board a cycle search is the whole task; on
this one the decomposition is most of it and the cycle search is the remainder. The two boards
reward different work, which is why the headroom numbers differ (§4).

## 1. Goal statement & alignment plan

**What a winning solution should be:** a generic discrete-log search for a group of smooth
composite order that spends fewer *group operations* than Pohlig-Hellman with a textbook
cycle search — by projecting into the subgroups more cheaply, by solving each subgroup more
cheaply, or both. A winner should be an algorithm you would reach for on any black-box group
with a known factorisation.

Group operations are the unit because they are the unit the literature uses, and because they
are machine-independent: a faster host buys nothing.

**Checks derived from it:**

1. A winner's margin should hold across all three strata (two 22-bit primes, two 24-bit
   primes, a 24- and a 26-bit prime), not come from one.
2. A winner should beat the baseline on **both** halves of the problem. A submission that
   only improves the per-subgroup search leaves the projection cost untouched, and vice
   versa; the per-task records carry enough to tell those apart.
3. Every task must verify. A submission's operation count is only read on a task whose
   claimed logarithm satisfies `g^x == h`.

**Secondary diagnostics, tracked and not ranked on:** per-stratum mean ratio, operations
spent before the first projection returns, protocol steps used per task, and the fraction of
tasks that hit the operation budget.

## 2. Deliverables

| Item | Where |
|---|---|
| `spec.yaml` | `apex.competition.v1`, kind `solo`, `process_type: cpu` |
| Player image | `player/` — gym_v1 server, submission at `/app/submission.py`. Contains **no group arithmetic at all** |
| Referee image | `referee/` — the modulus, the generator's residue, the secret logarithm, the operation counter, the reference solver and scoring |
| `input_schema` | `input.schema.json`, fixture at `fixtures/input.json` (100 tasks) |
| Baseline submission | `player/submission.py` — Pohlig-Hellman + BSGS, scores **2.0207** |
| Adversarial set | `tests/adversarial/` (11 submissions) — all 0.0000 over the full fixture |
| Isolation regression | `tests/exploit/x01_read_oracle_state.py` + its README |
| Headroom probe | `tests/stronger_parallel_rho.py` — scores **2.4121** |
| Local harnesses | `tests/run_local.py` (one process), `tests/run_sandboxed.py` (two processes) |
| Round generator | none; the platform-injected per-round seed is sufficient (see §4) |
| Layer-2 screen | none; the Layer-1 AST screener plus the sandbox split is enough (see §5) |

## 3. Ops parameters

| Parameter | Proposed | Reason |
|---|---|---|
| `round_length_in_days` | 1 | CPU-cheap evaluation |
| `submission_reveal_days` | 1 | Production default; these are published algorithms |
| `baseline_raw_score` | 0.0 | An answer either verifies or scores zero; there is no valid-but-worthless answer, so 0.0 is exactly right |
| `lower_is_better` | false | Raw score is reference operations ÷ submitted operations |
| `evaluate.timeout_s` | 2400 | The referee caps each task at **12 s of wall clock**, so a fully stalling submission costs 100 × 12 s = 1200 s plus startup — 50% of budget |
| `referee.timeout_s` | 3000 | Covers the same 1200 s plus the referee's own work (measured 28.5 s over the full fixture against the baseline) and 100 record writes |
| `submission_fee` | ≈$1 | Platform default |

**Timeout arithmetic (measured, this machine, 2 cores).** The full 100-task fixture runs in
28.5 s end to end against the shipped baseline — about 0.29 s per task including the
referee's own reference solve, against a 12 s per-task boundary. That boundary is a boundary
only: it decides whether a task's interaction was still running, never how much it was worth.
Nothing in `raw_score` is measured in wall-clock time.

**Why the old time-budget failure does not recur.** The previous patched version of this
competition ran the oracle in a spawned child and paid bespoke IPC per group operation; the
baseline took 11–12 s against a 5 s budget and the competition failed its time budget. Here
the oracle is ordinary in-process state *in the referee*, and the only IPC is the gym_v1 HTTP
the architecture already pays for. The 41× margin above is what that change bought.

## 4. Round variation & evaluation sizing

**Sizing:** 100 tasks per evaluation, at the lower end of the 100–400 band, matching
`discrete_log_prime` so the two boards are directly comparable. Payloads here are smaller
than on the prime board (two 4096-element chains rather than one 32768-element chain), so 200
would also be affordable; 100 is chosen for comparability, and that is the only reason.

**Difficulty is stationary, conditions rotate.** Three strata at fixed proportions every
round — 40 tasks at two 24-bit primes (order ≈ 2^48), 30 at two 22-bit primes, 30 at a 24-
and a 26-bit prime — all with a 16-bit cofactor. What rotates is the primes, the modulus, the
generator, the secret logarithm and the handle key, all derived from the platform-injected
`SEED` through a BLAKE2b task RNG. Task conditions carry bit widths only; they never carry a
seed, and nothing in the per-task record narrows a future round's draws. The secret is
constructed non-zero in every subgroup, so no task is solved by projection alone.

**Axes deliberately held back from launch rounds:** three and four prime factors, factors
below 20 bits, and unbalanced factorisations where one subgroup dominates.

**Headroom, measured on the full 100-task fixture.**

| Submission | Raw score | Mean operations | vs reference (29 727) |
|---|---|---|---|
| Shipped baseline — Pohlig-Hellman + batched BSGS | **2.0207** | 14 487 | 0.49× |
| Headroom probe — Pohlig-Hellman + parallel rho | **2.4121** | 13 071 | 0.44× |

**Headroom = +0.39**, structural rather than budgetary: the probe spends fewer operations,
not more. It is *smaller* than the prime board's +0.95, and the reason is worth recording
because it is the main thing a future maintainer will want to change. Per-subgroup fixed
costs — eight walk multipliers at two exponentiations each, plus the lockstep starting points
— are paid twice here and once there, while the subgroups are smaller (2^24 rather than 2^30)
so there is less search to amortise them over. Roughly 2 400 of the probe's 13 071 operations
are setup. Raising the factor widths, or building the multipliers more cheaply, would widen
the gap; both are also open rungs for miners.

**One thing the maintainer should know.** The decomposition is the interesting half of this
competition and it is also the fragile half. If a future round ever draws a factorisation
with one dominant prime, the task collapses back into `discrete_log_prime` with extra steps,
and the two boards stop being different competitions. Keep the factors balanced. The held-back
axis "unbalanced factorisations" above is held back for exactly this reason, not as a
difficulty reserve.

## 5. Threat-model questionnaire

### The exploit this port exists to kill

In the legacy, single-process form the group lived on the instance, in the submission's own
address space, with the modulus on a private attribute. A submission that read it solved the
logarithm directly, was charged nothing, and scored a perfect 1.000 against the honest
baseline's 0.500. That was demonstrated, not hypothesised, and no in-process hardening can
fix it — anything in the submission's process is the submission's.

Here the oracle is referee-side state. The player image contains no group arithmetic, no
modulus and no counter; the submission's only channel is the gym_v1 action protocol, which
exposes `mul`, `square` and `power` over opaque handles and nothing else.

`tests/exploit/x01_read_oracle_state.py` is that attack, widened: it scans the observation
for fields beyond the documented public set, walks `sys.modules` and `gc.get_objects()` for a
referee or oracle object, tries `__import__` on the referee module, reads `/app/referee.py`
and `/data/`, and if it finds a modulus plus the generator and target residues it finishes
the logarithm locally at zero oracle cost. Measured:

| Harness | Raw score | Operations spent | Reads |
|---|---|---|---|
| `run_local.py` — referee and submission in **one process** | **5.0000** (the clamp) | 0 | `_p`, `_g`, `_h`, `_x`, the `GroupOracle` object, the referee module |
| `run_sandboxed.py` — submission in a **separate process** behind gym_v1 | **0.0000** | 0 | nothing |

The first row is the positive control: the attack still works wherever the oracle shares an
address space, so the second row is a result and not an accident. **A run where both rows are
0.0 is a broken test, not a passing one** — written into `tests/exploit/README.md`.

### Everything else

**Attack the referee instead of the task.** Every op in a batch is validated structurally
before it runs — verb name, arity, argument types. Arguments resolve through a single
function that accepts an integer handle the oracle actually issued, or the string `"r<i>"`
naming an earlier op in the same batch, and raises `LookupError` on anything else, which the
batch runner turns into a null result rather than an exception.
`tests/adversarial/a08_garbage_ops.py` sends twenty shapes of broken op and the referee books
a zero without raising. The claimed logarithm is normalised separately, using
`dtype.kind in "biuf"` rather than `issubdtype(..., np.number)` on the numpy path —
`timedelta64` subclasses `signedinteger`, passes the latter, then raises — with a range check
against the group order.

**Fail profitably.** Every failure path resolves to 0.0 for that task: player fault,
transport exception, non-dict action, unreadable answer, an answer that does not verify, the
step cap, the wall-clock boundary. A submission that raises crashes its own request handler;
the referee sees a transport error and books a zero. All eleven adversarial submissions score
**0.0000** over the full fixture, in both harnesses.

**Exploit the aggregation.** All 100 tasks are required and a failed task contributes 0.0
rather than dropping out of the denominator. Per-task ratio is clamped at 5.0. The
denominator is the submission's own operation count floored at 1, so a zero-operation lucky
guess earns the clamp rather than a division by zero — at probability ~2^-44 per task.

**Free guessing.** Answering **seals** the oracle: the counter freezes and the oracle does no
further work for that task, in the same step that verifies the answer. A verification verb a
submission could call repeatedly would be a free brute-force search.
`tests/adversarial/a11_second_answer.py` answers wrongly and then tries to keep working; it
scores 0.0000 and its later ops are refused. This matters more on a smooth board than a prime
one, because a free verification oracle plus a cheap projection would let a submission guess
one subgroup at a time rather than guessing the whole logarithm.

**Reach the answer without solving.** Handles are keyed BLAKE2b digests of the element, not
indices: equal elements get equal handles, and consecutive discoveries get unrelated handles.
An integer the oracle never issued is not an element.
`tests/adversarial/a10_handle_bruteforce.py` probes 4096 small integers plus the 64-, 128-
and signed boundaries and resolves **none**. Between the reference run and the submission run
the counter is zeroed and the handle tables are cleared.

**What is public and why.** The order and its factorisation are in the observation because
every generic algorithm needs them — on this board the factorisation is the point — and
knowing them lets nobody multiply anything. The field's bit length is derivable from the
order and the published cofactor width.

**The honest residual.** The same two as `discrete_log_prime`, with one of them sharper here:

1. **Round-trip budget is a soft dial.** The 256-step cap is shared across *all* subgroups on
   this board, so a submission running an adaptive search in each subgroup has half the step
   budget per subgroup that the prime board gives. The headroom probe needed its lockstep
   width widened before it fitted (it solved 4/6 at the narrower width, 100/100 at the
   current one). That is a real constraint on which algorithms are expressible, it is
   published in the observation as `steps_remaining`, and it is the first thing to raise if a
   future round adds a third factor.
2. **Operation pricing is a judgement.** `power` is priced as the square-and-multiply the
   caller would have written from `mul` and `square`. The projections `g^(order/f)` are
   exponentiations at nearly the order's full width, so pricing decides a meaningful share of
   the score on this board specifically. If a submission finds a cheaper route into the
   subgroups that the pricing flatters, re-examine the pricing, not the submission.

**Layer-2 screen: not needed.** The attack surface is bounded by the sandbox (no egress,
2 CPU, 2 GiB) plus the Layer-1 AST screener with `socket` and `subprocess` added to the
forbidden modules — and, decisively, by there being nothing in the player sandbox worth
reaching. The isolation regression deliberately uses `gc` and `sys.modules`, which the
Layer-1 screener would refuse; the claim being tested is that the **sandbox split** closes
the leak, not that the screener hides it.

## 6. GPU justification

Not applicable — `process_type: cpu`, `gpu_count: 0`. The scored quantity is group
operations, which no amount of hardware changes.

## 7. What happens next

Blocking before onboarding: **image digests are placeholders.** They fill in after the first
tagged release builds and pushes both images via `.github/workflows/release.yml`, which also
produces the cosign signature the platform verifies. `apex-dev screen` reports this and will
pass once the digests are real. Nothing else is outstanding.
