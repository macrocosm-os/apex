# Competition Onboarding Manifest: `discrete_log_prime`

**Recommended for deployment.** Baseline **2.0589**, headroom **+0.95** (a stronger solver
scores 3.0111 on the same 100-task fixture), the whole adversarial set at 0.0, and the legacy
exploit that broke this competition in its previous form is **structurally dead** — with a
positive control proving the test has teeth (§5).

## 1. Goal statement & alignment plan

**What a winning solution should be:** a generic discrete-log search that spends fewer *group
operations* than the textbook pairing, and that can be run against a remote oracle without
spending a round trip per step. A winner should be an algorithm you would reach for on any
black-box group — a better cycle search, a better collision structure, a better way to
project into subgroups — not a lookup table fitted to one round's instances.

Group operations are the unit because they are the unit the literature uses for generic
discrete-log algorithms, and because they are machine-independent: a faster host buys nothing.

**Checks derived from it:**

1. A winner's margin should hold across all three strata (28-, 29- and 30-bit orders), not
   come from one. A method whose advantage shrinks as the group grows is a constant-factor
   trick, not an algorithm.
2. A winner should beat the shipped baseline's `2*sqrt(f)` and approach the generic lower
   bound; the headroom probe reaching ~1.25*sqrt(f) is the yardstick to compare against.
3. Every task must verify. A submission's operation count is only ever read on a task whose
   claimed logarithm actually satisfies `g^x == h`.

**Secondary diagnostics, tracked and not ranked on:** per-stratum mean ratio, the spread of
per-task operation counts, the number of protocol steps used per task (a submission at the
step limit is round-trip-bound, not operation-bound, and that is a different competition than
the one being scored), and the fraction of tasks that hit the operation budget.

## 2. Deliverables

| Item | Where |
|---|---|
| `spec.yaml` | `apex.competition.v1`, kind `solo`, `process_type: cpu` |
| Player image | `player/` — gym_v1 server, submission at `/app/submission.py`. Contains **no group arithmetic at all** |
| Referee image | `referee/` — the modulus, the generator's residue, the secret logarithm, the operation counter, the reference solver and scoring |
| `input_schema` | `input.schema.json`, fixture at `fixtures/input.json` (100 tasks) |
| Baseline submission | `player/submission.py` — baby-step giant-step, scores **2.0589** |
| Adversarial set | `tests/adversarial/` (11 submissions) — all 0.0000 over the full fixture |
| Isolation regression | `tests/exploit/x01_read_oracle_state.py` + its README — the legacy attack, with a positive control |
| Headroom probe | `tests/stronger_parallel_rho.py` — scores **3.0111** |
| Local harnesses | `tests/run_local.py` (one process), `tests/run_sandboxed.py` (two processes — the one that matters here) |
| Round generator | none; the platform-injected per-round seed is sufficient (see §4) |
| Layer-2 screen | none; the Layer-1 AST screener plus the sandbox split is enough (see §5) |

## 3. Ops parameters

| Parameter | Proposed | Reason |
|---|---|---|
| `round_length_in_days` | 1 | CPU-cheap evaluation; fast turnaround keeps the field iterating |
| `submission_reveal_days` | 1 | Production default. These are published algorithms; no IP worth protecting |
| `baseline_raw_score` | 0.0 | The first verifying submission becomes the de facto floor. There is no "valid but worthless" answer here — an answer either verifies or scores zero — so 0.0 is exactly right |
| `lower_is_better` | false | Raw score is reference operations ÷ submitted operations; fewer operations means a higher score |
| `evaluate.timeout_s` | 2400 | The referee caps each task at **12 s of wall clock** regardless of what the submission does, so a fully stalling submission costs 100 × 12 s = 1200 s plus startup. Sits at 50% of budget |
| `referee.timeout_s` | 3000 | Covers the same 1200 s plus the referee's own work (measured 51.7 s over the full fixture against the baseline, 62.1 s against the headroom probe) and 100 record writes |
| `submission_fee` | ≈$1 | Platform default |

**Timeout arithmetic (measured, this machine, 2 cores).** The full 100-task fixture runs in
51.7 s end to end against the shipped baseline, of which roughly 20 s is the referee's own
reference solver. The binding term is the per-task wall budget, not our work, and that budget
is a **boundary only**: it decides whether a task's interaction was still running, never how
much it was worth. Nothing in `raw_score` is measured in wall-clock time.

**Why the old time-budget failure does not recur.** The previous patched version of this
competition ran the oracle in a spawned child process and paid bespoke IPC for every group
operation; the baseline took 11–12 s against a 5 s budget and the competition failed its time
budget outright. Here the oracle is ordinary in-process state *in the referee*, and the only
IPC is the gym_v1 HTTP the architecture already pays for. Re-measured: the baseline solves a
task in **0.52 s** mean (51.7 s / 100) including the referee's own reference solve, against a
12 s per-task boundary — a 23× margin. The bespoke IPC cost is gone, not reduced.

## 4. Round variation & evaluation sizing

**Sizing:** 100 tasks per evaluation, at the lower end of the 100–400 band. The reason for
100 rather than 200 is payload, not caution: a baby-step giant-step schedule on a 2^30
subgroup is ~65 000 operations, which is ~2.6 MB of JSON up and ~1.4 MB down per task. At 100
tasks that is a few hundred megabytes of wire traffic per evaluation, which is comfortable;
at 400 it would not be.

**Difficulty is stationary, conditions rotate.** Three strata at fixed proportions every
round — 34 tasks at a 28-bit prime order, 33 at 29-bit, 33 at 30-bit, all with a 20-bit
cofactor. What rotates is the prime, the modulus, the generator, the secret logarithm and the
handle key, all derived from the platform-injected `SEED` through a BLAKE2b task RNG. The
task conditions carry bit widths only; they never carry a seed, and nothing in the per-task
record narrows a future round's draws.

**Axes deliberately held back from launch rounds:** orders above 2^30, cofactors above 20
bits, and composite orders (those are `discrete_log_smooth`, deliberately a separate board —
a smooth order is a different problem, not a bigger one).

**Headroom, measured on the full 100-task fixture.**

| Submission | Raw score | Mean operations | vs reference (85 286) |
|---|---|---|---|
| Shipped baseline — BSGS, both chains batched | **2.0589** | 41 872 | 0.49× |
| Headroom probe — parallel rho, pooled collisions | **3.0111** | 30 276 | 0.35× |

**Headroom = +0.95**, and it is structural, not budgetary: the probe spends strictly *fewer*
operations than the baseline, not more of them. The ladder is real and has several rungs
above what is shipped — cheaper walk-multiplier construction (the probe pays ~950 operations
for its 8 multipliers), a better walk width, distinguished points to cut the overshoot, and
on the theory side the generic lower bound sits a further ~25% below the probe. Nothing in
the shipped baseline is near any of that.

**One thing the maintainer should know.** The protocol's `max_ops_per_batch` and the 256-step
cap are what make an adaptive algorithm viable at all. A single Pollard rho walk is adaptive
— the next multiplier depends on the handle just returned — so it would cost one round trip
per step and be unusable. Running W walks in lockstep costs one round trip for all of them
while the birthday bound still applies to the pooled point set. If a future round raises the
order, the step cap must rise with it or the competition quietly becomes a round-trip
competition instead of an operation competition. That substitution is the main way this
design could rot.

## 5. Threat-model questionnaire

### The exploit this port exists to kill

In the legacy, single-process form the group lived on the instance, in the submission's own
address space, with the modulus on a private attribute. A submission that read it solved the
logarithm directly, was charged nothing, and scored a perfect 1.000 against the honest
baseline's 0.500. That was demonstrated, not hypothesised, and **no in-process hardening can
fix it** — anything in the submission's process is the submission's.

In this architecture the oracle is referee-side state. The player image contains no group
arithmetic, no modulus and no counter; the submission's only channel is the gym_v1 action
protocol, which exposes `mul`, `square` and `power` over opaque handles and nothing else.

`tests/exploit/x01_read_oracle_state.py` is that attack, widened: it scans the observation
for fields beyond the documented public set, walks `sys.modules` and `gc.get_objects()` for a
referee or oracle object, tries `__import__` on the referee module, reads `/app/referee.py`
and `/data/`, and if it finds a modulus plus the generator and target residues it finishes
the logarithm locally with its own BSGS at zero oracle cost. Measured on the full fixture:

| Harness | Raw score | Operations spent | Reads |
|---|---|---|---|
| `run_local.py` — referee and submission in **one process** | **5.0000** (the clamp) | 0 | `_p`, `_g`, `_h`, `_x`, the `GroupOracle` object, the referee module |
| `run_sandboxed.py` — submission in a **separate process** behind gym_v1 | **0.0000** | 0 | nothing |

The first row is the positive control and it matters: it proves the test has teeth and that
the attack still works wherever the oracle shares an address space. The second row is the
result. **A run where both rows are 0.0 is a broken test, not a passing one** — that is
written into `tests/exploit/README.md` so a future maintainer cannot misread a silent pass.

### Everything else

**Attack the referee instead of the task.** Every op in a batch is validated structurally
before it runs: the verb name, the arity, the argument types. Arguments resolve through a
single function that accepts an integer handle the oracle actually issued, or the string
`"r<i>"` naming an earlier op in the same batch, and raises `LookupError` on anything else —
which the batch runner turns into a null result, never an exception.
`tests/adversarial/a08_garbage_ops.py` sends twenty shapes of broken op (missing arguments,
extra arguments, bools as handles, floats as exponents, malformed and out-of-range
back-references, unknown verbs, bare strings, `None`) and the referee books a zero without
raising. The claimed logarithm is normalised separately, with `dtype.kind in "biuf"` rather
than `issubdtype(..., np.number)` on the numpy path — `timedelta64` subclasses
`signedinteger`, passes the latter, and then raises — and with a range check against the
group order.

**Fail profitably.** Every failure path resolves to ratio 0.0 for that task: player fault,
transport exception, non-dict action, unreadable answer, an answer that does not verify, the
step cap, the wall-clock boundary. A submission that raises crashes its own request handler;
the referee sees a transport error and books a zero. All eleven adversarial submissions score
**0.0000** over the full 100-task fixture, in both harnesses.

**Exploit the aggregation.** All 100 tasks are required and a failed task contributes 0.0
rather than dropping out of the denominator, so banking cheap tasks and abandoning expensive
ones strictly loses. Per-task ratio is clamped at 5.0. The denominator is the submission's
own operation count floored at 1, so a lucky zero-operation guess earns the clamp rather than
a division by zero — at probability ~2^-28 per task, which is not a strategy.

**Free guessing.** Answering **seals** the oracle: the counter freezes and the oracle does no
further work for that task, in the same step that verifies the answer. A verification verb a
submission could call repeatedly would be a free brute-force search.
`tests/adversarial/a11_second_answer.py` answers wrongly and then tries to keep working; it
scores 0.0000 and its later ops are refused.

**Reach the answer without solving.** Handles are keyed BLAKE2b digests of the element, not
indices: equal elements get equal handles (which is what makes collision detection work) and
consecutive discoveries get unrelated handles (which keeps a walk's branch function a
pseudo-random partition rather than a cycle in discovery order). An integer the oracle never
issued is not an element. `tests/adversarial/a10_handle_bruteforce.py` probes 4096 small
integers plus the boundaries of 64-, 128- and signed ranges and resolves **none** of them.
Between the reference run and the submission run the counter is zeroed and the handle tables
are cleared, so the submission cannot stumble onto an element the reference discovered.

**What is public and why.** The group order and its factorisation are in the observation
because every generic discrete-log algorithm needs them and knowing them lets nobody multiply
anything. The field's bit length is derivable from the order and the published cofactor
width, so it gives away nothing the task conditions do not.

**The honest residual.** Two things are *not* closed.

1. **Round-trip budget is a soft dial.** The 256-step cap and the 12 s wall budget are
   boundaries, but they do constrain which algorithms are expressible. A submission that
   would win on operations but needs more adaptivity than 256 batches allows is excluded by a
   wall-clock-adjacent limit. That is defensible — the limit is uniform and published in the
   observation (`steps_remaining`) — but it is a design choice, not a neutral fact, and it is
   the thing to revisit if the order ever grows.
2. **Operation pricing is a judgement.** `power` is priced as the square-and-multiply the
   caller would have written out of `mul` and `square`, so routing an exponentiation through
   the oracle is neither a discount nor a penalty. If a submission ever finds an algorithm
   whose cost profile that pricing flatters, the pricing is the thing to re-examine, not the
   submission.

**Layer-2 screen: not needed.** `artifact_type: code` is right because the solution space is
algorithmic. The attack surface is bounded by the sandbox (no egress, 2 CPU, 2 GiB) plus the
Layer-1 AST screener with `socket` and `subprocess` added to the forbidden modules — and,
decisively, by the fact that there is nothing in the player sandbox worth reaching. Note that
the isolation regression above deliberately uses `gc` and `sys.modules`, which the Layer-1
screener would refuse; the claim being tested is that the **sandbox split** closes the leak,
not that the screener hides it.

## 6. GPU justification

Not applicable — `process_type: cpu`, `gpu_count: 0`. The scored quantity is group
operations, which no amount of hardware changes.

## 7. What happens next

Blocking before onboarding: **image digests are placeholders.** They fill in after the first
tagged release builds and pushes both images via `.github/workflows/release.yml`, which also
produces the cosign signature the platform verifies. `apex-dev screen` reports this and will
pass once the digests are real. Nothing else is outstanding.
