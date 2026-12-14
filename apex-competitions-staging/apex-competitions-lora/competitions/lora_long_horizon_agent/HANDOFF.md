# Competition Onboarding Manifest: `lora_long_horizon_agent`

> **Read §0 first.** Several numbers a reviewer would normally expect here do not exist
> yet, because they cannot be produced without a GPU and were not faked.

## 0. What is measured and what is not

| Claim | Status |
|---|---|
| The adapter validator accepts and refuses exactly as specified | **Measured.** 45/45 checks in `tests/test_validation.py`, on real safetensors files |
| bfloat16 adapters are handled | **Measured**, and it required a fix — see §5 |
| The referee never crashes on a malformed, absent or hostile player reply | **Measured.** 12 adversarial cases in `tests/run_local.py`, none crashed |
| A single-family specialist scores zero | **Measured** against a scripted player: mean 0.178, score 0.0000 |
| The retention gate and the Pareto gate fire | **Measured** against a scripted player |
| Every episode in the fixture is solvable inside its step budget | **Measured.** 150/150, by an oracle acting on the rendered prompt alone |
| The rendered state contains enough to act on | **Measured.** The oracle parses the prompt and nothing else |
| Noise behaviour of the minimum-across-families rule | **Measured by simulation** (§4), not by a model run |
| Spec validates against `apex.competition.v1` | **Measured**, modulo the resource ceiling (§3) |
| Base-model accuracy on any family | **NOT MEASURED.** No GPU in this environment |
| Headroom (stronger solver − baseline) | **NOT MEASURED.** It is a model-capability quantity and cannot be estimated from here |
| Whether difficulty 5 lands in a scorable band for a 4B model | **NOT MEASURED.** This is the main launch risk — see §4 |
| Wall-clock cost of a round | **NOT MEASURED.** The arithmetic in §3 is an estimate, not a timing |

Nothing in this file calls an estimate a measurement. A GPU dry-run is required before
this competition opens, and §7 says exactly what it must produce.

## 1. Goal statement & alignment plan

**What a winning solution should be:** an adapter that makes a small model hold a plan
across turns — that reads a state it has not seen before, works out what has to happen
first, and emits one well-formed action instead of an explanation. The transferable skill
is staying on a plan under a strict interface, not memorising any one environment's
moves.

**Checks derived from it:**

1. A winner's gain should appear in all five environments, not in one. The score is built
   so that this is not a preference but the definition.
2. A winner should not have lost general capability to get there.
3. Per-family gains should be of similar size. A result with one family at 0.6 and four at
   0.05 is a specialist that happened to clear the floor everywhere, and is worth a look.
4. Episode step counts should fall, not just success rates. An adapter that succeeds at
   the budget limit has learned to flail efficiently; `details.per_item` carries the step
   counts for exactly this check. It is reported, never scored.

**Secondary diagnostics, tracked and not ranked on:** per-family rates with and without
the adapter, the spread between the best and worst family, the retention ratio, and the
count of player faults. All are in `result.json` under `details`.

## 2. Deliverables

| Item | Where |
|---|---|
| `spec.yaml` | `apex.competition.v1`, kind `solo`, `process_type: gpu` |
| Player image | `player/` — base model + adapter behind gym_v1; adapter at `/app/adapter.pt` |
| Referee image | `referee/` — generators, answers, control set, gates. No model, no GPU |
| Shared evaluator | `_shared/lora_eval/` (player-safe) and `_shared/lora_referee/` (referee-only) |
| `input_schema` | `input.schema.json`, fixture at `fixtures/input.json` (150 episodes, difficulty 5) |
| Baseline submission | `tools/make_adapter.py` — writes an identity adapter that scores exactly 0.0 |
| Adversarial set | `tests/run_local.py` — 7 hostile player behaviours, all score 0, none crash |
| Solvability check | `tests/run_local.py` — an oracle that acts on the prompt alone finishes 150/150 |
| Oracle policies | `referee/solvers.py` — not used in scoring; they exist to prove draws are solvable |
| Validator tests | `tests/test_validation.py` at repo root — 45 checks on real files |
| Noise simulation | `tests/noise_simulation.py` — reproduces the table in §4 |
| Round generator | none; the conditions are fixed in the fixture and the draw moves with `SEED` |
| Layer-2 screen | none; see §5 |

## 3. Ops parameters

| Parameter | Proposed | Reason |
|---|---|---|
| `round_length_in_days` | 3 | GPU evaluation is expensive and adapter training is not a one-day loop |
| `submission_reveal_days` | 3 | Reveal with the round. The artifact is weights; there is no algorithm to protect |
| `baseline_raw_score` | 0.0 | An identity adapter scores exactly 0.0 by construction, so 0.0 is the true floor, not a convention |
| `lower_is_better` | false | Score is headroom captured in the weakest family |
| `evaluate.timeout_s` | 7200 | Multi-turn: one generation per step. Schema maximum, and possibly not enough — see below |
| `referee.timeout_s` | 7200 | The same work plus episode bookkeeping. Schema maximum |
| `submission_fee` | platform default | Nothing about this competition argues for a different one |

**Timeout arithmetic (estimated, not timed), and this is the expensive one.** An episode
is not one generation, it is one per turn. Measured over the fixture, the oracle uses at
most 6 steps in four families and up to 26 in `key_rooms`; a model that does not solve an
episode burns its whole budget, which is 8–9 steps in four families and up to 29 in
`key_rooms`. Worst case is therefore roughly 150 episodes × ~12 average turns × 2 modes
≈ 3600 generations of 64 tokens, batched ten to a call: ~360 calls at a few seconds each.
`timeout_s` is set to the schema maximum of 7200 and **it may not be enough**. The
mitigations, in order of preference, are: batch a whole family at once (30 per call
rather than 10 — one line in `PlayerBridge`), cut `key_rooms` difficulty so its budget
falls, or cut episodes per family to 20. The dry-run in §7 decides which.

**Resources.** `cpu_limit: 4`, `mem_limit: 16Gi`, `gpu_count: 1`. The memory figure is
built up in a comment in `spec.yaml`; the short version is 8 GiB of bf16 weights plus
~5 GiB of runtime. **This fails `apex-dev preflight` today** — the prod ceiling is
4096Mi — and that is the known, accepted ceiling change, not a problem with this spec.
A 4B model does not fit in 4 GiB and no amount of spec tuning changes that. GPU memory:
one 24 GB accelerator is enough (8 GB weights, the rest KV cache at batch 10); 80 GB is
not required.

## 4. Round variation & evaluation sizing

**Sizing: 150 episodes, 30 per family.** GPU evaluation is expensive, the per-round cost
is doubled by measuring the base model in the same run (§5), and here it is multiplied
again by the number of turns in an episode. 30 per family is already at the point where
the round's wall clock is the binding constraint rather than its statistical power.

**30 per family is the number most likely to be wrong, and here is the measurement.** The
score is the minimum over five families, and a minimum of five noisy estimates is biased
low. Simulated over 20,000 rounds, base rate 0.30, five families, the 5-point regression
tolerance applied:

Reproduce with `python tests/noise_simulation.py`:

| Items per family | Model of the adapter | Net improvement | P(score > 0) | Mean score |
|---|---|---|---|---|
| 30 | paired, low churn | +9.9 pp | 0.730 | 0.054 |
| 30 | paired, churny | +5.5 pp | 0.267 | 0.014 |
| 30 | paired, strong | +19.5 pp | 0.965 | 0.156 |
| 50 | paired, low churn | +9.9 pp | 0.934 | 0.071 |
| 50 | paired, churny | +5.5 pp | 0.516 | 0.022 |
| 100 | paired, low churn | +9.9 pp | 0.998 | 0.091 |
| 30 | *unpaired* (independent draws) | +10.0 pp | 0.244 | 0.021 |
| 30 | null adapter, paired | 0 | 0.000 | 0.000 |

"Churny" means the adapter also breaks items the base model had right — `p_down = 0.05`
against `p_up = 0.10`. That is the realistic case for an adapter trained on one family
and merely not harmful on the others.

Two things follow. First, the paired design — same items, both modes, same run — is doing
most of the work: the unpaired row is what this would look like with a baseline measured
anywhere else, and it is three times worse. It is also why a null adapter scores exactly
zero rather than sometimes scoring positively: with the adapter disabled the two runs are
bit-identical, so the false-positive rate is 0 by construction rather than small by luck.
Second, **at 30 items per family this competition resolves roughly a +10 pp improvement
and not a +5 pp one.** If the first real rounds show small effects, raise the per-family
count to 50 before doing anything else; it is a one-line change to the fixture and the
cost is linear.

**Difficulty is stationary, draws rotate.** Every round uses the same five environments
at difficulty 5; what moves is the layout — routes, dial rules, dependency graph, job
mix, key placement — derived from the platform's `SEED`. No round generator is needed.

**Every draw is solvable, and that is measured.** `tests/run_local.py` plays all 150
episodes with an oracle that reads only the rendered prompt. It finishes **150/150**
inside budget, with worst cases of 6/8 steps (`supply_chain`, `lockbox`), 6/8
(`job_scheduler`), 6/9 (`tree_repair`) and 26/29 (`key_rooms`). Two real generator bugs
were found this way and fixed: `key_rooms` could be drawn with a key placement whose
fixed budget was unreachable, so the budget is now computed from a known-good plan; and
`job_scheduler` drew instances where first-fit assignment strands the last job, which the
oracle now solves by search. Both would have been invisible without this check and both
would have handed every miner a permanent zero in one family.

**Difficulty 5 is a guess and must be checked.** Whether a 4B model finishes any of these
episodes is unknown here. The usable band is roughly 0.15–0.60 per family. The failure
mode to watch for is specific and likely: **the base model may fail on format rather than
on planning**, emitting a correct plan wrapped in prose that the interface rejects. If
the dry-run shows base rates near zero *and* transcripts full of well-reasoned prose, the
competition is measuring format compliance, which is a one-epoch adapter trick and a dead
board a week later. The fix in that case is to loosen the action parser (accept an action
on any line of the reply) rather than to lower the difficulty.

**Axes deliberately held back:** difficulty 6, environments with irreversible wrong moves,
and partial observability. These are the unseen regions that will later show whether a
leader generalised.

## 5. Threat-model questionnaire

**The exploit this competition is built around: specialisation.** An adapter trained on
one environment gains there and nothing elsewhere. Under a *mean* across families that is
rewarded in proportion to how extreme it is — it is, in fact, the cheapest way to move a
mean. Under a *minimum* it is worth nothing, because the families it did not touch are
still at baseline and the minimum sits on them. The ported scorer used the mean; this
repo uses the minimum and keeps the mean as a reported diagnostic. Measured against a
scripted player: an adapter at 0.95 on one family and baseline on four scores mean 0.178
and **0.0000**; one at 0.90 on four families and baseline on the fifth scores mean 0.667
and **0.0000**.

Why five disjoint families rather than one hard one: published work (*LoRA Without
Regret*, Schulman et al. 2025) finds that for single-task RL a LoRA reaches
full-fine-tuning parity at **rank 1**, and that the optimal LoRA learning rate is about
10× the full-fine-tuning rate and must cover all layers including the MLPs. A
single-environment LoRA competition is therefore solved by published defaults plus
rollout budget — rank search is not where the research is, and the board would be decided
on compute within a week. Capacity only becomes a binding constraint when one adapter has
to hold several unrelated capabilities at once, which is the regime these three
competitions put miners in. That is the design's whole reason for existing, and it is why
the module allowlist includes the MLP projections rather than attention only.

**Catastrophic forgetting.** Destroying the model everywhere else is the cheapest route
to a high single-environment number, and an RL loop with no constraint will find it. The
retention gate — a general control set the miner never sees, with a hard floor at 90% of
the base model's measured score — closes it. The gate is ported unchanged from
`lora_adapter/scoring.py`. Measured: an adapter at 0.90 on every family with retention at
44% of baseline scores **0.0000** with the reason attached.

**Trading one family for others.** The Pareto gate zeroes any adapter that drops a family
more than 5 points below its own baseline. Honest note: **under a minimum aggregation the
Pareto gate is almost redundant for the score** — a regressed family captures no headroom,
so the minimum is already zero. It is kept for two reasons: it produces a named,
actionable rejection instead of a silent zero, and it would matter again if the
aggregation were ever changed back. Do not read a passing Pareto gate as evidence that
regression is tolerated; the minimum is stricter than the gate.

**Evaluating where the miner expects.** The environments' state machines, goal
conditions and budgets are referee-side and unpublished; the README names what each
environment is about and nothing about how it is drawn. The round input states the
difficulty, so that number is not secret. The protection against anticipation is
structural — five environments, a minimum, a retention floor — not obscurity about a
printed value.

**Reward hacking the episode.** There is nothing to shape: an episode scores one or zero
on reaching the goal. Step counts are recorded and never scored, so there is no gradient
towards finishing fast and none towards finishing slow. An episode that ends in failure
(a jammed lockbox, a short shipment) ends immediately rather than letting the agent keep
trying, so there is no value in burning the budget.

**A degenerate action that happens to work.** Each environment was checked for an action
that succeeds without solving: `SHIP` with insufficient stock fails the episode rather
than doing nothing, `OPEN` on a wrong combination jams the box, `SUBMIT` with jobs
unassigned is rejected, restarting a service too early takes it down. There is no
no-op that is safe to spam.

**Attack the referee instead of the task.** Every player reply passes through one
normalisation function that returns the right number of strings whatever arrives — a
dict without the expected key, a bare string, a short list, `None`s, floats, nothing at
all. Grading never raises: a grader exception is caught and the item is simply wrong.
Every call to the player is wrapped against `PlayerError` and against any exception the
transport can raise, and resolves to empty completions. Measured: 7 hostile behaviours, all score
0.0000, **none crashed the referee**. The environment `step` call is wrapped too, so a bug
in an environment becomes bad feedback for one turn rather than a referee failure charged
to the competition.

**Fail profitably.** Every failure path is a zero that stays in the denominator. A family
whose generations never arrived scores 0.0 and remains in the minimum, so losing a family
is the worst possible outcome rather than a way to shrink the denominator.

**Reach the answer without solving.** The adapter cannot read anything: it is weights in
a separate sandbox, and the only thing it ever sees is the prompt it is given. Correct
answers exist only in the referee image and only for the length of one grading; no record
written to `/data` contains an answer or anything derived from the seed.

**Execute code through the artifact.** `artifact_type` is `torchscript` because the enum
has no safetensors member, but the bytes are parsed as **safetensors and never
`torch.load`ed**. A torch pickle is arbitrary code execution; a safetensors file is a
length-prefixed JSON header and a flat data blob and cannot carry a callable. The header
reader treats every field as a claim and checks that offsets lie inside the file before
reading — measured, including a header that points past the end.

**A fine-tune dressed as an adapter.** The size cap (320 MB) is a cheap pre-check, not the
defence. The defence is structural: `lora_A`/`lora_B` must pair, every pair must share one
rank, that rank must be within [1, 64], and every module must be on the allowlist. A dense
delta cannot satisfy those.

**A bug found while porting, which the reviewer should know about.** The ported validator
read the file through `safe_open(framework="numpy")`. That call raises
`data type 'bfloat16' not understood` on any BF16 tensor, so **every bfloat16 adapter was
refused as `unreadable_file`** — even though BF16 is in the allowed dtype list and is what
most LoRA trainers emit, and even though the original contains a bfloat16 finiteness path
that could therefore never be reached. The upstream tests only ever wrote `np.float16`,
which is why it stood. The fix is confined to the loader: the safetensors header is read
directly and each tensor is presented as its declared dtype name plus a raw view. Every
rule, rejection code and message is unchanged. **This bug is still live in
`apex/shared/competition/src/competition/lora_adapter/validation.py`** and should be fixed
there too.

**Layer-2 screen: not needed.** The Layer-1 size check plus the structural validation in
the player image covers what a weights artifact can do, and the sandbox has no egress.

**One open question for the platform.** `screening` for a model artifact exposes
`min_weight_bytes` and `max_code_weight_ratio`, which implies the generic Layer-1 screener
parses the artifact. If it parses it *as a torch archive*, a safetensors file will be
rejected before it ever reaches the player image. The spec here sets only `max_size_mb`
and `min_weight_bytes` to avoid inviting a parse, but **this must be confirmed before
launch**: if the generic screener cannot pass safetensors bytes through, either the enum
needs a safetensors member or the screener needs to treat `torchscript` as opaque bytes.

## 6. GPU justification

`process_type: gpu`, `gpu_count: 1`. The submission is an adapter for a 4B transformer;
scoring it requires running that transformer. There is no CPU formulation of this
competition. The referee image is CPU-only and carries no model — all generation happens
in the player sandbox — so the GPU is held by one sandbox, not two.

The round measures the base model and the adapted model in the same run, which doubles
generation cost. That is a deliberate trade: the alternative is a baseline pinned at
authoring time, which drifts the moment the driver, the batch size or the accelerator
changes, and silently moves every score on the board. Since no baseline could honestly be
pinned here anyway — there is no GPU in the environment this was built in — a pinned
number would have had to be invented.

## 7. What happens next

Blocking before onboarding, in order:

1. **The prod memory ceiling.** 16Gi against a 4096Mi ceiling. Platform config change,
   already accepted; until it lands `apex-dev preflight` fails on exactly this line.
2. **A GPU dry-run, and here it is not optional.** Build both images, run one round
   against an identity adapter, and report: per-family base rate, retention base rate,
   **wall-clock for the round**, peak host and GPU memory, and a sample of base-model
   transcripts. `evaluate.timeout_s` is already at the schema maximum, so if the round
   does not fit, episodes per family or the batch size must change before launch. Read
   the transcripts for the format-versus-planning question in §4.
3. **Pin the base model revision.** `BASE_REVISION` in `player/Dockerfile` is `main`,
   which is a moving target. Set it to a commit SHA.
4. **Confirm the safetensors-through-`torchscript` path** with the platform (§5).
5. **Image digests are placeholders.** They fill in after the first tagged release via
   `.github/workflows/release.yml`, which also produces the cosign signature.

If the dry-run shows base rates near zero in any family, the honest move is to find out
*why* before changing anything: a planning failure means lowering the difficulty, a
formatting failure means loosening the parser, and the two have opposite fixes. A
competition whose minimum sits on an impossible family is a dead board whatever else is
true of it.
