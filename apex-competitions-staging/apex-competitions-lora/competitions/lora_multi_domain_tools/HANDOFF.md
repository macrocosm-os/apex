# Competition Onboarding Manifest: `lora_multi_domain_tools`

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
| Noise behaviour of the minimum-across-families rule | **Measured by simulation** (§4), not by a model run |
| Spec validates against `apex.competition.v1` | **Measured**, modulo the resource ceiling (§3) |
| Base-model accuracy on any family | **NOT MEASURED.** No GPU in this environment |
| Headroom (stronger solver − baseline) | **NOT MEASURED.** It is a model-capability quantity and cannot be estimated from here |
| Whether tier 4 lands in a scorable band for a 4B model | **NOT MEASURED.** This is the main launch risk — see §4 |
| Wall-clock cost of a round | **NOT MEASURED.** The arithmetic in §3 is an estimate, not a timing |

Nothing in this file calls an estimate a measurement. A GPU dry-run is required before
this competition opens, and §7 says exactly what it must produce.

## 1. Goal statement & alignment plan

**What a winning solution should be:** an adapter that makes a small model a more
reliable tool caller *in general* — one that reads a catalogue it has not seen, picks
the tool that matches the request rather than the one whose name looks closest, and fills
arguments in the units the schema asks for rather than the units the sentence used. The
transferable skill is schema-faithfulness, not familiarity with any one catalogue.

**Checks derived from it:**

1. A winner's gain should appear in all five domains, not in one. The score is built so
   that this is not a preference but the definition.
2. A winner should not have lost general capability to get there.
3. Per-family gains should be of similar size. A result with one family at 0.6 and four at
   0.05 is a specialist that happened to clear the floor everywhere, and is worth a look.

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
| `input_schema` | `input.schema.json`, fixture at `fixtures/input.json` (150 items) |
| Baseline submission | `tools/make_adapter.py` — writes an identity adapter that scores exactly 0.0 |
| Adversarial set | `tests/run_local.py` — 12 hostile player behaviours, all score 0, none crash |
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
| `evaluate.timeout_s` | 5400 | See the arithmetic below |
| `referee.timeout_s` | 6000 | The same work plus generation and record writing |
| `submission_fee` | platform default | Nothing about this competition argues for a different one |

**Timeout arithmetic (estimated, not timed).** 150 items × 2 modes = 300 generations of
up to 160 new tokens, plus 40 retention probes × 2 = 80 short generations. Batched ten to
a call that is 38 calls. On a single modern accelerator with a 4B model at batch 10,
160 tokens is on the order of 10–20 s a call, so 400–800 s of generation, plus 120–300 s
to load 8 GB of weights. 5400 s leaves a wide margin — deliberately, because this number
has not been timed and the cost of being wrong is a forfeited round for every miner.

**Resources.** `cpu_limit: 4`, `mem_limit: 16Gi`, `gpu_count: 1`. The memory figure is
built up in a comment in `spec.yaml`; the short version is 8 GiB of bf16 weights plus
~5 GiB of runtime. **This fails `apex-dev preflight` today** — the prod ceiling is
4096Mi — and that is the known, accepted ceiling change, not a problem with this spec.
A 4B model does not fit in 4 GiB and no amount of spec tuning changes that. GPU memory:
one 24 GB accelerator is enough (8 GB weights, the rest KV cache at batch 10); 80 GB is
not required.

## 4. Round variation & evaluation sizing

**Sizing: 150 items, 30 per family.** GPU evaluation is expensive and the per-round cost
is doubled by measuring the base model in the same run (§5), so this sits at the lower
end rather than at the 200 a CPU competition would use.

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

**Difficulty is stationary, draws rotate.** Every round uses the same five families at
tier 4 in the same proportions; what moves is the draw, derived from the platform's
`SEED`. No round generator is needed.

**Tier 4 is a guess and must be checked.** Tier 4 adds distractor tools, a near-name twin
of the correct tool, a derived argument and an irrelevant sentence. Whether a 4B base
model lands at 0.15 or at 0.80 on that is unknown here. The band that works is roughly
0.15–0.60: below it the headroom denominator is dominated by items nobody can do, above
it there is little left to capture. **The first GPU dry-run must report the per-family
base rate and the tier must be moved if any family falls outside that band.** A family
stuck near zero is worse than a family that is easy, because under a minimum rule one
impossible family makes every score zero and the board dies.

**Axes deliberately held back:** tiers 5 and 6 (multi-call requests and catalogues with
two plausible tools), and a sixth domain. These are the unseen regions that will later
show whether a leader generalised.

## 5. Threat-model questionnaire

**The exploit this competition is built around: specialisation.** An adapter trained on
one family gains there and nothing elsewhere. Under a *mean* across families that is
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

**Evaluating where the miner expects.** The generators are referee-side and unpublished,
and the evaluation tier is above anything the starter material describes. Be honest about
the limit of this: the round input is visible, so the *tier number* is not a secret — what
is secret is what the tier does and what the generator is. The protection against
anticipation here is structural (five families, minimum, retention) rather than obscurity,
because obscurity about a parameter printed in the round input would be a lie.

**Attack the referee instead of the task.** Every player reply passes through one
normalisation function that returns the right number of strings whatever arrives — a
dict without the expected key, a bare string, a short list, `None`s, floats, nothing at
all. Grading never raises: a grader exception is caught and the item is simply wrong.
Every call to the player is wrapped against `PlayerError` and against any exception the
transport can raise, and resolves to empty completions. Measured: 12 hostile behaviours,
all score 0.0000, **none crashed the referee**.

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
2. **A GPU dry-run.** Build both images, run one round against an identity adapter, and
   report: per-family base rate, retention base rate, wall-clock for the round, and peak
   host and GPU memory. If any family's base rate is outside 0.15–0.60, move the tier
   before launch. If the round takes more than ~60% of `evaluate.timeout_s`, raise it.
3. **Pin the base model revision.** `BASE_REVISION` in `player/Dockerfile` is `main`,
   which is a moving target. Set it to a commit SHA.
4. **Confirm the safetensors-through-`torchscript` path** with the platform (§5).
5. **Image digests are placeholders.** They fill in after the first tagged release via
   `.github/workflows/release.yml`, which also produces the cosign signature.

If the dry-run shows base rates near zero in any family, the honest move is to lower the
tier, not to drop the family — a competition whose minimum sits on an impossible family is
a dead board whatever else is true of it.
