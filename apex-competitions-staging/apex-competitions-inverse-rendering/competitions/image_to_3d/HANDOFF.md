# Competition Onboarding Manifest: `image_to_3d`

Archetype: **inverse rendering**. A procedural generator produces an artefact from ground
truth it keeps, renders it to a lossy observation, and the miner is asked to recover the
ground truth. The generator is the verifier.

| Property | How it holds here |
|---|---|
| Ground truth is procedural, so unlimited and never leaked | Every scene is generated this round from the platform `SEED`: objects, materials, cameras, held-out cameras. Nothing is loaded from disk or from a public corpus. |
| Verification is objective | The score is pixel arithmetic between two renders of the same camera. No judge model, no rubric, no human. |
| No public benchmark to wrap | Single-image-to-3D has public benchmarks (GSO, OmniObject3D and friends). None is used. There is no held-out split to overfit, because the test set does not exist until the round starts. |
| The score is on a dimension the input does not contain | **This is the central design decision.** Scoring never looks at a camera the submission was shown. It renders the submitted scene from four cameras it has never seen. Reproducing the input image earns nothing. |

## 1. Goal statement & alignment plan

**What a winning solution should be:** something that infers the three-dimensional
arrangement of a scene — where objects are in depth, how big they are, what shape they are,
what they look like from behind — from one or two views. A winner should hold up from
directions it was never shown, because that is the only thing measured.

**Checks derived from it:**

1. A winner's margin should hold on `composites` (stacked multi-part objects, where
   occlusion hides parts of the structure) as well as on `primitives`.
2. A winner's margin should hold on one-view tasks, not only on the two-view third.
3. The IoU, colour and depth components recorded per task should all move. A submission that
   lifts silhouette agreement while depth agreement stays flat has learned to place blobs,
   not to see depth.

**Secondary diagnostics, tracked and not ranked on:** `submitted_iou`, `submitted_colour`
and `submitted_depth` per task; per-stratum means; the spread of per-task ratios.

## 2. Deliverables

| Item | Where |
|---|---|
| `spec.yaml` | `apex.competition.v1`, kind `solo`, `process_type: cpu` |
| Player image | `player/` — gym_v1 server, submission at `/app/submission.py` |
| Referee image | `referee/` — scene generation, the renderer, held-out cameras, scoring |
| `input_schema` | `input.schema.json`, fixture at `fixtures/input.json` (150 tasks) |
| Baseline submission | `player/submission.py` — scores 0.2904, > 0 as required |
| Adversarial set | `tests/adversarial/billboard.py` + `tests/run_local.py` |
| Headroom probe | `tests/probe_fit.py` — a real solver, not an oracle (see §7) |
| Round generator | none; the platform-injected per-round seed is sufficient (see §4) |
| Layer-2 screen | none; the Layer-1 AST screener plus the sandbox is enough (see §5) |

## 3. Ops parameters

| Parameter | Proposed | Reason |
|---|---|---|
| `round_length_in_days` | 1 | Referee-side evaluation is cheap; fast turnaround keeps the field iterating |
| `submission_reveal_days` | 1 | Production default |
| `baseline_raw_score` | 0.0 | The first scoring submission becomes the de facto floor |
| `lower_is_better` | false | Score is mean ratio to the reference; higher is better |
| `evaluate.timeout_s` | 3600 | Worst case is miner-chosen: 150 tasks × 20 000 ms deadline = 3000 s if every call stalls, plus startup |
| `referee.timeout_s` | 4200 | The same 3000 s worst case plus the referee's own rendering and 150 record writes |
| `submission_fee` | ≈$1 | Platform default |

**Timeout arithmetic, measured.** The referee's own work per round, on 2 cores:

| Sweep | What it exercises | Time, 150 tasks |
|---|---|---|
| `empty` | scene generation + input-view renders + reference reconstruction + its 8 renders | 29.2 s |
| `ceiling: true scene` | the above plus 4 held-out renders of a full submitted scene | 26.2 s |
| `BILLBOARD` | the above with a 64-object submitted scene — the worst case a response can force | 147.0 s |

So the referee's own render time is **0.7% of the 4200 s budget** in the normal case and
**3.5% in the worst case a submission can force** (64 objects, four held-out cameras, 150
tasks). Scene complexity was kept low — 2 to 6 primitives, 80×80 scoring renders — precisely
so this number would stay small.

## 4. Round variation & evaluation sizing

**Sizing: 150 tasks**, the guide's floor for GPU/model-shaped work. Measured across the
fixture, the baseline scores 0.2904 and the metric ceiling (returning the true scene) is
1.5386.

**Difficulty is stationary, conditions rotate.** Three strata at fixed proportions every
round: 54 `primitives`, 48 `composites`, 48 `mixed`. Object count, material contrast, camera
elevation and the number of input views are fixed per task in the fixture. What rotates is the
scene itself, the materials, the camera azimuth and radius, the field of view, and **the
held-out cameras**, all derived from the platform-injected `SEED`. No round generator is
needed.

**Held-out camera placement.** Three of the four sit at least 65° in azimuth from every input
camera; the fourth looks down from 58–76° of elevation, which no ground-level camera
constrains. The azimuth constraint is rejection-sampled with a bounded attempt count and a
fallback that keeps the task count honest if sampling fails — the fallback has never fired in
the fixture, but if it did the task would still be scored rather than dropped.

**The reference reconstruction is a normaliser, not a target.** It is the true scene with
object centres jittered by σ = 0.11 world units, sizes by 8%, colours by 0.055 and yaw by 9°,
with one object occasionally dropped. The honest reasons and the honest cost are the same as
in the sibling competition: the only in-referee solver that would be a fair bar is a solver
for the competition itself, and perturbation gives a denominator that is stable, reproducible
from the seed, and in the same units. The cost: the denominator sits at mean quality 0.6631,
so returning the true scene scores 1.5386, not 1.0. Read 1.0 on the leaderboard as "as good
as a lightly perturbed oracle", not as "solved".

**Axes deliberately held back from launch rounds:** textured and non-Lambertian materials,
shadows, cones and tori, more than six primitives, scenes where objects are not resting on
the ground, and held-out cameras below the ground plane.

## 5. Threat-model questionnaire

**The billboard attack — the one this competition is built around.** A submission can read
the input view, chop it into an 8×8 grid and emit 64 thin coloured tiles floating in front of
the input camera, reproducing the input image almost exactly. If scoring looked at the input
view, this would win outright while understanding nothing. `tests/adversarial/billboard.py` is
exactly that submission, and over the full 150-task fixture it scores **0.0120** against a
baseline of 0.2904 — a factor of 24 below a submission that merely guesses blobs. Mean
silhouette IoU from the held-out cameras is 0.0123: from 65° around, the wall is edge-on.
This is the single most important measured result in this document.

**Attack the referee instead of the task.** Every response goes through `normalise_scene`,
which type-checks the container, the shape name, every vector and every scalar, rejects
non-finite values and values beyond 1e6 *before* any of them reach the intersection
arithmetic, requires positive sizes, and clamps geometry into the generator's own bounds. It
returns a *reason string*, never an exception. `dtype.kind in "biuf"` is used rather than
`issubdtype(..., np.number)` — `timedelta64` subclasses `signedinteger` and passes the latter,
then raises downstream. Object count is capped at 64, which bounds render cost (§3 measures
the worst case). Unreadable individual objects are dropped rather than failing the whole
response, because a scene is a list of independent things; structural problems reject the
whole response. The scoring call is additionally wrapped, so a response that survives
normalisation and still breaks the renderer is a zero for the task, not a dead round.

**Fail profitably.** Every failure path resolves to ratio 0.0 for that task: player fault,
transport exception, malformed response, render failure. Measured, not assumed.

**Exploit the aggregation.** All 150 tasks are required and a rejected task contributes 0.0
rather than dropping out of the denominator. Per-task ratio is clamped at 5.0. The denominator
is the reference quality, bounded below by construction.

**Paint the world instead of reconstructing it.** The ground and background colours used at
scoring time are taken from the *instance*, not from the response, so a submission cannot
repaint the scene to hide a bad reconstruction or to make the silhouette metric degenerate.

**Reach the answer without solving.** The submission sees the input views, their cameras and
the published shading conventions. It never sees the held-out cameras, the scene, the task
conditions, or the seed. The per-task record carries conditions and never the seed.

**Guess the generator.** As with the sibling competition, a miner who reads this repository
knows the generator: three primitive types, three composite templates, the size ranges, the
"everything rests on the ground" convention. **This is a real and unclosed exploit surface**,
and here it is worth more than in the chart competition, because a strong prior over object
size and ground contact genuinely reduces the search. It is also, arguably, the intended
difficulty: knowing the space of scenes is not knowing which scene it was, and a method that
exploits a strong shape prior is doing real inverse-graphics work. If it becomes a problem,
the fix is to move the generator templates into a referee-only module and rotate them per
round. Not done now.

**Degenerate solutions.** Measured over the full 150-task fixture at seed 12345:

| Submission | raw score | mean IoU |
|---|---|---|
| ceiling: the true scene | 1.5386 | 1.0000 |
| baseline (shipped) | **0.2904** | 0.2401 |
| random-ish (four fixed boxes) | 0.1524 | 0.1408 |
| maximal (64 copies of one huge sphere) | 0.1182 | 0.1362 |
| constant (one grey sphere at the origin) | 0.0730 | 0.0668 |
| duplicates (eight copies of one sphere) | 0.0665 | 0.0668 |
| **BILLBOARD (the adversarial this exists for)** | **0.0120** | 0.0123 |
| empty / malformed / NaN / out of range / wrong types / raises / echoes input | 0.0000 | 0.0000 |

The baseline is 1.9× the strongest degenerate submission (`random-ish`). That is a thinner
margin than one would like and it should be stated plainly: **four boxes placed at fixed
positions earn half of what the shipped baseline earns**, because on a ground plane with
objects of a known size range, "something of roughly the right size is roughly there" is
worth real silhouette overlap. This is the weakest property of the scoring rule. It is not an
exploit — a fixed answer cannot improve, and the gap to the ceiling is 10× — but a reviewer
should know that the bottom of this leaderboard will be compressed.

**Layer-2 screen: not needed.** `artifact_type: code` with `max_size_mb: 32` — large enough
for an embedded model artifact, which is deliberate (see §6). The attack surface is bounded by
the sandbox (no egress, 2 CPU, 2 GiB) plus the Layer-1 AST screener with `socket` and
`subprocess` added to the forbidden modules.

## 6. Renderer choice, and GPU justification

### Why not Blender or MuJoCo

The brief's initial suggestion was Blender or MuJoCo. Both were rejected, and the reason is
the constraint the brief itself names: **the referee image must build reproducibly and run
inside the time budget.**

- Blender headless is a ~400 MB download, needs its own Python, and its Cycles/EEVEE output
  depends on build options and on the host; a renderer whose pixels can shift between hosts is
  not a scorer, it is a source of disputes.
- `pyrender`, `moderngl` and friends need an OSMesa or EGL stack, which means an `apt` layer
  and a dependence on the host's graphics libraries inside a slim container.
- MuJoCo is a physics engine whose renderer carries the same GL problem, and nothing here
  needs physics.

What shipped instead is `referee/render.py`: **a ~230-line analytic ray tracer, vectorised
over rays with numpy, depending on numpy and nothing else.** Closed-form ray intersection with
spheres, yaw-rotated boxes, capped cylinders and a ground plane; Lambertian shading with one
directional light and an ambient term; no shadows and no interreflection, which is what keeps
it fast and what makes "the same scene produces the same pixels on any host" a guarantee
rather than a hope. The referee image has **no apt layer at all** — `python:3.12-slim` plus
two pinned wheels.

The cost of this choice, stated honestly: the images are simple. No shadows, no textures, no
glossy materials, no depth of field. A method that works here is not thereby a method that
works on photographs. That is a real limitation of the competition and it is the price of a
referee that builds deterministically.

### GPU

The shipped spec is `process_type: cpu`, `gpu_count: 0`, `cpu_limit: 2`, `mem_limit: 2Gi`,
for exactly the reason given in the sibling competition's §6: `apex-dev screen` always
validates against the `stage` env, whose ceilings are `cpu 2 / 2Gi / no GPU`, so a GPU-sized
spec fails `screen` with `invalid_spec` rather than with the two allowed placeholder-digest
errors. Verified:

```
$ apex-dev preflight --spec <gpu-variant>.yaml --env prod
✓ spec valid (kind=solo, env=prod)
✓ preflight passed
$ apex-dev preflight --spec <gpu-variant>.yaml --env stage
✗ spec invalid:
resources.cpu_limit 4 exceeds stage ceiling 2
```

To activate on a prod GPU pool, change four lines (`process_type: gpu`, `cpu_limit: 4`,
`mem_limit: 4Gi`, `gpu_count: 1`) and preflight with `--env prod`.

**What is lost at the stage size.** The headroom probe in §7 — crude random-restart hill
climbing on object parameters — does 320 iterations in about 5 s per task on these cores.
With a GPU, or simply with four cores, a submission could afford an order of magnitude more
optimisation inside the same 20-second deadline, and the measured headroom below is therefore
a *floor set partly by the sandbox*, not purely by the problem. If this is onboarded at the
stage size, that is the honest caveat to publish.

## 7. Headroom — the real number

Unlike the sibling competition, the stronger solver here is **a real solver, not an oracle**.
`tests/probe_fit.py` sees exactly what a submission sees — the input views, their cameras and
the published conventions — reimplements the forward render, and hill-climbs object
parameters to reduce the difference from the *input* image. It reads no ground truth. It
imports `referee/render.py` only to avoid shipping a second copy of arithmetic that a miner
would write from the README; it touches no scene, no held-out camera and no score.

Measured on the first 40 tasks of the fixture at seed 12345 (the probe is slow: 219 s for 40
tasks, so this was not run over all 150):

| | raw score | mean IoU |
|---|---|---|
| baseline (shipped) | 0.3233 | 0.2666 |
| probe: analysis-by-synthesis fit | 0.4897 | 0.3781 |
| BILLBOARD | 0.0084 | 0.0092 |

**Headroom = 0.4897 − 0.3233 = 0.1664 on the same 40 tasks**, from 320 hill-climbing steps
with random shape assignment and no gradient. Over the full fixture the baseline is 0.2904 and
the ceiling — returning the true scene — is **1.5386**, so the distance from the shipped
baseline to a perfect answer is **1.2482**.

**Is the headroom structural or a compute budget?** Both, and the split matters. The 0.166
measured above is almost entirely compute: it came from running a dumb optimiser slightly
longer, and more iterations would produce more. The remaining ~1.25 to the ceiling is
structural: the probe's shape assignment is random, it never revises object *count*, and it
optimises against the input view only. Choosing the right primitive for each object and
reasoning about the parts the input view does not show is the actual competition, and nothing
in this repository does it.

## 8. What happens next

Blocking before onboarding: **image digests are placeholders.** They fill in after the first
tagged release builds and pushes both images via `.github/workflows/release.yml`, which also
produces the cosign signature the platform verifies. `apex-dev screen` reports this and will
pass once the digests are real.

Not blocking, but worth a decision before launch: §6 (stage vs prod sizing), the compressed
bottom of the leaderboard noted in §5, and the generator disclosure in §5.
