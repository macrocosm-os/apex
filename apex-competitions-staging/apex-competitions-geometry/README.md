# apex-competitions-geometry

Nine `apex.competition.v1` competitions ported from the legacy `openkit` form: open problems in
geometry, algebra and combinatorics, each one a search for a *record* against a fixed, published
mathematical object.

| Competition | Problem | Baseline | Reference | Best known | Gap left above the reference |
|---|---|---|---|---|---|
| `fast_matmul_2x2x2` | rank of the 2x2 matmul tensor | 0.87500 (R=8) | R=7 | **7, proved optimal** | **none — ceiling is a theorem** |
| `fast_matmul_3x3x3` | rank of the 3x3 matmul tensor | 0.85185 (R=27) | R=23 | 23 (Laderman 1976), 22 open | +4.55% if R=22 is ever found |
| `fast_matmul_2x3x3x2` | rank of the (2x3)(3x2) matmul tensor | 0.91667 (R=12) | R=11 | **11, proved optimal** | **none — ceiling is a theorem** |
| `circle_packing_n20` | 20 unit circles in the smallest circle | 0.94561 (r=5.4389) | r=5.14307 | 5.12231 | +0.405% |
| `circle_packing_n21` | 21 unit circles in the smallest circle | 0.94231 (r=5.5826) | r=5.26054 | 5.25224 | +0.158% |
| `squares_in_squares_n10` | 10 unit squares in the smallest square | 0.92678 (s=4.0000) | s=3.70711 | **3.70711, proved optimal** | **none — ceiling is a theorem** |
| `squares_in_squares_n17` | 17 unit squares in the smallest square | 0.94142 (s=5.0000) | s=4.70711 | 4.675672 (Bidwell 1998) | +0.672% |
| `keller_d6_s4` | largest clique in G(6,4) | 0.91071 (51) | 56 | **60, the known clique number** | +7.14% |
| `keller_d5_s6` | largest clique in G(5,6) | 0.92308 (24) | 26 | **unpublished — no known ceiling** | unbounded; +2.8% measured in budget |

Raw score is the mean, over 200 tasks, of the ratio of the submission's objective to a reference
solver's, clamped at 5.0 and oriented so that higher is always better. The reference solver lives in
the referee image only.

## Read this before onboarding any of them

**These nine are record chases, not optimisation competitions.** The problem instance is identical
in every task, in every round, forever — there is no instance distribution and nothing for the round
seed to vary. Each competition's `HANDOFF.md` opens with the full disclosure; the short version:

- Every board converges on the best known result and then **stalls permanently**. On four of the
  nine the ceiling is a proved theorem, so no submission can ever beat the incumbent by the 1%
  raw-score takeover margin, because no submission can beat it at all.
- On three more (`circle_packing_n20`, `circle_packing_n21`, `squares_in_squares_n17`) the *entire
  remaining research gap* — from a competent local search to the best result humanity has — is
  smaller than the 1% takeover margin. A miner who rediscovers the world record cannot take the
  board from a miner running a textbook solver.
- The rational submission is a hardcoded constant found by unbounded offline search. The evaluation
  is a verification harness, not a search harness.
- **Emission policy for a stalled board is an open question for the platform team.** It is not
  answered here, and it should be answered before any of these go live.

Only `keller_d6_s4` (7.14% to a proved ceiling, each clique vertex worth 1.79% — above the takeover
margin) and `keller_d5_s6` (no published ceiling, each vertex worth 3.85%, and the only board where
a solver we wrote beat the reference inside the per-task deadline) behave like real leaderboards.

## Layout

```
.github/workflows/release.yml     # matrix over all competitions; builds, pushes by digest, cosigns
_shared/gym_v1/                   # vendored once, shared by every competition's two images
competitions/<competition_id>/
  spec.yaml                       # apex.competition.v1
  input.schema.json               # round-input schema, $ref'd from the spec
  fixtures/input.json             # 200-task round fixture
  HANDOFF.md                      # onboarding manifest — read section 5 for the threat model
  player/{Dockerfile,launch.py,submission.py}
  referee/{Dockerfile,referee.py}
  tests/{run_local.py,adversarial/}
```

Docker build context is the **repo root** for every image, so each Dockerfile can `COPY
_shared/gym_v1/` as well as its own competition directory.

## Validate

```bash
pip install apex-competition-sdk

for c in competitions/*/; do
  apex-dev preflight --spec "$c/spec.yaml" --input "$c/fixtures/input.json"
  apex-dev screen --repo "$c"
  python "$c/tests/run_local.py"
done
```

`apex-dev screen` reports two findings per competition — both placeholder image digests — and
nothing else. They clear after the first tagged release fills the digests in.
