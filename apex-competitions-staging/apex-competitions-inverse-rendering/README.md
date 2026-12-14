# apex-competitions-inverse-rendering

Apex competitions built on one archetype: **generate an artefact from procedural ground
truth, render it down to a lossy observation, and ask for the ground truth back.** The
generator is the verifier.

| Competition | In | Out | Scored on |
|---|---|---|---|
| [`chart_derendering`](competitions/chart_derendering/) | a rendered chart image | the data table behind it | series, labels and numbers, matched by optimal assignment |
| [`image_to_3d`](competitions/image_to_3d/) | one or two renders of a scene | a scene description | re-renders **from cameras the submission never saw** |

Both are `apex.competition.v1`, kind `solo`: the miner submission runs in an isolated player
sandbox behind the gym_v1 HTTP API, and a competition-owned referee sandbox generates the
tasks, holds the ground truth and scores the responses. The platform never imports
competition code.

## Layout

```
.github/workflows/release.yml   # matrix over all competitions; builds, cosign-signs, pushes
_shared/gym_v1/                 # vendored once, shared by every competition's images
competitions/<id>/
  spec.yaml  input.schema.json  fixtures/input.json
  README.md                     # the miner-facing brief
  HANDOFF.md                    # the onboarding manifest: design, threat model, headroom
  player/{Dockerfile,launch.py,submission.py}
  referee/{Dockerfile,referee.py,...}
  tests/{run_local.py,adversarial/}
tests/test_gym_v1_conformance.py
```

Docker build context is the **repo root** for every image, so each Dockerfile can copy both
`_shared/gym_v1/` and its own competition directory.

## Running a competition locally

```bash
cd competitions/<id>
PYTHONPATH=../../_shared python3 tests/run_local.py 30          # a quick sweep
PYTHONPATH=../../_shared python3 tests/run_local.py             # the full fixture
PYTHONPATH=../../_shared python3 tests/run_local.py --only "baseline (shipped),empty"
```

```bash
apex-dev preflight --spec competitions/<id>/spec.yaml --input competitions/<id>/fixtures/input.json
apex-dev screen --repo competitions/<id>
```

`screen` reports two placeholder-digest errors until the first tagged release fills the real
image digests into each `spec.yaml`. That is expected and is the only finding either
competition has.
