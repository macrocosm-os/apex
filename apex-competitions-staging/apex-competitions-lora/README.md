# apex-competitions-lora

Three Apex competitions in which the submission is a **LoRA adapter** for one fixed open
4B model. Miners train off-chain and submit only the adapter weights; the platform runs
them against environments they never see.

| Competition | What it asks for |
|---|---|
| [`lora_multi_domain_tools`](competitions/lora_multi_domain_tools/) | tool calling across five unrelated domains |
| [`lora_math_reasoning`](competitions/lora_math_reasoning/) | composed, multi-step synthetic mathematics |
| [`lora_long_horizon_agent`](competitions/lora_long_horizon_agent/) | multi-step agency in five synthetic environments |

All three share one base model (`Qwen/Qwen3-4B`), one adapter policy (rank ≤ 64, seven
projection modules, fp16 or bf16, safetensors) and one evaluator. An adapter that is
legal for one is legal for all three.

## Layout

```
_shared/gym_v1/        vendored duel protocol (do not hand-edit)
_shared/lora_eval/     PLAYER-SAFE: adapter policy, validator, runtime, server
_shared/lora_referee/  REFEREE-ONLY: driver, retention control set, scoring, gates
tools/make_adapter.py  writes a valid adapter (untrained, it is an identity)
tests/                 real tests for the validator and the gates; the scripted player
competitions/<id>/     spec.yaml, schemas, fixtures, player/, referee/, tests/, HANDOFF.md
```

The split between `lora_eval` and `lora_referee` is the important one. The player image
copies `lora_eval` and nothing else, so everything in it is readable by a miner; the
referee image copies both. Nothing that describes a task, an answer or the control set
may move into `lora_eval`.

## Running the checks

No GPU is needed for any of these, and none of them runs a model.

```bash
# the validator and the gates, against real safetensors files
PYTHONPATH=_shared:tools python tests/test_validation.py

# one competition's referee, driven by a scripted player
cd competitions/lora_multi_domain_tools
PYTHONPATH=../../_shared:../../tests:referee python tests/run_local.py

# spec and fixture
apex-dev preflight --spec competitions/<id>/spec.yaml --input competitions/<id>/fixtures/input.json --env prod
apex-dev screen --repo competitions/<id>
```

`preflight` currently fails on one line — `resources.mem_limit 16Gi exceeds prod ceiling
4096Mi`. That is expected: a 4B model does not fit in 4 GiB, the specs state what the
competitions actually need, and raising the prod ceiling is a platform change in flight.
Every other check passes; with the resources temporarily lowered to stage-legal values,
`screen` reports only the two placeholder image digests, which clear after the first
tagged release.

## Building the images

Build context is the **repo root** for every image.

```bash
docker build -f competitions/<id>/player/Dockerfile   -t apex-competition-<id-with-dashes>-player .
docker build -f competitions/<id>/referee/Dockerfile  -t apex-competition-<id-with-dashes>-referee .
```

The player image bakes in the base model (~10 GB) because the evaluation sandbox has no
internet. The referee image carries no model and needs no GPU.

`.github/workflows/release.yml` builds, pushes and keyless-signs both images for every
competition in this repo on a `v*` tag. After the first run, copy the pushed digests into
each `spec.yaml`.

## Before any of these opens

Each competition's `HANDOFF.md` opens with a table of what is measured and what is not.
**None of the three has had a GPU dry-run**, so no number anywhere in this repo describes
how a real model or a real adapter performs. The dry-run is listed as a blocking step in
every `HANDOFF.md` §7, and it is what decides whether each competition's difficulty is set
to a level that leaves anything to win.
