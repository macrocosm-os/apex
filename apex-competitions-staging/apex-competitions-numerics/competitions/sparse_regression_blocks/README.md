# Sparse Regression — Correlated Blocks (`sparse_regression_blocks`)

Pick at most k of p features under severe collinearity: blocks of twelve correlated at 0.92, the true support packed into as few blocks as possible, and far fewer training rows than features. The referee refits ordinary least squares on the training split using your features and measures mean squared error on a large held-out split you never see. Greedy forward selection commits early and cannot take it back.

- **Submission format:** `code` — a `submission.py` exposing `solve(observation)`.
- **Score:** mean over all tasks of the ratio between the reference solver's objective and
  yours, clamped at 5.0 per task. **Higher is better.**
- **Baseline:** `player/submission.py`, a working but deliberately simple method. Read it
  first; its docstring says where the gains are.

## The loop

The platform runs two sandboxes on a private network. Your `submission.py` is mounted in
the **player** sandbox and served over the gym_v1 HTTP API. The **referee** sandbox holds
the instance generator, the reference solver and the scoring rule, and calls your `/act`
once per task with that task's observation. You never see the referee, and it never
imports your code.

Each round is a batch of 200 tasks. A task carries *conditions* — the shape and
structure its instance is drawn under — and the referee derives the instance itself from a
per-round seed you do not get. Every task in the batch counts towards your
score, and a task your submission does not answer with a valid, scoring result counts
as 0.0.

## What your `solve` is given and must return

See the docstring at the top of `player/submission.py`. It is the contract.

## Files

| Path | What it is |
|------|-----------|
| `spec.yaml` | The competition: kind, resources, submission contract, screening, entrypoints, images, cosign identity. |
| `input.schema.json` | JSON Schema for the round input, `$ref`'d from the spec. |
| `fixtures/input.json` | A round-input fixture: 200 tasks. |
| `player/Dockerfile`, `player/launch.py` | The player image: serves your submission over gym_v1. |
| `player/submission.py` | The baseline submission. Not baked into the image — the platform writes the miner's version to `/app/submission.py` at run time. |
| `referee/Dockerfile`, `referee/referee.py` | The referee image: generator, reference solver, scoring. |
| `tests/run_local.py` | Drives the referee against the baseline and an adversarial set, without Docker. |
| `HANDOFF.md` | The onboarding manifest for a Macrocosmos maintainer. |

`gym_v1` is vendored once at the repo root (`_shared/gym_v1/`) and copied into both images
by their Dockerfiles, whose build context is the **repo root**.

## Validate and run locally

```bash
pip install apex-competition-sdk

# Validate the spec and the input fixture. No Docker.
apex-dev preflight --spec ./spec.yaml --input fixtures/input.json

# Local onboarding triage.
apex-dev screen --repo .

# Drive the referee against the baseline and the adversarial set. No Docker.
python tests/run_local.py
python tests/run_local.py --only 'baseline (shipped)'

# Build both images (build context = the REPO ROOT, two levels up).
cd ../..
docker build -f competitions/sparse_regression_blocks/player/Dockerfile  -t apex-competition-sparse-regression-blocks-player  .
docker build -f competitions/sparse_regression_blocks/referee/Dockerfile -t apex-competition-sparse-regression-blocks-referee .
```

## Ship it

1. Tag a release (`git tag v0.1.0 && git push --tags`) — `.github/workflows/release.yml`
   builds, pushes and keyless-signs both images for every competition in this repo.
2. Copy the pushed digests from the Actions log into `spec.yaml` (`image.digest` and
   `referee.image.digest`), which are placeholder zeros until then.
3. Open a competition onboarding issue with the repo URL, the released tag, the image refs
   and digests, and this competition's `HANDOFF.md`.
