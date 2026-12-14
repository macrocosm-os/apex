# Max-Cut - Planted Block Graphs (`max_cut_planted`)

Split the vertices of a weighted graph into two sides, maximising the total weight of the edges that cross.

This board runs the **planted multi-block** family: vertices sit in several latent blocks and are wired more densely *between* blocks than within them, so there is a genuinely good cut hiding in the structure. With more than two blocks and only two sides the structure cannot be read off directly - you have to decide which blocks share a side. Block membership is `vertex index % groups` on every instance, so finding the blocks is not the work; pairing them up is.

- **Submission format:** `code` - a `submission.py` exposing `solve(observation)`.
- **Score:** `raw_score` = mean over all tasks of ``your cut weight / reference cut weight``, clamped at 5.0 per task.
  **Higher is better.**
- **Tasks per evaluation:** 200.
- **Per-task deadline:** 3000 ms. Wall clock is a boundary only - it decides whether your
  answer counted, never how much it was worth. Nothing in the score is measured in time.
- **Baseline:** `player/submission.py`. Copy it, beat it locally against the fixture, submit.

## The contract

`solve(observation)` is called once per task.

**Observation**

| Field | Type | Meaning |
|---|---|---|
| `n` | int | number of vertices, labelled `0 .. n-1` |
| `edges` | list[list[int]] | undirected edges as `[u, v]` pairs with `u < v` |
| `weights` | list[int] | weight of each edge, in the same order as `edges` |

**Action** - return a list of `n` labels, each `0` or `1`, in vertex order.

Every 0/1 assignment is feasible - Max-Cut has no side constraints - so there is nothing to
satisfy, only something to maximise. An edge pays its weight when its endpoints end up on
opposite sides. Booleans are accepted, so a numpy mask is fine.

A response that is malformed, the wrong shape, the wrong dtype, out of range, or
the wrong length scores **0.0 for that task**, and every task counts toward the mean.

## What is being asked of you

The reference is a heaviest-first greedy construction descended to a 1-opt local optimum. Single-vertex flips cannot escape a basin, and random restarts are worse than useless here because a random assignment starts at half the total weight. What pays is perturbation and repair, or any move set wider than one vertex at a time.

## Run it locally

```bash
cd competitions/max_cut_planted
PYTHONPATH=../../_shared python3 tests/run_local.py            # full fixture
PYTHONPATH=../../_shared python3 tests/run_local.py --tasks 20 # quick pass
```

`tests/run_local.py` drives the real referee against the shipped baseline, a set of
adversarial submissions, and a deliberately stronger solver, and prints the headroom between
the last two. Point it at your own `solve` by editing the `SUBMISSIONS` table.

## Validate the package

```bash
pip install apex-competition-sdk
apex-dev preflight --spec ./spec.yaml --input fixtures/input.json
apex-dev screen --repo .
```

`apex-dev screen` reports the two placeholder image digests until the first tagged release
fills them in; that is expected and is the only finding this package carries.

## Build the images

Build context is the **repository root**, so both Dockerfiles can `COPY` the shared
`_shared/gym_v1/`:

```bash
cd ../..                      # repo root
docker build -f competitions/max_cut_planted/player/Dockerfile  -t apex-competition-max-cut-planted-player  .
docker build -f competitions/max_cut_planted/referee/Dockerfile -t apex-competition-max-cut-planted-referee .
```

Tagging `v*` runs `.github/workflows/release.yml`, which builds, pushes and keyless-signs both
images for every competition in this repo. Copy the pushed digests from the Actions log into
`spec.yaml` afterwards.
