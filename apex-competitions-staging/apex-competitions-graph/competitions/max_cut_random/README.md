# Max-Cut - Random Weighted Graphs (`max_cut_random`)

Split the vertices of a weighted graph into two sides, maximising the total weight of the edges that cross.

This board runs the **uniform random** family, G(n, m) at a target average degree with integer weights. There is no good cut hiding in the instance, only a search problem. A uniformly random assignment already collects half the total weight, so the whole contest lives in the margin above half - this is the narrowest board in this repo and the one where a single percent is worth most.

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

The reference is a heaviest-first greedy construction descended to a 1-opt local optimum. The margin above it is real but small. Iterated local search clears it; so, probably, would a careful implementation of anything in the Max-Cut heuristic literature. Measure before you submit - the difference between leading and third is a couple of percent.

## Run it locally

```bash
cd competitions/max_cut_random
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
docker build -f competitions/max_cut_random/player/Dockerfile  -t apex-competition-max-cut-random-player  .
docker build -f competitions/max_cut_random/referee/Dockerfile -t apex-competition-max-cut-random-referee .
```

Tagging `v*` runs `.github/workflows/release.yml`, which builds, pushes and keyless-signs both
images for every competition in this repo. Copy the pushed digests from the Actions log into
`spec.yaml` afterwards.
