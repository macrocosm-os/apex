# Graph Colouring - Uniform Random Graphs (`graph_coloring_random`)

Colour the vertices of a graph so that no edge joins two vertices of the same colour, using as few colours as possible.

This board runs the **uniform random** family, G(n, p), in the style of the DSJC instances. There is no planted colouring to recover and no structure to exploit: the chromatic number is not known for any particular draw, so the whole contest is search quality against a common yardstick.

- **Submission format:** `code` - a `submission.py` exposing `solve(observation)`.
- **Score:** `raw_score` = mean over all tasks of ``reference colours / your colours``, clamped at 5.0 per task.
  **Higher is better.**
- **Tasks per evaluation:** 200.
- **Per-task deadline:** 4000 ms. Wall clock is a boundary only - it decides whether your
  answer counted, never how much it was worth. Nothing in the score is measured in time.
- **Baseline:** `player/submission.py`. Copy it, beat it locally against the fixture, submit.

## The contract

`solve(observation)` is called once per task.

**Observation**

| Field | Type | Meaning |
|---|---|---|
| `n` | int | number of vertices, labelled `0 .. n-1` |
| `edges` | list[list[int]] | undirected edges as `[u, v]` pairs with `u < v` |

**Action** - return a list of `n` non-negative integer colour labels, one per vertex, in vertex order.

Labels need not be contiguous and need not start at zero - only the **number of distinct
labels** is scored. Every edge must join two different colours: a colouring with even one
monochromatic edge is not a colouring and scores zero. Labels must lie in `[0, n]`.

A response that is malformed, the wrong shape, the wrong dtype, out of range, or
not a proper colouring scores **0.0 for that task**, and every task counts toward the mean.

## What is being asked of you

The reference is DSATUR. There is no ceiling here that anyone knows of - unlike the planted families, nobody can tell you when you have finished - so this is the board where more search keeps paying. Expect the leader to be whoever spends their per-task budget best, not whoever had the cleverest single idea.

## Run it locally

```bash
cd competitions/graph_coloring_random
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
docker build -f competitions/graph_coloring_random/player/Dockerfile  -t apex-competition-graph-coloring-random-player  .
docker build -f competitions/graph_coloring_random/referee/Dockerfile -t apex-competition-graph-coloring-random-referee .
```

Tagging `v*` runs `.github/workflows/release.yml`, which builds, pushes and keyless-signs both
images for every competition in this repo. Copy the pushed digests from the Actions log into
`spec.yaml` afterwards.
