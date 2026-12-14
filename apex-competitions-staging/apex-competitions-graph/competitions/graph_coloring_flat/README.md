# Graph Colouring - Flat Graphs (`graph_coloring_flat`)

Colour the vertices of a graph so that no edge joins two vertices of the same colour, using as few colours as possible.

This board runs the **flat** family: a planted equal-sized k-colouring, with every edge drawn between colour classes and nothing else. A proper k-colouring provably exists. Nothing in the graph points at it - the degree sequence is deliberately uninformative - so a constructive pass that orders vertices by any local statistic walks straight past it.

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

The reference is DSATUR, the strongest classical one-pass heuristic. Beating it means doing something DSATUR structurally cannot: **search**. Local search over k-colourings with conflicts (TabuCol and its descendants), hybrid evolutionary methods, independent-set extraction - anything that revisits a decision. A single improved ordering rule will not move this board.

## Run it locally

```bash
cd competitions/graph_coloring_flat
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
docker build -f competitions/graph_coloring_flat/player/Dockerfile  -t apex-competition-graph-coloring-flat-player  .
docker build -f competitions/graph_coloring_flat/referee/Dockerfile -t apex-competition-graph-coloring-flat-referee .
```

Tagging `v*` runs `.github/workflows/release.yml`, which builds, pushes and keyless-signs both
images for every competition in this repo. Copy the pushed digests from the Actions log into
`spec.yaml` afterwards.
