# Graph Colouring - Leighton Graphs (`graph_coloring_leighton`)

Colour the vertices of a graph so that no edge joins two vertices of the same colour, using as few colours as possible.

This board runs the **Leighton** family: a planted k-colouring with many cliques of mixed size embedded across the colour classes, so the graph is locally dense and globally sparse. Each clique takes at most one vertex per class, so the planted colouring survives. The local density is what misleads a saturation-driven pass: it keeps finding reasons to open a new colour.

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

The reference is DSATUR, and on this family it is badly misled by the embedded cliques. The gap is large and it is reachable, but the last few colours are not: the clique structure makes the final descent much harder than the first. Methods that reason about the cliques directly, rather than treating the graph as an undifferentiated edge list, have the most to gain.

## Run it locally

```bash
cd competitions/graph_coloring_leighton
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
docker build -f competitions/graph_coloring_leighton/player/Dockerfile  -t apex-competition-graph-coloring-leighton-player  .
docker build -f competitions/graph_coloring_leighton/referee/Dockerfile -t apex-competition-graph-coloring-leighton-referee .
```

Tagging `v*` runs `.github/workflows/release.yml`, which builds, pushes and keyless-signs both
images for every competition in this repo. Copy the pushed digests from the Actions log into
`spec.yaml` afterwards.
