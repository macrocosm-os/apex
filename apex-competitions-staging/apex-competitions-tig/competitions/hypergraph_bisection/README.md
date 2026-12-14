# hypergraph_bisection — Hypergraph Bisection

Split the vertices of a planted-cluster hypergraph into **two** parts of roughly equal
size, cutting as few nets as possible. A net (hyperedge) joins any number of vertices and
is cut the moment one of them sits in the other part, so local moves interact at long
range. This is the problem behind VLSI placement and sparse matrix decomposition.

- **Submission format:** `code` — a `submission.py` exposing `solve(observation) -> list`.
- **Observation:** `num_vertices`, `k` (2), `max_part_size`, and `nets` — each net the list
  of vertices it joins.
- **Action:** one part label in `[0, k)` per vertex, in vertex order.
- **Balance is a hard constraint.** A part holding more than `max_part_size` vertices makes
  the answer invalid and the task scores 0.0.
- **Score:** per task, cut nets *below the random-partition floor* (the number a uniformly
  random assignment would be expected to cut), divided by the referee's reference solver's
  score on the same hypergraph, clamped at 5.0; `raw_score` is the mean over all 200 tasks.
  **Higher is better.** A rejected or failed task scores 0.0 and still counts.
- **Baseline:** `player/submission.py`, a BFS ordering sliced into equal chunks, scores
  **0.4785**.

The floor shift is why a random balanced assignment scores ~0.006 rather than ~0.8: at
these net sizes nearly every net is cut whatever you do, and the shift leaves only the part
you are responsible for.

## Getting started

```bash
cp player/submission.py my_solver.py       # then make it better
python tests/run_local.py --limit 20       # drive the referee locally, no Docker
apex submit my_solver.py -c <COMPETITION_ID>
```

## Build

Both images build with the **repo root** as context:

```bash
docker build -f competitions/hypergraph_bisection/player/Dockerfile  -t apex-competition-hypergraph-bisection-player  .
docker build -f competitions/hypergraph_bisection/referee/Dockerfile -t apex-competition-hypergraph-bisection-referee .
```

Validate with `apex-dev preflight --spec spec.yaml --input fixtures/input.json`.
