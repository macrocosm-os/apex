# hypergraph_kway — Hypergraph k-Way Partitioning

Split the vertices of a planted-cluster hypergraph into **eight** parts under a tight **3%
balance tolerance**, cutting as few nets as possible. A net (hyperedge) joins any number of
vertices and is cut the moment any one of them sits in a different part. Eight-way balance
leaves one or two vertices of slack per part, so most single-vertex moves are blocked and
progress needs moves that look sideways rather than downhill.

- **Submission format:** `code` — a `submission.py` exposing `solve(observation) -> list`.
- **Observation:** `num_vertices`, `k` (8), `max_part_size`, and `nets` — each net the list
  of vertices it joins.
- **Action:** one part label in `[0, k)` per vertex, in vertex order.
- **Balance is a hard constraint.** A part holding more than `max_part_size` vertices makes
  the answer invalid and the task scores 0.0.
- **Score:** per task, cut nets *below the random-partition floor* (the number a uniformly
  random assignment would be expected to cut), divided by the referee's reference solver's
  score on the same hypergraph, clamped at 5.0; `raw_score` is the mean over all 200 tasks.
  **Higher is better.** A rejected or failed task scores 0.0 and still counts.
- **Baseline:** `player/submission.py`, a BFS ordering sliced into equal chunks, scores
  **0.4615**.

The floor shift is why a random balanced assignment scores ~0.006 rather than ~0.80: at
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
docker build -f competitions/hypergraph_kway/player/Dockerfile  -t apex-competition-hypergraph-kway-player  .
docker build -f competitions/hypergraph_kway/referee/Dockerfile -t apex-competition-hypergraph-kway-referee .
```

Validate with `apex-dev preflight --spec spec.yaml --input fixtures/input.json`.
