# Influence Maximisation — Weighted Cascade (`influence_max_weighted_cascade`)

Pick up to `k` seed nodes whose cascade reaches the most people, under the Independent Cascade
model on a uniformly random digraph with weighted-cascade probabilities (an edge into a node of
in-degree `d` fires with probability `1/d`). Popularity works against you here: the nodes everyone
points at are the hardest to activate, so a degree ranking misfires.

The draws you are scored against are fixed per task and live only in the referee. You get the
graph and the edge probabilities; estimating spread is your problem.

- **Submission format:** `code` — a `submission.py` exposing `solve(observation)`.
- **Score:** `raw_score` = mean over 200 tasks of `your_mean_spread / reference_mean_spread`, clamped at 5.0 per task.
  **Higher is better.**
- **Baseline:** `player/submission.py` — top-out-degree selection.

> The image digests in `spec.yaml` are placeholder zeros until the first tagged release.

## The observation

```
num_nodes  int                nodes are 0 .. num_nodes - 1
k          int                the most seeds you may return
edges      list[[int, int]]   directed edges; influence flows tail -> head
probs      list[float]        probs[e] is the activation probability of edges[e]
```

The answer you return is the chosen node indices: distinct, in `[0, num_nodes)`, at most `k` of them.
Fewer than `k` is legal; more is rejected.

## Scoring

Each task is scored as `your_mean_spread / reference_mean_spread`. A response that is malformed, out of range, duplicated,
non-finite, infeasible, late or absent scores **0.0 for that task**, and every task counts
towards the mean.

## Iterating locally

```bash
cd competitions/influence_max_weighted_cascade
python tests/run_local.py          # drives the referee against the shipped baseline + a
                                   # battery of degenerate submissions, no Docker needed
```

Copy `player/submission.py`, beat it on the fixture, then submit.

## Layout

| Path | What it is |
|------|-----------|
| `spec.yaml` | The competition: kind, resources, submission contract, screening, entrypoints, images, cosign identity. |
| `input.schema.json` | JSON Schema for the round input, `$ref`'d from the spec. |
| `fixtures/input.json` | A 200-task round-input fixture. |
| `player/Dockerfile`, `player/launch.py` | The **player** image: serves the submission over the gym_v1 HTTP API. |
| `player/submission.py` | The baseline submission. Not baked into the image — the platform writes the miner's version to `/app/submission.py` at run time. |
| `referee/Dockerfile`, `referee/referee.py` | The **referee** image: instance generation, the reference solver and scoring. Isolated from the submission. |
| `tests/` | Local harness and the adversarial set. |

Both images vendor the repo-root `_shared/gym_v1/` and build with the **repo root** as context.
