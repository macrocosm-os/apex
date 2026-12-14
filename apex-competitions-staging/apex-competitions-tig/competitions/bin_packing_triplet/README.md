# Bin Packing — Falkenauer Triplets (`bin_packing_triplet`)

Pack every item into as few bins as possible. All bins have capacity 1000, and the item
sizes come in Falkenauer triplets — groups of three that fill a bin exactly — so a perfect
packing of `n/3` bins always exists. Finding it is the hard part: first-fit-decreasing pairs
each large item with the largest partner that fits and strands the third.

- **Submission format:** `code` — a `submission.py` exposing `solve(observation)`.
- **Score:** `raw_score` = mean over 200 tasks of `reference_bins / your_bins`, clamped at 5.0 per task.
  **Higher is better.**
- **Baseline:** `player/submission.py` — conflict-aware first-fit-decreasing.

> The image digests in `spec.yaml` are placeholder zeros until the first tagged release.

## The observation

```
sizes      list[int]          size of each item
capacity   int                capacity of every bin (all bins are identical)
num_items  int                len(sizes)
conflicts  list[[int, int]]   undirected pairs that may NOT share a bin
```

The answer you return is a list of length `num_items`: the bin index for each item, in item order. Bin
indices may be any integers in `[0, num_items)`; only how many distinct ones you use matters.

## Scoring

Each task is scored as `reference_bins / your_bins`. A response that is malformed, out of range, duplicated,
non-finite, infeasible, late or absent scores **0.0 for that task**, and every task counts
towards the mean.

## Iterating locally

```bash
cd competitions/bin_packing_triplet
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
