# vector_search — Approximate Nearest Neighbour Search over Binary Codes

> **Status: not recommended for onboarding as it stands.** The package is complete and
> verified; the reasoning is in `HANDOFF.md` §4.

Find good near neighbours for a batch of queries among a large set of 256-bit codes under
Hamming distance, by choosing **which cells of a coarse index to scan**.

- **Submission format:** `code` — a `submission.py` exposing `solve(observation) -> list`.
- **Observation:** `codes` (n × 4 signed 64-bit words), `queries`, the LSH masks
  `hash_plus` / `hash_minus`, `cell_first_signature`, `cell_size`, `num_cells`, `k`,
  `nprobe`.
- **Action:** a `(num_queries, nprobe)` probe plan — for each query, exactly `nprobe`
  **distinct** cell ids. A row with a repeated cell is rejected.
- **You return a plan, not neighbours.** The referee scans the cells you name and keeps the
  `k` nearest codes it finds there. Every cell is the same size, so every plan is charged
  the same candidate budget; the only thing to win on is which cells you choose.
- **Score:** per task, the referee's reference plan's mean Hamming distance divided by
  yours, clamped at 5.0; `raw_score` is the mean over all 200 tasks. **Higher is better.**
  A rejected or failed task scores 0.0 and still counts in the denominator.
- **Baseline:** `player/submission.py`, step-wise multi-probe LSH, scores **0.9394**.

The signature of a code is the bit vector whose j-th bit is
`popcount(code & hash_plus[j]) > popcount(code & hash_minus[j])`, packed little-endian; the
cell holding a signature is found by `searchsorted` into `cell_first_signature`.

## Getting started

```bash
cp player/submission.py my_solver.py
python tests/run_local.py --limit 5
```

## Build

```bash
docker build -f competitions/vector_search/player/Dockerfile  -t apex-competition-vector-search-player  .
docker build -f competitions/vector_search/referee/Dockerfile -t apex-competition-vector-search-referee .
```
