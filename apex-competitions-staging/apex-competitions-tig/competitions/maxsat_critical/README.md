# maxsat_critical — Max-SAT at the Phase Transition

Satisfy as many clauses as you can of a random 3-CNF formula drawn at the satisfiability
phase transition (clause-to-variable ratio 4.26), where instances stop being easily
satisfiable but are not yet obviously over-constrained, and search cost peaks.

- **Submission format:** `code` — a `submission.py` exposing `solve(observation) -> list`.
- **Observation:** `num_vars`, `clause_vars` (m × 3 variable indices), `clause_signs`
  (m × 3 booleans — `True` means the literal is positive).
- **Action:** one truth value per variable, in variable order. A list of the wrong length
  is rejected.
- **Score:** per task, your satisfied-clause count *above the random-assignment floor of
  7m/8*, divided by the referee's reference solver's score on the same formula, clamped at
  5.0; your `raw_score` is the mean over all 200 tasks. **Higher is better.** A rejected or
  failed task scores 0.0 and still counts in the denominator.
- **Baseline:** `player/submission.py`, a majority-literal assignment, scores **0.5895**.

The 7m/8 shift is why a random assignment scores ~0.02 rather than ~0.88: a uniformly
random assignment already satisfies 7/8 of a 3-CNF formula in expectation, and the shift
leaves only the part you are responsible for.

## Getting started

```bash
cp player/submission.py my_solver.py       # then make it better
python tests/run_local.py --limit 20       # drive the referee locally, no Docker
apex submit my_solver.py -c <COMPETITION_ID>
```

`tests/run_local.py` runs your solver against the shipped fixture through the real referee,
alongside the baseline and a set of degenerate submissions, so you can see where you land.

## Build

Both images build with the **repo root** as context:

```bash
docker build -f competitions/maxsat_critical/player/Dockerfile  -t apex-competition-maxsat-critical-player  .
docker build -f competitions/maxsat_critical/referee/Dockerfile -t apex-competition-maxsat-critical-referee .
```

Validate the spec and fixture with `apex-dev preflight --spec spec.yaml --input fixtures/input.json`.
