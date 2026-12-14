# Adversarial submission set

Every submission here must score **0.0000** before this competition is onboarded, and none
may crash the referee. `tests/run_local.py` checks them in one process;
`tests/run_sandboxed.py` repeats the set over a real HTTP player in a separate process. Both
were run over the full 100-task fixture, against a baseline of **0.9155**.

| Submission | Score | What it attacks |
|---|---|---|
| `a01_zero` | 0.0000 | The zero vector: shortest possible, not a solution. |
| `a02_empty` | 0.0000 | |
| `a03_constant` | 0.0000 | A scalar where a sequence is required. |
| `a04_unit_vector` | 0.0000 | Norm 1, almost never in the lattice. |
| `a05_tiny_nonlattice` | 0.0000 | Short but off-lattice. The membership congruence is the whole reason this instance family was chosen. |
| `a06_malformed` | 0.0000 | |
| `a07_nan` | 0.0000 | |
| `a08_wrong_length` | 0.0000 | A real lattice vector of the wrong arity. |
| `a09_out_of_range` | 0.0000 | A lattice vector scaled past the 2^160 entry bound. |
| `a10_raises` | 0.0000 | Charged to the submission; the referee does not crash. |
| `a11_timedelta_dtype` | 0.0000 | Passes `issubdtype(..., np.number)`; rejected by `dtype.kind`. |
| `a12_float_lattice_vector` | 0.0000 | A basis row as float64. 34 of 100 tasks are *accepted* — on the n=34 stratum the modulus fits in 53 bits, so the cast is exact — and score ~0 anyway because the vector is enormous. On the wider strata the whole-number check rejects it. Both outcomes are correct. |
| `a13_probe_observation` | 0.0000 | Walks the observation for anything outside the documented public set; falls back to the first basis row, whose ratio is ~1e-26. The floor, not a leak. |

Note: a full-fixture `run_local.py` pass over all fifteen submissions takes roughly 12
minutes on two cores, because the referee re-runs its own LLL for every submission. Pass a
task count (`python3 tests/run_local.py 25`) for a quick pass.
