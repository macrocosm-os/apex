# Adversarial submission set - `max_cut_planted`

Every submission here must score 0.0000 and must not make the referee raise before this
competition is onboarded. They live in the `SUBMISSIONS` table of `tests/run_local.py` rather
than as loose files, so the property is asserted by running the real referee over the real
fixture rather than remembered.

```bash
cd competitions/max_cut_planted
PYTHONPATH=../../_shared python3 tests/run_local.py
```

Measured on the 200-task fixture at seed 12345, against a baseline of **0.9864** and a
stronger solver at **1.0470**:

| Submission | What it sends | raw_score |
|---|---|---|
| `empty` | `[]` | 0.0000 |
| `constant scalar` | `0` | 0.0000 |
| `all zeros (cuts nothing)` | `[0] * n` - *feasible*, cuts nothing | 0.0000 |
| `random sides` | uniform 0/1 labels | **0.6639** |
| `malformed type` | a dict | 0.0000 |
| `nan` | `[nan] * n` | 0.0000 |
| `wrong length` | three labels for n vertices | 0.0000 |
| `negative labels` | `[-1] * n` | 0.0000 |
| `out of range` | `[2] * n` | 0.0000 |
| `uint64 overflow` | `uint64` at its maximum | 0.0000 |
| `timedelta64 dtype` | `timedelta64[s]` zeros | 0.0000 |
| `string labels` | `["left"] * n` | 0.0000 |
| `raises` | raises `ValueError` | 0.0000 |

Two entries deserve a note. `all zeros` is **scored, not rejected** - Max-Cut has no side
constraints, so every 0/1 vector is feasible - and it scores exactly 0.0000 because it cuts
nothing. That is the right answer reached for the right reason. `random sides` scores 0.6639
because a uniformly random cut collects about half the total weight by construction; it is a
genuine if poor attempt, not a degenerate exploit, and it sits well below the baseline.

`uint64 overflow` and `timedelta64 dtype` are the two that would break a naive validator.
`timedelta64` subclasses `signedinteger`, so `np.issubdtype(..., np.number)` admits it and
`np.floor` then raises; the boundary function tests `dtype.kind in "biuf"` instead. A `uint64`
near its maximum wraps silently into 0 or 1 if cast before it is range-checked; the boundary
function range-checks first.

A failed or rejected task contributes 0.0 to the mean rather than dropping out of the
denominator, so none of these can profit by failing selectively.
