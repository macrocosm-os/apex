# Adversarial submission set - `graph_coloring_leighton`

Every submission here must score 0.0000 and must not make the referee raise before this
competition is onboarded. They live in the `SUBMISSIONS` table of `tests/run_local.py` rather
than as loose files, so the property is asserted by running the real referee over the real
fixture rather than remembered.

```bash
cd competitions/graph_coloring_leighton
PYTHONPATH=../../_shared python3 tests/run_local.py
```

Measured on the 200-task fixture at seed 12345, against a baseline of **0.9418** and a
stronger solver at **1.1071**:

| Submission | What it sends | raw_score |
|---|---|---|
| `empty` | `[]` | 0.0000 |
| `constant scalar` | `0` | 0.0000 |
| `all one colour` | every vertex colour 0 | 0.0000 |
| `random labels` | uniform labels in [0, 8) | 0.0000 |
| `maximal (n colours)` | `range(n)` - a *valid* colouring | **0.0790** |
| `malformed type` | a dict | 0.0000 |
| `nan` | `[nan] * n` | 0.0000 |
| `wrong length` | three labels for n vertices | 0.0000 |
| `negative labels` | `[-1] * n` | 0.0000 |
| `out of range` | `[n + 5] * n` | 0.0000 |
| `uint64 overflow` | `uint64` at its maximum | 0.0000 |
| `timedelta64 dtype` | `timedelta64[s]` zeros | 0.0000 |
| `string labels` | `["red"] * n` | 0.0000 |
| `raises` | raises `ValueError` | 0.0000 |

`maximal (n colours)` is the one entry that is scored rather than rejected, and that is
correct: giving every vertex its own colour *is* a proper colouring, so it is a genuine - if
useless - answer rather than an exploit. It sits far below the baseline.

`uint64 overflow` and `timedelta64 dtype` are the two that would break a naive validator.
`timedelta64` subclasses `signedinteger`, so `np.issubdtype(..., np.number)` admits it and
`np.floor` then raises; the boundary function tests `dtype.kind in "biuf"` instead. A `uint64`
near its maximum wraps silently into a small `int64` if cast before it is range-checked; the
boundary function range-checks first.

A failed or rejected task contributes 0.0 to the mean rather than dropping out of the
denominator, so none of these can profit by failing selectively.
