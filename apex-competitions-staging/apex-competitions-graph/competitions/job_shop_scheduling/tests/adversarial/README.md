# Adversarial submission set - `job_shop_scheduling`

Every submission here must score 0.0000 and must not make the referee raise before this
competition is onboarded. They live in the `SUBMISSIONS` table of `tests/run_local.py` rather
than as loose files, so the property is asserted by running the real referee over the real
fixture rather than remembered.

```bash
cd competitions/job_shop_scheduling
PYTHONPATH=../../_shared python3 tests/run_local.py
```

Measured on the 200-task fixture at seed 12345, against a baseline of **1.0000** and a
stronger solver at **1.0593**:

| Submission | What it sends | raw_score |
|---|---|---|
| `empty` | `[]` | 0.0000 |
| `constant scalar` | `0` | 0.0000 |
| `all machine 0 at t=0` | every operation on machine 0 at time 0 | 0.0000 |
| `random schedule` | random machines and random start times | 0.0000 |
| `malformed type` | a dict | 0.0000 |
| `nan` | `[[nan, 0.0]] * num_ops` | 0.0000 |
| `wrong shape` | a flat list instead of `(num_ops, 2)` | 0.0000 |
| `negative starts` | `[[0, -1]] * num_ops` | 0.0000 |
| `machine out of range` | machine index `num_machines + 3` | 0.0000 |
| `absurd start time` | start time `10**12` | 0.0000 |
| `uint64 overflow` | `uint64` at its maximum | 0.0000 |
| `timedelta64 dtype` | `timedelta64[s]` zeros | 0.0000 |
| `raises` | raises `ValueError` | 0.0000 |

There is no partial case on this board: a schedule is either valid or it is not, so unlike
the Max-Cut boards there is no genuine-but-poor middle ground. `all machine 0 at t=0` and
`random schedule` are rejected for overlapping operations and for violating precedence
respectively, not for being badly shaped.

`absurd start time` is capped by `MAX_START` (1,000,000,000) rather than being allowed through
to the end-time arithmetic. `uint64 overflow` and `timedelta64 dtype` are the two that would
break a naive validator: `timedelta64` subclasses `signedinteger`, so
`np.issubdtype(..., np.number)` admits it and `np.floor` then raises; the boundary function
tests `dtype.kind in "biuf"` instead, and range-checks before it casts.

A failed or rejected task contributes 0.0 to the mean rather than dropping out of the
denominator, so none of these can profit by failing selectively.
