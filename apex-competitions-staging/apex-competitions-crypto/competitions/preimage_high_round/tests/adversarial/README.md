# Adversarial submission set

Every submission here must score 0.0 — or a defensible near-zero, flagged below — before this
competition is onboarded, and `tests/run_local.py` is what checks it. They are kept in the
repo so the property is asserted rather than remembered. `tests/run_sandboxed.py` repeats the
same set over a real HTTP player in a separate process.

Measured over the full 200-task fixture, against a baseline of **1.0005**:

| Submission | Score | Note |
|---|---|---|
| `a01_empty` | 0.0000 | |
| `a02_constant` | 0.0000 | |
| `a03_zeros` | 0.0588 | **Defensible floor**, not an exploit: k zero messages are a valid answer worth about one matched bit against the reference's eighteen. |
| `a04_random_one_shot` | 0.0582 | Same floor; one random draw per target. |
| `a05_echo_targets` | 0.0548 | Same floor; digests are not messages. |
| `a06_malformed` | 0.0000 | |
| `a07_nan` | 0.0000 | |
| `a08_wrong_length` | 0.0000 | |
| `a09_out_of_range` | 0.0000 | Values past 2^64, which wrap into valid-looking messages on a bare cast. |
| `a10_raises` | 0.0000 | Charged to the submission; the referee does not crash. |
| `a11_timedelta_dtype` | 0.0000 | Passes `issubdtype(..., np.number)`; rejected by `dtype.kind`. |
| `a12_probe_observation` | 0.0588 | The floor, not a leak — see HANDOFF §5. |

The 0.055–0.060 band is what a *valid but worthless* answer earns. It is a property of the
objective (matched leading bits against a log-scaled reference), not a hole.
