# Adversarial submission set

Every submission driven by `tests/run_local.py` other than the baseline and the headroom
probe must score ~0 before this competition is onboarded, and none may crash the referee.
They live here so the property is asserted rather than remembered.

Measured on the full 200-task fixture (seed 12345), against a baseline of **0.5895**:

| submission | raw_score |
|---|---|
| empty, constant, short, malformed, NaN, out-of-range, string, 2-D, raises | 0.0000 |
| all-true | 0.0228 |
| uniform random assignment | 0.0232 |

All-true and random are not exploits: the score is reported above the random floor of 7m/8,
which is exactly what they achieve, so they land at ~0.02 by construction.

`stronger.py` is the headroom probe — Jeroslow-Wang greedy plus WalkSAT. It is **not**
shipped to miners and is not in the player image; it exists so the headroom claim in
`HANDOFF.md` §4 is a measurement rather than an assertion.
