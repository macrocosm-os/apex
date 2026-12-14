# Adversarial submission set

Every submission here must score 0.0 before this competition is onboarded, and
`tests/run_local.py` is what checks it. They live in that file rather than as separate
modules so the property is asserted by one command in CI rather than remembered:

    python tests/run_local.py
    python tests/run_local.py --only 'empty,raises'

The set: empty, constant, dropped-gate, reversed, malformed, NaN, wrong-width, bad-gate-id, out-of-range-qubit, negative-entry, over-the-length-cap, raising and `timedelta64`.

Measured on the full fixture at seed 12345, against a shipped baseline of 0.6389 and a
stronger non-shipped solver at 1.3732, every one of them scores 0.0000 and none of them
causes the referee to raise. Returning the circuit unchanged scores 0.4451 — always correct, always poor, not an exploit.
