# Adversarial submission set

Every submission here must score 0.0 before this competition is onboarded, and
`tests/run_local.py` is what checks it. They live in that file rather than as separate
modules so the property is asserted by one command in CI rather than remembered:

    python tests/run_local.py
    python tests/run_local.py --only 'empty,raises'

The set: empty, constant, all-columns (over budget), malformed, NaN, duplicate-index, out-of-range, negative-index, one-axis-only, raising and `timedelta64`.

Measured on the full fixture at seed 12345, against a shipped baseline of 1.0414 and a
stronger non-shipped solver at 1.0657, every one of them scores 0.0000 and none of them
causes the referee to raise. First-k and evenly-spaced selections score 0.0921 and 0.0927 — genuine if poor attempts, not degenerate exploits.
