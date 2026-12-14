# Adversarial submission set

Every submission here must score 0.0 before this competition is onboarded, and
`tests/run_local.py` is what checks it. They live in that file rather than as separate
modules so the property is asserted by one command in CI rather than remembered:

    python tests/run_local.py
    python tests/run_local.py --only 'empty,raises'

The set: empty, constant, all-features (over budget), malformed, NaN, duplicate-index, out-of-range, negative-index, raising and `timedelta64`.

Measured on the full fixture at seed 12345, against a shipped baseline of 0.4520 and a
stronger non-shipped solver at 1.2256, every one of them scores 0.0000 and none of them
causes the referee to raise. A random-stride selection scores 0.2424 — a genuine if poor attempt, not a degenerate exploit.
