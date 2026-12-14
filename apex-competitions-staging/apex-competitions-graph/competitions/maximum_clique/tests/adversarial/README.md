# Adversarial submission set

Every submission here must score 0.0 before this competition is onboarded, and
`tests/run_local.py` is what checks it. They are kept in the repo so the property is
asserted in CI rather than remembered.

Measured against a baseline of 0.6046 on the 200-task fixture (seed 12345): empty, constant,
all-vertices, random-stride, malformed, NaN, duplicate-index, out-of-range,
`timedelta64`-dtype and raising submissions all score 0.0000, and none of them crashed the
referee.

One submission is deliberately not exactly zero: a hardcoded `[0..7]` scores 0.0011, because
on 1 of the 200 dense graphs those eight vertices happen to be mutually adjacent. It is paid
for a real clique it really found, on one task out of 200 — see HANDOFF.md §5. The stronger
solver used to measure headroom scores 1.0233.
