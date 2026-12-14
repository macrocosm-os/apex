# Adversarial submission set

Every submission here must score 0.0 before this competition is onboarded, and
`tests/run_local.py` is what checks it. They are kept in the repo so the property is
asserted in CI rather than remembered.

Measured against a baseline of 0.9274 on the 200-task fixture: empty, constant, all-items,
malformed, NaN, duplicate-index, out-of-range and raising submissions all score 0.0000.
