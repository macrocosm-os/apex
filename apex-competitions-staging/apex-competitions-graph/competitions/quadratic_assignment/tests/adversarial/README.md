# Adversarial submission set

Every submission here must score 0.0 before this competition is onboarded, and
`tests/run_local.py` is what checks it. They are kept in the repo so the property is
asserted in CI rather than remembered.

Measured against a baseline of 0.4715 on the 200-task fixture (seed 12345): empty, constant,
malformed, NaN, duplicate-index, out-of-range, wrong-length, `timedelta64`-dtype and raising
submissions all score 0.0000, and none of them crashed the referee.

Two submissions are deliberately NOT zero and are not exploits: the identity permutation
(0.4102) and a fixed arithmetic shuffle (0.4090). Any valid permutation of a QAP instance
earns roughly 0.41 against a locally optimal reference — see HANDOFF.md §5, "the floor is not
zero". The stronger reference solver used to measure headroom scores 1.0154.
