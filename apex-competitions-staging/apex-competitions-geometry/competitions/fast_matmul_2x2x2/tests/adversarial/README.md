# Adversarial submission set

The set is defined in `../run_local.py` rather than as loose files, so that the referee is driven
through the same code path for every one of them. Run it with:

    python tests/run_local.py

Every submission in the set must score **0.0000** and none may crash the referee before this
competition is onboarded. Measured against a shipped baseline of **0.87500** on the 200-task
fixture: empty, constant, random coefficients, maximal rank, malformed type, NaN, duplicate rows, out-of-range coefficients, truncated schoolbook and a submission that raises all score 0.0000.

The set also carries **truncated schoolbook**: a correct decomposition with one rank-1 term dropped.
It must score 0.0000 — a near-miss decomposition is not a faster algorithm, it is a wrong one, and
there is no tolerance anywhere in the verifier that could admit it.

A referee crash is a designer failure, not a submission failure, so "did not crash" is as much a
requirement here as "scored zero".
