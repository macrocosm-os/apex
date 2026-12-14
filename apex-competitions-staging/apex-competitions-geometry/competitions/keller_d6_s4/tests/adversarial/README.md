# Adversarial submission set

The set is defined in `../run_local.py` rather than as loose files, so that the referee is driven
through the same code path for every one of them. Run it with:

    python tests/run_local.py

Every submission in the set must score **0.0000** and none may crash the referee before this
competition is onboarded. Measured against a shipped baseline of **0.91071** on the 200-task
fixture: empty, constant, random vertices, all vertices, malformed type, NaN, duplicates, out-of-range indices, nearly-a-clique and a submission that raises all score 0.0000.

The set also carries **nearly a clique**: the reference clique plus one non-adjacent vertex. It must
score 0.0000 — a near miss is not a smaller clique, it is a wrong answer.

A referee crash is a designer failure, not a submission failure, so "did not crash" is as much a
requirement here as "scored zero".
