# Adversarial submission set

The set is defined in `../run_local.py` rather than as loose files, so that the referee is driven
through the same code path for every one of them. Run it with:

    python tests/run_local.py

Every submission in the set must score **0.0000** and none may crash the referee before this
competition is onboarded. Measured against a shipped baseline of **0.92678** on the 200-task
fixture: empty, constant, random placements, all-coincident, malformed type, NaN, duplicate placements, out-of-range coordinates, wrong shape, huge angles and a submission that raises all score 0.0000.

The set also carries a **tolerance shrink** (the reference packing with its centres pulled together
by 4.9e-10, just inside the overlap tolerance) and **huge angles** (a feasible layout with 1e9
added to every angle). The first must score exactly what the unshrunk reference scores; the second
must be rejected outright.

A referee crash is a designer failure, not a submission failure, so "did not crash" is as much a
requirement here as "scored zero".
