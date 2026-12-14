# Adversarial submission set

The set is defined in `../run_local.py` rather than as loose files, so that the referee is driven
through the same code path for every one of them. Run it with:

    python tests/run_local.py

Every submission in the set must score **0.0000** and none may crash the referee before this
competition is onboarded. Measured against a shipped baseline of **0.94561** on the 200-task
fixture: empty, constant, random centres, all-coincident, malformed type, NaN, duplicate centres, out-of-range coordinates, wrong shape and a submission that raises all score 0.0000.

The set also carries a **tolerance shrink**: the reference packing scaled down by 4.9e-10, just
inside the contact tolerance. It must score exactly what the unshrunk reference scores — the
referee rescales any sub-feasible layout before measuring it, so the slack buys nothing. It is
kept here because that property is easy to break and must be asserted, not remembered.

A referee crash is a designer failure, not a submission failure, so "did not crash" is as much a
requirement here as "scored zero".
