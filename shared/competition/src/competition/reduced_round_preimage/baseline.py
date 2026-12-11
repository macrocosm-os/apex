"""Starter submission for `reduced_round_preimage`.

Copy this file, beat it locally, submit it. The referee imports your file and calls
`solve(instance)` once per instance, so the only thing that has to match is the name
`solve` and the return value.

What you get (`instance`):

    instance.targets      numpy uint64 array of k digests to attack
    instance.rounds       round count of the MiniARX permutation
    instance.salt         (salt_a, salt_b), the per-instance tweak
    instance.work_budget  the reference hash budget the shipped baseline spends
    instance.k            number of targets

What you return: a sequence of exactly `k` integers in [0, 2^64), the i-th being your
message for `targets[i]`.

How you are scored: the mean, over targets, of the number of leading bits on which
`mini_arx(message, rounds, salt)` agrees with the target. Higher is better. A tie with
the shipped baseline scores 0.5 on the dashboard; you need roughly one extra matching
bit per target to clear the improvement threshold comfortably.

`work_budget` is the budget the baseline spends, not a cap on you — the real cap is the
per-instance wall clock the competition is configured with. Spending more is legitimate
and is the cheapest way to make a dent; spending it better is the point.
"""

from __future__ import annotations

import numpy as np

from competition.reduced_round_preimage.challenge import mini_arx

BATCH = 1 << 16


def solve(instance) -> np.ndarray:
    """Vectorised random search, best-of-budget per target.

    Leading-bit agreement is monotone in the XOR of digest and target, so the best
    candidate in a batch is just `argmin` over the XOR — no bit counting in the loop.

    Obvious directions from here, roughly in order of effort:
      * spend more of the wall clock (more batches) — strictly better, immediately;
      * hill climb: flip a few bits of the best message you have and re-hash;
      * attack the reduced rounds directly — on the low-round track the permutation
        does not fully diffuse, so the top output bits depend on a limited slice of the
        message and can be solved for rather than searched.
    """
    rng = np.random.default_rng(12345)  # any seeding you like; the referee does not care
    k = int(instance.targets.shape[0])

    best = np.zeros(k, dtype=np.uint64)
    best_xor = np.full(k, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)

    remaining = int(instance.work_budget)
    while remaining > 0:
        size = min(BATCH, remaining)
        remaining -= size
        hi = rng.integers(0, 1 << 32, size=size, dtype=np.uint64)
        lo = rng.integers(0, 1 << 32, size=size, dtype=np.uint64)
        cand = (hi << np.uint64(32)) | lo

        digests = mini_arx(cand, int(instance.rounds), instance.salt)
        for i in range(k):
            xor = digests ^ instance.targets[i]
            j = int(np.argmin(xor))
            if xor[j] < best_xor[i]:
                best_xor[i] = xor[j]
                best[i] = cand[j]

    return best
