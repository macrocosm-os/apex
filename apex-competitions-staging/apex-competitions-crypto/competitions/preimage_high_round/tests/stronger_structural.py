"""Headroom probe: SAME hash budget as the baseline, spent better. Not shipped to miners.

Half the budget goes to uniform random search, the other half to a bit-flip hill climb
around the incumbent. Total hash evaluations are held equal to the baseline's, so whatever
margin this shows is ALGORITHMIC, not compute. That separation is the point — see
`stronger_budget.py` for the other half of the measurement.
"""

from __future__ import annotations

import numpy as np

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "player"))
from submission import _random_messages, mini_arx  # noqa: E402

MESSAGE_BITS = 64


def solve(observation: dict) -> list[int]:
    targets = np.array(observation["targets"], dtype=np.uint64)
    rounds = int(observation["rounds"])
    salt = (int(observation["salt"][0]), int(observation["salt"][1]))
    budget = int(observation["work_budget"])
    k = int(targets.shape[0])
    rng = np.random.default_rng(abs(hash((rounds, salt, int(targets[0]), "strong"))) % (1 << 63))

    best = np.zeros(k, dtype=np.uint64)
    best_xor = np.full(k, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)

    # Stage 1: half the budget on uniform search.
    chunk = 1 << 16
    remaining = budget // 2
    while remaining > 0:
        size = min(chunk, remaining)
        remaining -= size
        cand = _random_messages(rng, size)
        digests = mini_arx(cand, rounds, salt)
        for i in range(k):
            xor = digests ^ targets[i]
            j = int(np.argmin(xor))
            if xor[j] < best_xor[i]:
                best_xor[i] = xor[j]
                best[i] = cand[j]

    # Stage 2: the other half on a 1-to-3-bit-flip hill climb around each incumbent.
    per_target = max(1, (budget // 2) // k)
    batch = 2048
    bit = np.uint64(1)
    for i in range(k):
        spent = 0
        while spent < per_target:
            size = min(batch, per_target - spent)
            spent += size
            flips = rng.integers(0, MESSAGE_BITS, size=(size, 3))
            masks = (
                (bit << flips[:, 0].astype(np.uint64))
                ^ (bit << flips[:, 1].astype(np.uint64))
                ^ (bit << flips[:, 2].astype(np.uint64))
            )
            cand = best[i] ^ masks
            digests = mini_arx(cand, rounds, salt)
            xor = digests ^ targets[i]
            j = int(np.argmin(xor))
            if xor[j] < best_xor[i]:
                best_xor[i] = xor[j]
                best[i] = cand[j]

    return [int(v) for v in best.tolist()]
