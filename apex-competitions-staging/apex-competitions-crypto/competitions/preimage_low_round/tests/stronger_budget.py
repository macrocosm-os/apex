"""Headroom probe: the SAME algorithm as the shipped baseline at EIGHT TIMES the budget.

Not shipped to miners, and not evidence of an algorithmic ladder — it is the control that
says how much of `stronger_structural.py`'s margin is merely compute. The suggested
`work_budget` in the observation is advisory: the real limit on a submission is the per-task
deadline, so a miner can and will spend more than the reference does. This measures what
that alone buys.
"""

from __future__ import annotations

import numpy as np

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "player"))
from submission import _random_messages, mini_arx  # noqa: E402


def solve(observation: dict) -> list[int]:
    targets = np.array(observation["targets"], dtype=np.uint64)
    rounds = int(observation["rounds"])
    salt = (int(observation["salt"][0]), int(observation["salt"][1]))
    budget = int(observation["work_budget"]) * 8
    k = int(targets.shape[0])
    rng = np.random.default_rng(abs(hash((rounds, salt, int(targets[0]), "budget"))) % (1 << 63))

    best = np.zeros(k, dtype=np.uint64)
    best_xor = np.full(k, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)

    chunk = 1 << 16
    remaining = budget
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

    return [int(v) for v in best.tolist()]
