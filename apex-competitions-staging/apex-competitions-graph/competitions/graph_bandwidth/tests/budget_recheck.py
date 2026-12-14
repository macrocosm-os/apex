"""Is the headroom structural, or is it just a compute budget?

Re-measures the stronger solver's advantage against a reference given 2.5x its budget. The
shipped reference already runs Cuthill-McKee from every start in both orientations, so "more
budget" cannot mean more starts of the same kind — it means 1.5n EXTRA randomised-tiebreak
Cuthill-McKee layouts on top, roughly 2.5x the reference's total work. If the stronger
solver's margin survives that, the margin is structural: it comes from reordering an
existing layout, which no amount of re-running a construction heuristic reproduces.

Run from the competition directory (a subsample, for time):
    PYTHONPATH=../../_shared python tests/budget_recheck.py [n_tasks]
"""
import json
import sys
import time
from collections import deque

sys.path.insert(0, "referee")
import numpy as np  # noqa: E402
from referee import (  # noqa: E402
    build_instance, bandwidth, observation_for, reference_position, _position_of,
)

sys.path.insert(0, "tests")
from run_local import strong  # noqa: E402


def _random_cm(adjacency, start, rng):
    n = adjacency.shape[0]
    degree = adjacency.sum(axis=1)
    seen = np.zeros(n, dtype=bool)
    order = []
    q = deque([start])
    seen[start] = True
    while q or not seen.all():
        if not q:
            rem = np.flatnonzero(~seen)
            nxt = int(rem[0])
            q.append(nxt)
            seen[nxt] = True
        u = q.popleft()
        order.append(u)
        nb = [int(v) for v in np.flatnonzero(adjacency[u]) if not seen[v]]
        nb.sort(key=lambda v: (int(degree[v]), rng.random()))
        for v in nb:
            seen[v] = True
            q.append(v)
    return order


def boosted_reference(instance, seed):
    best = bandwidth(instance, reference_position(instance))
    rng = np.random.default_rng(seed)
    n = instance["n"]
    for _ in range(int(1.5 * n)):
        order = _random_cm(instance["adjacency"], int(rng.integers(0, n)), rng)
        for cand in (order, order[::-1]):
            best = min(best, bandwidth(instance, _position_of(cand)))
    return best


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    tasks = json.load(open("fixtures/input.json"))["tasks"]
    picked = tasks[:: max(1, len(tasks) // count)][:count]
    plain, boosted = [], []
    t0 = time.time()
    for index, task in enumerate(picked):
        conditions = {k: task[k] for k in ("n", "block_size", "block_density", "chord_ratio")}
        instance = build_instance(12345, index, conditions)
        ref = bandwidth(instance, reference_position(instance))
        ref25 = boosted_reference(instance, index)
        order = np.asarray(strong(observation_for(instance)), dtype=np.int64)
        got = bandwidth(instance, _position_of(order))
        plain.append(min(5.0, ref / got))
        boosted.append(min(5.0, ref25 / got))
    print(f"tasks sampled           {len(picked)}")
    print(f"stronger vs reference   {np.mean(plain):.4f}")
    print(f"stronger vs 2.5x ref    {np.mean(boosted):.4f}")
    print(f"reference improvement from 2.5x budget: "
          f"{(np.mean(plain) / np.mean(boosted) - 1) * 100:.2f}%   ({time.time() - t0:.0f}s)")
