"""Is the headroom structural, or is it just a compute budget?

Re-measures the stronger solver's advantage against a reference given 2.5x its budget. The
shipped reference runs pairwise exchange to convergence, so "more budget" cannot mean more
sweeps — it means restarts: the converged layout is perturbed and re-descended 1.5n extra
times, which is roughly 2.5x the reference's total work. If the stronger solver's margin
survives that, the margin is structural.

Run from the competition directory (a subsample, for time):
    PYTHONPATH=../../_shared python tests/budget_recheck.py [n_tasks]
"""
import json
import sys
import time

sys.path.insert(0, "referee")
import numpy as np  # noqa: E402
from referee import build_instance, cost, reference_assignment, _row_deltas  # noqa: E402

sys.path.insert(0, "tests")
from run_local import strong  # noqa: E402


def descend(instance, perm):
    n = instance["n"]
    for _ in range(200):
        moved = False
        for i in range(n):
            d = _row_deltas(instance, perm, i)
            d[i] = 0
            j = int(np.argmin(d))
            if d[j] < 0:
                perm[i], perm[j] = perm[j], perm[i]
                moved = True
        if not moved:
            break
    return perm


def boosted_reference(instance, seed):
    perm = reference_assignment(instance)
    best, best_cost = perm, cost(instance, perm)
    rng = np.random.default_rng(seed)
    n = instance["n"]
    for _ in range(int(1.5 * n)):
        p = best.copy()
        i, j = rng.integers(0, n, 2)
        p[i], p[j] = p[j], p[i]
        p = descend(instance, p)
        c = cost(instance, p)
        if c < best_cost:
            best, best_cost = p, c
    return best_cost


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    tasks = json.load(open("fixtures/input.json"))["tasks"]
    picked = tasks[:: max(1, len(tasks) // count)][:count]
    plain, boosted = [], []
    t0 = time.time()
    for index, task in enumerate(picked):
        conditions = {k: task[k] for k in ("n", "cluster_count", "inter_density")}
        instance = build_instance(12345, index, conditions)
        ref = cost(instance, reference_assignment(instance))
        ref25 = boosted_reference(instance, index)
        sub = cost(instance, np.asarray(strong({
            "n": instance["n"],
            "flow": instance["flow"].tolist(),
            "distance": instance["distance"].tolist(),
        }), dtype=np.int64))
        plain.append(min(5.0, ref / sub))
        boosted.append(min(5.0, ref25 / sub))
    print(f"tasks sampled           {len(picked)}")
    print(f"stronger vs reference   {np.mean(plain):.4f}")
    print(f"stronger vs 2.5x ref    {np.mean(boosted):.4f}")
    print(f"reference improvement from 2.5x budget: "
          f"{(np.mean(plain) / np.mean(boosted) - 1) * 100:.2f}%   ({time.time() - t0:.0f}s)")
