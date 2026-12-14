"""Is the headroom structural, or is it just a compute budget?

Re-measures the stronger solver's advantage against a reference given 2.5x its budget. The
shipped reference already starts a greedy expansion from every vertex, so "more budget"
cannot mean more starts of the same kind — it means 1.5n EXTRA randomised-tiebreak greedy
restarts on top, roughly 2.5x the reference's total work. If the stronger solver's margin
survives that, the margin is structural: it comes from the swap move, not from the clock.

Run from the competition directory (a subsample, for time):
    PYTHONPATH=../../_shared python tests/budget_recheck.py [n_tasks]
"""
import json
import sys
import time

sys.path.insert(0, "referee")
import numpy as np  # noqa: E402
from referee import build_instance, observation_for, reference_clique, is_clique  # noqa: E402

sys.path.insert(0, "tests")
from run_local import strong  # noqa: E402


def boosted_reference(instance, seed):
    adjacency = instance["adjacency"]
    n = instance["n"]
    best = int(reference_clique(instance).size)
    rng = np.random.default_rng(seed)
    for _ in range(int(1.5 * n)):
        v = int(rng.integers(0, n))
        clique = [v]
        candidates = adjacency[v].copy()
        while candidates.any():
            idx = np.flatnonzero(candidates)
            degree = adjacency[np.ix_(idx, idx)].sum(axis=1)
            pick = int(idx[int(np.argmax(degree + rng.random(idx.size) * 0.5))])
            clique.append(pick)
            candidates &= adjacency[pick]
        best = max(best, len(clique))
    return best


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    tasks = json.load(open("fixtures/input.json"))["tasks"]
    picked = tasks[:: max(1, len(tasks) // count)][:count]
    plain, boosted = [], []
    t0 = time.time()
    for index, task in enumerate(picked):
        conditions = {k: task[k] for k in ("n", "edge_prob", "planted_size")}
        instance = build_instance(12345, index, conditions)
        ref = int(reference_clique(instance).size)
        ref25 = boosted_reference(instance, index)
        got = np.asarray(strong(observation_for(instance)), dtype=np.int64)
        assert is_clique(instance["adjacency"], got)
        plain.append(min(5.0, got.size / ref))
        boosted.append(min(5.0, got.size / ref25))
    print(f"tasks sampled           {len(picked)}")
    print(f"stronger vs reference   {np.mean(plain):.4f}")
    print(f"stronger vs 2.5x ref    {np.mean(boosted):.4f}")
    print(f"reference improvement from 2.5x budget: "
          f"{(np.mean(plain) / np.mean(boosted) - 1) * 100:.2f}%   ({time.time() - t0:.0f}s)")
