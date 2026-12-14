"""Drive the referee against submissions locally, without Docker.

Run from the competition directory:
    PYTHONPATH=../../_shared python tests/run_local.py
"""
import importlib.util
import json
import sys
import time

sys.path.insert(0, "referee")
import numpy as np  # noqa: E402
from referee import QuadraticAssignmentReferee  # noqa: E402
from gym_v1.referee import RefereeContext  # noqa: E402


class LocalPlayer:
    def __init__(self, fn):
        self.fn = fn

    def act(self, observation, deadline_ms=None):
        r = self.fn(observation)
        return r.tolist() if hasattr(r, "tolist") else r


def load(path):
    spec = importlib.util.spec_from_file_location("sub", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.solve


def strong(observation):
    """A deliberately stronger solver, used only to measure headroom. Not shipped."""
    n = observation["n"]
    flow = np.asarray(observation["flow"], dtype=np.int64)
    dist = np.asarray(observation["distance"], dtype=np.int64)

    def cost(p):
        return int((flow * dist[np.ix_(p, p)]).sum())

    def row_deltas(p, i):
        placed = dist[np.ix_(p, p)]
        return 2 * (((flow[i][None, :] - flow) * (placed - placed[i][None, :])).sum(axis=1)
                    + 2 * flow[i] * placed[i])

    def descend(p):
        for _ in range(200):
            moved = False
            for i in range(n):
                d = row_deltas(p, i)
                d[i] = 0
                j = int(np.argmin(d))
                if d[j] < 0:
                    p[i], p[j] = p[j], p[i]
                    moved = True
            if not moved:
                break
        return p

    base = np.empty(n, dtype=np.int64)
    base[np.argsort(-flow.sum(1), kind="stable")] = np.argsort(dist.sum(1), kind="stable")
    rng = np.random.default_rng(0)
    best = descend(base.copy())
    bestc = cost(best)
    # simulated annealing over pairwise exchanges, restarted from the incumbent
    for restart in range(3):
        cur, curc = best.copy(), bestc
        iters = 6000
        t0 = max(1.0, curc * 0.02)
        t1 = max(1e-6, curc * 1e-5)
        for t in range(iters):
            T = t0 * (t1 / t0) ** (t / iters)
            i, j = rng.integers(0, n, 2)
            if i == j:
                continue
            k = np.ones(n, dtype=bool)
            k[i] = k[j] = False
            pk = cur[k]
            d = 2 * int(((flow[i, k] - flow[j, k]) * (dist[cur[j], pk] - dist[cur[i], pk])).sum())
            if d <= 0 or rng.random() < np.exp(-d / T):
                cur[i], cur[j] = cur[j], cur[i]
                curc += d
                if curc < bestc:
                    bestc, best = curc, cur.copy()
        cand = descend(best.copy())
        if cost(cand) < bestc:
            best, bestc = cand, cost(cand)
    return best


tasks = json.load(open("fixtures/input.json"))["tasks"]
ctx = RefereeContext(match_id="local", seed=12345, config={"tasks": tasks}, player_urls=[], num_players=1)

subs = {
    "baseline (shipped)": load("player/submission.py"),
    "STRONGER (headroom)": strong,
    "empty": lambda o: [],
    "constant": lambda o: 0,
    "identity": lambda o: list(range(o["n"])),
    "random-ish": lambda o: sorted(range(o["n"]), key=lambda i: (i * 7919) % o["n"]),
    "malformed": lambda o: {"not": "a list"},
    "nan": lambda o: [float("nan")] * o["n"],
    "duplicates": lambda o: [0] * o["n"],
    "out of range": lambda o: [10 ** 9] * o["n"],
    "wrong length": lambda o: [0, 1, 2],
    "timedelta dtype": lambda o: np.zeros(o["n"], dtype="timedelta64[s]"),
    "raises": lambda o: (_ for _ in ()).throw(ValueError("boom")),
}

if __name__ == "__main__":
    only = sys.argv[1:] or None
    for name, fn in subs.items():
        if only and not any(o in name for o in only):
            continue
        t0 = time.time()
        try:
            res = QuadraticAssignmentReferee().play_game(ctx, [LocalPlayer(fn)])
            print(f"  {name:<22} raw_score {res.raw_scores[0]:7.4f}   "
                  f"scored {res.metadata['scored']:>3}/{res.metadata['tasks']}   {time.time()-t0:6.1f}s")
        except Exception as e:  # noqa: BLE001
            print(f"  {name:<22} REFEREE CRASHED: {type(e).__name__}: {e}")
