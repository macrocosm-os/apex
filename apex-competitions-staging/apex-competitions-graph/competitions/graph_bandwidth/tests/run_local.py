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
from referee import GraphBandwidthReferee  # noqa: E402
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
    """A deliberately stronger solver, used only to measure headroom. Not shipped.

    Cuthill-McKee from a handful of starts, then simulated annealing that repeatedly lifts an
    endpoint of a critical edge and reinserts it near the middle of that edge — a move the
    construction heuristics cannot make at all.
    """
    n = observation["n"]
    edges = np.asarray(observation["edges"], dtype=np.int64)
    adjacency = np.zeros((n, n), dtype=bool)
    adjacency[edges[:, 0], edges[:, 1]] = True
    adjacency[edges[:, 1], edges[:, 0]] = True
    degree = adjacency.sum(axis=1)
    rng = np.random.default_rng(0)

    def cm(start):
        from collections import deque
        seen = np.zeros(n, dtype=bool)
        order = []
        q = deque([start])
        seen[start] = True
        while q or not seen.all():
            if not q:
                rem = np.flatnonzero(~seen)
                nxt = int(rem[int(np.argmin(degree[rem]))])
                q.append(nxt)
                seen[nxt] = True
            u = q.popleft()
            order.append(u)
            nb = [int(v) for v in np.flatnonzero(adjacency[u]) if not seen[v]]
            nb.sort(key=lambda v: int(degree[v]))
            for v in nb:
                seen[v] = True
                q.append(v)
        return order

    def pos_of(order):
        p = np.empty(n, dtype=np.int64)
        p[np.asarray(order)] = np.arange(n)
        return p

    def cv(p):
        d = np.abs(p[edges[:, 0]] - p[edges[:, 1]])
        m = int(d.max())
        return m, int((d == m).sum())

    starts = [0] + [int(x) for x in rng.integers(0, n, 7)]
    best_pos, best_key = None, None
    for s in starts:
        o = cm(s)
        for cand in (o, o[::-1]):
            p = pos_of(cand)
            k = cv(p)
            if best_key is None or k < best_key:
                best_key, best_pos = k, p

    pos = best_pos.copy()
    cur = best_key
    iters = 12000
    for t in range(iters):
        T = 3.0 * (1 - t / iters) + 1e-6
        d = np.abs(pos[edges[:, 0]] - pos[edges[:, 1]])
        m = int(d.max())
        critical = edges[d >= m - 1]
        e = critical[rng.integers(0, len(critical))]
        u = int(e[int(rng.integers(0, 2))])
        target = int(np.clip((int(pos[int(e[0])]) + int(pos[int(e[1])])) // 2 + int(rng.integers(-5, 6)), 0, n - 1))
        here = int(pos[u])
        if target == here:
            continue
        if target < here:
            pos[(pos >= target) & (pos < here)] += 1
        else:
            pos[(pos > here) & (pos <= target)] -= 1
        pos[u] = target
        key = cv(pos)
        delta = (key[0] - cur[0]) * 50 + (key[1] - cur[1])
        if delta <= 0 or rng.random() < np.exp(-delta / T):
            cur = key
            if key < best_key:
                best_key, best_pos = key, pos.copy()
        else:
            if target < here:
                pos[(pos > target) & (pos <= here)] -= 1
            else:
                pos[(pos >= here) & (pos < target)] += 1
            pos[u] = here
            cur = cv(pos)

    order = np.empty(n, dtype=np.int64)
    order[best_pos] = np.arange(n)
    return order.tolist()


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
            res = GraphBandwidthReferee().play_game(ctx, [LocalPlayer(fn)])
            print(f"  {name:<22} raw_score {res.raw_scores[0]:7.4f}   "
                  f"scored {res.metadata['scored']:>3}/{res.metadata['tasks']}   {time.time()-t0:6.1f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"  {name:<22} REFEREE CRASHED: {type(e).__name__}: {e}", flush=True)
