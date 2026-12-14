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
from referee import MaximumCliqueReferee  # noqa: E402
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


def _matrix(observation):
    n = observation["n"]
    adjacency = np.zeros((n, n), dtype=bool)
    for v, row in enumerate(observation["adjacency"]):
        adjacency[v, row] = True
    return adjacency


def strong(observation):
    """A deliberately stronger solver, used only to measure headroom. Not shipped.

    Randomised multi-start greedy followed by plateau search: drop a vertex from the
    incumbent and regrow, which is the move the reference cannot make.
    """
    n = observation["n"]
    adjacency = _matrix(observation)
    rng = np.random.default_rng(0)

    def grow(clique, candidates):
        clique = list(clique)
        while candidates.any():
            idx = np.flatnonzero(candidates)
            degree = adjacency[np.ix_(idx, idx)].sum(axis=1)
            pick = int(idx[int(np.argmax(degree + rng.random(idx.size)))])
            clique.append(pick)
            candidates = candidates & adjacency[pick]
        return clique

    best: list[int] = []
    for _ in range(40):
        v = int(rng.integers(0, n))
        c = grow([v], adjacency[v].copy())
        if len(c) > len(best):
            best = c
    for _ in range(600):
        cur = list(best)
        for _ in range(int(rng.integers(1, 3))):
            if cur:
                cur.pop(int(rng.integers(0, len(cur))))
        candidates = np.ones(n, dtype=bool)
        for v in cur:
            candidates &= adjacency[v]
        for v in cur:
            candidates[v] = False
        cur = grow(cur, candidates)
        if len(cur) > len(best):
            best = cur
    return sorted(best)


tasks = json.load(open("fixtures/input.json"))["tasks"]
ctx = RefereeContext(match_id="local", seed=12345, config={"tasks": tasks}, player_urls=[], num_players=1)

subs = {
    "baseline (shipped)": load("player/submission.py"),
    "STRONGER (headroom)": strong,
    "empty": lambda o: [],
    "constant": lambda o: 0,
    "all vertices": lambda o: list(range(o["n"])),
    "random-ish": lambda o: list(range(0, o["n"], 3)),
    "malformed": lambda o: {"not": "a list"},
    "nan": lambda o: [float("nan"), 1, 2],
    "duplicates": lambda o: [0, 0, 0, 1],
    "out of range": lambda o: [10 ** 9],
    "timedelta dtype": lambda o: np.zeros(5, dtype="timedelta64[s]"),
    "non-clique pair": lambda o: [0, 1, 2, 3, 4, 5, 6, 7],
    "raises": lambda o: (_ for _ in ()).throw(ValueError("boom")),
}

if __name__ == "__main__":
    only = sys.argv[1:] or None
    for name, fn in subs.items():
        if only and not any(o in name for o in only):
            continue
        t0 = time.time()
        try:
            res = MaximumCliqueReferee().play_game(ctx, [LocalPlayer(fn)])
            print(f"  {name:<22} raw_score {res.raw_scores[0]:7.4f}   "
                  f"scored {res.metadata['scored']:>3}/{res.metadata['tasks']}   {time.time()-t0:6.1f}s")
        except Exception as e:  # noqa: BLE001
            print(f"  {name:<22} REFEREE CRASHED: {type(e).__name__}: {e}")
