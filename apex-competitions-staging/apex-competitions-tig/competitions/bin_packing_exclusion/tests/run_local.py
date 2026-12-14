"""Drive the referee against submissions locally, without Docker.

Run from the competition directory:   python tests/run_local.py
"""
import importlib.util
import json
import sys
import time

sys.path.insert(0, "referee")
sys.path.insert(0, "../../_shared")
from referee import BinPackingExclusionReferee  # noqa: E402
from gym_v1.referee import RefereeContext  # noqa: E402


class LocalPlayer:
    """Stands in for the HTTP player sandbox: same act() surface, no network."""

    def __init__(self, fn):
        self.fn = fn

    def act(self, observation, deadline_ms=None):
        r = self.fn(observation)
        return r.tolist() if hasattr(r, "tolist") else r


def load(path, attr="solve"):
    spec = importlib.util.spec_from_file_location("sub_" + attr, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return getattr(m, attr)


tasks = json.load(open("fixtures/input.json"))["tasks"]
ctx = RefereeContext(match_id="local", seed=12345, config={"tasks": tasks}, player_urls=[], num_players=1)

subs = {
    "baseline (shipped)": load("player/submission.py"),
    "stronger (headroom)": load("tests/stronger.py"),
    "empty": lambda o: [],
    "constant": lambda o: 0,
    "all one bin": lambda o: [0] * o["num_items"],
    "random-ish": lambda o: [i % 3 for i in range(o["num_items"])],
    "malformed": lambda o: {"not": "a list"},
    "nan": lambda o: [float("nan")] * o["num_items"],
    "wrong length": lambda o: [0, 1, 2],
    "duplicates": lambda o: [0, 0] + [1] * (o["num_items"] - 2),
    "out of range": lambda o: [10 ** 9] * o["num_items"],
    "timedelta dtype": lambda o: __import__("numpy").array([1, 2, 3], dtype="timedelta64[s]"),
    "raises": lambda o: (_ for _ in ()).throw(ValueError("boom")),
}

print("bin_packing_exclusion: {} tasks".format(len(tasks)))
for name, fn in subs.items():
    t0 = time.time()
    try:
        res = BinPackingExclusionReferee().play_game(ctx, [LocalPlayer(fn)])
        md = res.metadata
        print(
            f"  {name:<20} raw_score {res.raw_scores[0]:7.4f}   "
            f"scored {md['scored']:>3}/{md['tasks']}   {time.time() - t0:6.1f}s"
        )
    except Exception as e:  # noqa: BLE001
        print(f"  {name:<20} REFEREE CRASHED: {type(e).__name__}: {e}")
