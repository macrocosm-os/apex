"""Drive the referee against submissions locally, without Docker.

Run from the competition directory:   python tests/run_local.py
Pass a task count to run a shorter sweep:   python tests/run_local.py 40
Pass a name fragment to run a subset:       python tests/run_local.py 200 stronger
"""
import importlib.util
import json
import sys
import time

sys.path.insert(0, "referee")
sys.path.insert(0, "../../_shared")
from referee import InfluenceWeightedCascadeReferee  # noqa: E402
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
if len(sys.argv) > 1:
    step = max(1, len(tasks) // int(sys.argv[1]))
    tasks = tasks[::step][: int(sys.argv[1])]
ctx = RefereeContext(match_id="local", seed=12345, config={"tasks": tasks}, player_urls=[], num_players=1)

subs = {
    "baseline (shipped)": load("player/submission.py"),
    "stronger (headroom)": load("tests/stronger.py"),
    "empty": lambda o: [],
    "constant": lambda o: 0,
    "first k": lambda o: list(range(o["k"])),
    "random-ish": lambda o: list(range(0, o["num_nodes"], max(1, o["num_nodes"] // o["k"])))[: o["k"]],
    "too many": lambda o: list(range(o["k"] + 5)),
    "malformed": lambda o: {"not": "a list"},
    "nan": lambda o: [float("nan")] + list(range(o["k"] - 1)),
    "duplicates": lambda o: [0] * o["k"],
    "out of range": lambda o: [10 ** 9],
    "timedelta dtype": lambda o: __import__("numpy").array([1, 2, 3], dtype="timedelta64[s]"),
    "raises": lambda o: (_ for _ in ()).throw(ValueError("boom")),
}

only = sys.argv[2] if len(sys.argv) > 2 else ""

print("influence_max_weighted_cascade: {} tasks".format(len(tasks)))
for name, fn in subs.items():
    if only and only not in name:
        continue
    t0 = time.time()
    try:
        res = InfluenceWeightedCascadeReferee().play_game(ctx, [LocalPlayer(fn)])
        md = res.metadata
        print(
            f"  {name:<20} raw_score {res.raw_scores[0]:7.4f}   "
            f"scored {md['scored']:>3}/{md['tasks']}   {time.time() - t0:6.1f}s"
        )
    except Exception as e:  # noqa: BLE001
        print(f"  {name:<20} REFEREE CRASHED: {type(e).__name__}: {e}")
