"""Drive the referee against submissions locally, without Docker."""
import json, sys, time, importlib.util
sys.path.insert(0, "referee")
from referee import QuadraticKnapsackReferee, HISTORY_DIR
from gym_v1.referee import RefereeContext
from gym_v1.client import PlayerError

class LocalPlayer:
    def __init__(self, fn): self.fn = fn
    def act(self, observation, deadline_ms=None):
        r = self.fn(observation)
        return r.tolist() if hasattr(r, "tolist") else r

def load(path):
    spec = importlib.util.spec_from_file_location("sub", path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.solve

tasks = json.load(open("fixtures/input.json"))["tasks"]
ctx = RefereeContext(match_id="local", seed=12345, config={"tasks": tasks}, player_urls=[], num_players=1)

subs = {
  "baseline (shipped)": load("player/submission.py"),
  "empty":        lambda o: [],
  "constant":     lambda o: 0,
  "random-ish":   lambda o: list(range(0, len(o["weights"]), 3)),
  "all items":    lambda o: list(range(len(o["weights"]))),
  "malformed":    lambda o: {"not": "a list"},
  "nan":          lambda o: [float("nan"), 1, 2],
  "duplicates":   lambda o: [0, 0, 0, 1],
  "out of range": lambda o: [10**9],
  "raises":       lambda o: (_ for _ in ()).throw(ValueError("boom")),
}
for name, fn in subs.items():
    t0 = time.time()
    try:
        res = QuadraticKnapsackReferee().play_game(ctx, [LocalPlayer(fn)])
        print(f"  {name:<20} raw_score {res.raw_scores[0]:7.4f}   scored {res.metadata['scored']:>3}/{res.metadata['tasks']}   {time.time()-t0:5.1f}s")
    except Exception as e:
        print(f"  {name:<20} REFEREE CRASHED: {type(e).__name__}: {e}")
