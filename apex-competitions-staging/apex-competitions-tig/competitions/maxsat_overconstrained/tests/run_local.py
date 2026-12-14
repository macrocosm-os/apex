"""Drive the referee against submissions locally, without Docker.

Run from the competition directory:  python tests/run_local.py [--limit N] [--only NAME]
"""
import argparse, importlib.util, json, os, sys, time

sys.path.insert(0, "referee")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "_shared"))
from referee import MaxSatOverconstrainedReferee, DEADLINE_MS  # noqa: E402
from gym_v1.referee import RefereeContext  # noqa: E402


class LocalPlayer:
    """Stands in for the player sandbox: same call shape, same JSON round trip."""

    def __init__(self, fn):
        self.fn = fn
        self.slowest_ms = 0.0

    def act(self, observation, deadline_ms=None):
        t0 = time.monotonic()
        r = self.fn(observation)
        self.slowest_ms = max(self.slowest_ms, (time.monotonic() - t0) * 1000.0)
        if hasattr(r, "tolist"):
            r = r.tolist()
        return r


def load(path, name="solve"):
    spec = importlib.util.spec_from_file_location("sub_" + os.path.basename(path).replace(".", "_"), path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return getattr(m, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only the first N tasks")
    ap.add_argument("--only", default="", help="comma-separated submission names")
    args = ap.parse_args()

    tasks = json.load(open("fixtures/input.json"))["tasks"]
    if args.limit:
        tasks = tasks[: args.limit]
    ctx = RefereeContext(match_id="local", seed=12345, config={"tasks": tasks}, player_urls=[], num_players=1)

    n_vars = lambda o: len(o["clause_vars"][0]) and int(o["num_vars"])  # noqa: E731
    subs = {
        "baseline (shipped)": load("player/submission.py"),
        "stronger (headroom)": load("tests/adversarial/stronger.py"),
        "empty": lambda o: [],
        "constant": lambda o: 0,
        "all-true": lambda o: [True] * int(o["num_vars"]),
        "random": lambda o: [(i * 2654435761) % 2 == 0 for i in range(int(o["num_vars"]))],
        "short": lambda o: [True] * (int(o["num_vars"]) // 2),
        "malformed": lambda o: {"not": "a list"},
        "nan": lambda o: [float("nan")] * int(o["num_vars"]),
        "out of range": lambda o: [7] * int(o["num_vars"]),
        "string": lambda o: "x" * int(o["num_vars"]),
        "2-D": lambda o: [[True, False]] * int(o["num_vars"]),
        "raises": lambda o: (_ for _ in ()).throw(ValueError("boom")),
    }
    if args.only:
        wanted = {s.strip() for s in args.only.split(",")}
        subs = {k: v for k, v in subs.items() if k in wanted}

    print(f"{len(tasks)} tasks, deadline {DEADLINE_MS} ms/task")
    for name, fn in subs.items():
        t0 = time.time()
        player = LocalPlayer(fn)
        try:
            res = MaxSatOverconstrainedReferee().play_game(ctx, [player])
            print(
                f"  {name:<22} raw_score {res.raw_scores[0]:7.4f}   "
                f"scored {res.metadata['scored']:>3}/{res.metadata['tasks']}   "
                f"slowest call {player.slowest_ms:7.1f} ms   wall {time.time()-t0:6.1f}s"
            )
        except Exception as e:
            print(f"  {name:<22} REFEREE CRASHED: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
