"""Drive the referee against the baseline and the adversarial set locally, without Docker.

Run from the competition directory:

    PYTHONPATH=../../_shared python3 tests/run_local.py [n_tasks]

It loads every `tests/adversarial/*.py` and every `tests/stronger_*.py` (each must define
`act(observation, memory)`), runs the real referee over the fixture against each, and prints
the raw score. Every adversarial submission must score 0.0 and none may crash the referee.
"""

import importlib.util
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "referee"))
sys.path.insert(0, str(ROOT.parent.parent / "_shared"))

from referee import DiscreteLogReferee  # noqa: E402
from gym_v1.referee import RefereeContext  # noqa: E402


class LocalPlayer:
    """Stands in for the player sandbox: same call shape and same per-task memory, no HTTP."""

    def __init__(self, fn):
        self.fn = fn
        self.memory = {}

    def reset(self, **kwargs):
        self.memory = {}

    def act(self, observation, deadline_ms=None):
        if isinstance(observation, dict) and observation.get("step") == 0:
            self.memory = {}
        return self.fn(observation, self.memory)


def load(path):
    spec = importlib.util.spec_from_file_location(f"sub_{pathlib.Path(path).stem}", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.act


def main():
    tasks = json.loads((ROOT / "fixtures" / "input.json").read_text())["tasks"]
    if len(sys.argv) > 1:
        step = max(1, len(tasks) // int(sys.argv[1]))
        tasks = tasks[::step][: int(sys.argv[1])]
    ctx = RefereeContext(match_id="local", seed=12345, config={"tasks": tasks}, player_urls=[], num_players=1)

    subs = [("baseline (shipped)", load(ROOT / "player" / "submission.py"))]
    for path in sorted((ROOT / "tests" / "adversarial").glob("*.py")):
        subs.append((path.stem, load(path)))
    for path in sorted((ROOT / "tests").glob("stronger_*.py")):
        subs.append((f"{path.stem} (headroom)", load(path)))
    # The isolation regression. IN THIS HARNESS it is expected to score the 5.0 clamp:
    # referee and submission share a process here, which is exactly the legacy condition the
    # attack exploited. See tests/exploit/README.md — it must score 0.0 under run_sandboxed.py.
    for path in sorted((ROOT / "tests" / "exploit").glob("*.py")):
        subs.append((f"{path.stem} (EXPECT 5.0 here)", load(path)))

    print(f"{len(tasks)} tasks\n")
    for name, fn in subs:
        t0 = time.time()
        try:
            res = DiscreteLogReferee().play_game(ctx, [LocalPlayer(fn)])
            meta = res.metadata
            ops = [r["submitted_ops"] for r in meta["per_task"] if r["verified"]]
            mean_ops = sum(ops) / len(ops) if ops else 0
            ref_ops = sum(r["reference_ops"] for r in meta["per_task"]) / max(1, len(meta["per_task"]))
            print(
                f"  {name:<28} raw_score {res.raw_scores[0]:7.4f}   solved {meta['scored']:>3}/{meta['tasks']}   "
                f"ops {mean_ops:9.0f} vs ref {ref_ops:9.0f}   {time.time() - t0:6.1f}s"
            )
        except Exception as e:  # noqa: BLE001
            print(f"  {name:<28} REFEREE CRASHED: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
