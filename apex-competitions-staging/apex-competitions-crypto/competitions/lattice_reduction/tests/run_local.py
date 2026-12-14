"""Drive the referee against the baseline and the adversarial set locally, without Docker.

Run from the competition directory:

    PYTHONPATH=../../_shared python3 tests/run_local.py

It loads every `tests/adversarial/*.py` (each must define `solve(observation)`), runs the
real referee over the full fixture against each, and prints the raw score. Every adversarial
submission must score 0.0 and none may crash the referee.
"""

import importlib.util
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "referee"))
sys.path.insert(0, str(ROOT.parent.parent / "_shared"))

from referee import LatticeReductionReferee  # noqa: E402
from gym_v1.referee import RefereeContext  # noqa: E402


class LocalPlayer:
    """Stands in for the player sandbox: same call shape, no HTTP."""

    def __init__(self, fn):
        self.fn = fn

    def act(self, observation, deadline_ms=None):
        r = self.fn(observation)
        return r.tolist() if hasattr(r, "tolist") else r


def load(path):
    spec = importlib.util.spec_from_file_location(f"sub_{pathlib.Path(path).stem}", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.solve


def main():
    tasks = json.loads((ROOT / "fixtures" / "input.json").read_text())["tasks"]
    if len(sys.argv) > 1:
        count = int(sys.argv[1])
        tasks = tasks[:: max(1, len(tasks) // count)][:count]
    ctx = RefereeContext(match_id="local", seed=12345, config={"tasks": tasks}, player_urls=[], num_players=1)

    subs = [("baseline (shipped)", load(ROOT / "player" / "submission.py"))]
    for path in sorted((ROOT / "tests" / "adversarial").glob("*.py")):
        subs.append((path.stem, load(path)))
    for path in sorted((ROOT / "tests").glob("stronger_*.py")):
        subs.append((f"{path.stem} (headroom)", load(path)))

    print(f"{len(tasks)} tasks\n")
    for name, fn in subs:
        t0 = time.time()
        try:
            res = LatticeReductionReferee().play_game(ctx, [LocalPlayer(fn)])
            rows = res.metadata["per_task"]
            gh = [r["submitted_norm_over_gh"] for r in rows if r["submitted_norm_over_gh"] > 0]
            ref_gh = sum(r["reference_norm_over_gh"] for r in rows) / max(1, len(rows))
            print(
                f"  {name:<28} raw_score {res.raw_scores[0]:7.4f}   "
                f"scored {res.metadata['scored']:>3}/{res.metadata['tasks']}   "
                f"norm/GH {(sum(gh) / len(gh) if gh else 0):6.3f} vs ref {ref_gh:6.3f}   {time.time() - t0:6.1f}s"
            )
        except Exception as e:  # noqa: BLE001
            print(f"  {name:<28} REFEREE CRASHED: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
