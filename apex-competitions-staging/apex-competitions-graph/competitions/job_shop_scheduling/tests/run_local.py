"""Drive the job_shop_scheduling referee against submissions locally, without Docker.

Run from this competition's directory:

    PYTHONPATH=../../_shared python3 tests/run_local.py [--only NAME] [--tasks N]

Every entry below the baseline is an adversarial submission. The contract this file asserts
is that each of them scores zero (or a defensible near-zero, flagged in the output) and that
NONE of them makes the referee raise. The last two entries measure headroom: the shipped
baseline against a deliberately stronger solver, both over the full fixture.
"""

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
COMP = HERE.parent
sys.path.insert(0, str(COMP / "referee"))
sys.path.insert(0, str(COMP.parent.parent / "_shared"))

from referee import JobShopReferee  # noqa: E402
from gym_v1.referee import RefereeContext  # noqa: E402


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


baseline = _load(COMP / "player" / "submission.py", "shipped_submission").solve
stronger = _load(HERE / "stronger_solver.py", "stronger_solver").solve


class LocalPlayer:
    """Stands in for the player sandbox: same call shape, no HTTP."""

    def __init__(self, fn):
        self.fn = fn

    def act(self, observation, deadline_ms=None):
        result = self.fn(observation)
        return result.tolist() if hasattr(result, "tolist") else result


def _raises(observation):
    raise ValueError("boom")


SUBMISSIONS = {
    "baseline (shipped)": baseline,
    "empty": lambda o: [],
    "constant scalar": lambda o: 0,
    "all machine 0 at t=0": lambda o: [[0, 0]] * o["num_ops"],
    "random schedule": lambda o: np.stack(
        [
            np.random.default_rng(0).integers(0, o["num_machines"], size=o["num_ops"]),
            np.random.default_rng(1).integers(0, 500, size=o["num_ops"]),
        ],
        axis=1,
    ).tolist(),
    "malformed type": lambda o: {"not": "a list"},
    "nan": lambda o: [[float("nan"), 0.0]] * o["num_ops"],
    "wrong shape": lambda o: [0] * o["num_ops"],
    "negative starts": lambda o: [[0, -1]] * o["num_ops"],
    "machine out of range": lambda o: [[o["num_machines"] + 3, 0]] * o["num_ops"],
    "absurd start time": lambda o: [[0, 10**12]] * o["num_ops"],
    "uint64 overflow": lambda o: np.full((o["num_ops"], 2), np.iinfo(np.uint64).max, dtype=np.uint64),
    "timedelta64 dtype": lambda o: np.zeros((o["num_ops"], 2), dtype="timedelta64[s]"),
    "raises": _raises,

    "STRONGER (headroom)": stronger,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default=None, help="comma-separated submission names to run")
    parser.add_argument("--tasks", type=int, default=0, help="truncate the fixture to N tasks")
    parser.add_argument("--offset", type=int, default=0, help="skip the first N tasks")
    args = parser.parse_args()

    tasks = json.loads((COMP / "fixtures" / "input.json").read_text())["tasks"]
    tasks = tasks[args.offset :]
    if args.tasks:
        tasks = tasks[: args.tasks]
    ctx = RefereeContext(match_id="local", seed=12345, config={"tasks": tasks}, player_urls=[], num_players=1)

    print(f"job_shop_scheduling: {len(tasks)} tasks, seed {ctx.seed}")
    scores = {}
    for name, fn in SUBMISSIONS.items():
        if args.only and name not in args.only.split(","):
            continue
        started = time.time()
        try:
            result = JobShopReferee().play_game(ctx, [LocalPlayer(fn)])
        except Exception as exc:  # noqa: BLE001 - this is the thing being tested
            print(f"  {name:<22} REFEREE CRASHED: {type(exc).__name__}: {exc}")
            continue
        raw = result.raw_scores[0]
        scores[name] = raw
        meta = result.metadata
        print(
            f"  {name:<22} raw_score {raw:7.4f}   scored {meta['scored']:>3}/{meta['tasks']}"
            f"   {time.time() - started:6.1f}s"
        )

    if "baseline (shipped)" in scores and "STRONGER (headroom)" in scores:
        base, strong = scores["baseline (shipped)"], scores["STRONGER (headroom)"]
        print(
            f"\n  headroom = stronger - baseline = {strong:.4f} - {base:.4f} = {strong - base:+.4f}"
            f"  ({100 * (strong - base) / base:+.2f}% of baseline)"
        )


if __name__ == "__main__":
    main()
