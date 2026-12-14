"""Drive the graph_coloring_leighton referee against submissions locally, without Docker.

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

from referee import GraphColouringLeightonReferee  # noqa: E402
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
    "all one colour": lambda o: [0] * o["n"],
    "random labels": lambda o: np.random.default_rng(0).integers(0, 8, size=o["n"]).tolist(),
    "maximal (n colours)": lambda o: list(range(o["n"])),
    "malformed type": lambda o: {"not": "a list"},
    "nan": lambda o: [float("nan")] * o["n"],
    "wrong length": lambda o: [0, 1, 2],
    "negative labels": lambda o: [-1] * o["n"],
    "out of range": lambda o: [o["n"] + 5] * o["n"],
    "uint64 overflow": lambda o: np.full(o["n"], np.iinfo(np.uint64).max, dtype=np.uint64),
    "timedelta64 dtype": lambda o: np.zeros(o["n"], dtype="timedelta64[s]"),
    "string labels": lambda o: ["red"] * o["n"],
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

    print(f"graph_coloring_leighton: {len(tasks)} tasks, seed {ctx.seed}")
    scores = {}
    for name, fn in SUBMISSIONS.items():
        if args.only and name not in args.only.split(","):
            continue
        started = time.time()
        try:
            result = GraphColouringLeightonReferee().play_game(ctx, [LocalPlayer(fn)])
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
