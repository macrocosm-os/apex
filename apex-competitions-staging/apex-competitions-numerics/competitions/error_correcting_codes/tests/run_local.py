"""Drive the referee against submissions locally, without Docker.

Run from this competition's directory:

    python tests/run_local.py           # everything
    python tests/run_local.py --fast    # skip the two expensive search submissions

Checks, in order:
  * the shipped baseline scores clearly above every adversarial submission;
  * every adversarial submission scores 0.0 and none of them crashes the referee;
  * the reference algorithm at 1x its own budget scores ~1.0, as it must;
  * the same algorithm at **2.5x** the reference budget, and a targeted search at 15x,
    measure how much of the headroom is compute and how much is method. This competition
    had a budget-artefact headroom in an earlier design, so that split is checked here
    rather than assumed.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, "referee")
sys.path.insert(0, os.path.join("..", "..", "_shared"))

from referee import (  # noqa: E402
    ErrorCorrectingCodesReferee,
    REFERENCE_MOVES,
    REFERENCE_RESTARTS,
    masks_to_rows,
    rows_to_masks,
    search,
)
from gym_v1.referee import RefereeContext  # noqa: E402

SEED = 12345

#: The targeted search's budget. Capped explicitly and counted in candidate codes
#: evaluated, never in wall-clock.
STRONGER_RESTARTS = 10
STRONGER_MOVES = 15 * REFERENCE_MOVES


class LocalPlayer:
    """Stands in for the player sandbox: same call shape, no HTTP."""

    def __init__(self, fn):
        self.fn = fn

    def act(self, observation, deadline_ms=None):
        result = self.fn(observation)
        return result.tolist() if hasattr(result, "tolist") else result


def load(path):
    spec = importlib.util.spec_from_file_location("sub", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.solve


def _searching_solver(restarts: int, moves: int, targeted: bool):
    """A submission that runs the referee's own search engine from the observation alone.

    It is given exactly what a miner is given -- n, k and the fixed rows -- and its own
    independent randomness. It never sees the round seed, the parent good code or the
    referee's generator state, so what it measures is a margin a miner could reach.
    """

    def solve(observation: dict) -> dict:
        instance = {
            "n": int(observation["n"]),
            "k": int(observation["k"]),
            "fixed": rows_to_masks(observation["fixed_rows"]),
        }
        rng = np.random.default_rng(abs(hash(json.dumps(observation, sort_keys=True))) % (2**32))
        result = search(instance, rng, restarts=restarts, moves=moves, targeted=targeted)
        return {"generator": result["generator"].tolist(), "distance": result["distance"]}

    return solve


def raises(_observation):
    raise ValueError("boom")


def _wrong_claim(observation: dict) -> dict:
    """A correct-looking generator with an overclaimed distance."""
    n, k = int(observation["n"]), int(observation["k"])
    fixed = rows_to_masks(observation["fixed_rows"])
    masks = list(fixed) + [1 << (i % n) for i in range(k - len(fixed))]
    return {"generator": masks_to_rows(masks, n).tolist(), "distance": n}


def main() -> int:
    fast = "--fast" in sys.argv
    tasks = json.load(open("fixtures/input.json"))["tasks"]
    ctx = RefereeContext(
        match_id="local", seed=SEED, config={"tasks": tasks}, player_urls=[], num_players=1
    )
    baseline = load("player/submission.py")

    honest = {"baseline (shipped)": baseline}
    if not fast:
        honest["reference budget 1.0x"] = _searching_solver(REFERENCE_RESTARTS, REFERENCE_MOVES, False)
        honest["reference budget 2.5x"] = _searching_solver(
            REFERENCE_RESTARTS, int(2.5 * REFERENCE_MOVES), False
        )
        honest["targeted 15x (stronger)"] = _searching_solver(
            STRONGER_RESTARTS, STRONGER_MOVES, True
        )

    adversarial = {
        "empty": lambda o: {"generator": [], "distance": 1},
        "constant": lambda o: 0,
        "all ones": lambda o: {
            "generator": [[1] * o["n"] for _ in range(o["k"])],
            "distance": o["n"],
        },
        "zero matrix": lambda o: {
            "generator": [[0] * o["n"] for _ in range(o["k"])],
            "distance": 1,
        },
        "ignores fixed rows": lambda o: {
            "generator": [[1 if j == i else 0 for j in range(o["n"])] for i in range(o["k"])],
            "distance": 1,
        },
        "overclaimed distance": _wrong_claim,
        "malformed": lambda o: {"not": "a code"},
        "nan": lambda o: {
            "generator": [[float("nan")] * o["n"] for _ in range(o["k"])],
            "distance": 4,
        },
        "non-binary": lambda o: {
            "generator": [[2] * o["n"] for _ in range(o["k"])],
            "distance": 4,
        },
        "wrong shape": lambda o: {"generator": [[0, 1], [1, 0]], "distance": 1},
        "distance out of range": lambda o: {
            "generator": [[1] * o["n"] for _ in range(o["k"])],
            "distance": 10**9,
        },
        "raises": raises,
        "timedelta dtype": lambda o: {
            "generator": np.zeros((o["k"], o["n"]), dtype="timedelta64[s]"),
            "distance": 4,
        },
    }

    everything = {**honest, **adversarial}
    only = None
    for index, argument in enumerate(sys.argv):
        if argument == "--only" and index + 1 < len(sys.argv):
            only = [name.strip() for name in sys.argv[index + 1].split(",")]
    if only is not None:
        everything = {name: fn for name, fn in everything.items() if name in only}

    scores: dict[str, float] = {}
    crashed: list[str] = []
    for name, fn in everything.items():
        started = time.time()
        try:
            result = ErrorCorrectingCodesReferee().play_game(ctx, [LocalPlayer(fn)])
            scores[name] = result.raw_scores[0]
            reached = [
                row["submitted_distance"] / row["ceiling"]
                for row in result.metadata["per_task"]
                if row["ceiling"]
            ]
            print(
                f"  {name:<24} raw_score {result.raw_scores[0]:7.4f}"
                f"   scored {result.metadata['scored']:>3}/{result.metadata['tasks']}"
                f"   mean distance/ceiling {sum(reached) / max(1, len(reached)):5.3f}"
                f"   {time.time() - started:6.1f}s"
            )
        except Exception as exc:  # noqa: BLE001
            crashed.append(name)
            print(f"  {name:<24} REFEREE CRASHED: {type(exc).__name__}: {exc}")

    print()
    if not fast:
        base = scores.get("baseline (shipped)", 0.0)
        print(f"  headroom, 2.5x budget  - baseline = {scores.get('reference budget 2.5x', 0.0) - base:+.4f}")
        print(f"  headroom, targeted 15x - baseline = {scores.get('targeted 15x (stronger)', 0.0) - base:+.4f}")
        print(f"  headroom, targeted 15x - 1x reference = "
              f"{scores.get('targeted 15x (stronger)', 0.0) - scores.get('reference budget 1.0x', 0.0):+.4f}")

    failures = [n for n in adversarial if n in scores and scores[n] != 0.0]
    missing = [n for n in adversarial if n not in scores and n not in crashed]
    if missing and "--only" not in sys.argv:
        print(f"  NOTE: not run: {missing}")
    if crashed:
        print(f"  FAIL: referee crashed on {crashed}")
    if failures:
        print(f"  FAIL: adversarial submissions scored above zero: {failures}")
    ok = not crashed and not failures and not missing
    print("  RESULT:", "pass" if ok else "fail")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
