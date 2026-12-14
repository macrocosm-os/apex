"""Drive the squares_in_squares_n10 referee against submissions locally, without Docker.

Every adversarial submission below must score 0.0 and NONE may crash the referee; the
shipped baseline must score clearly above all of them. Run from anywhere:

    python tests/run_local.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

COMP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(COMP / "referee"))
sys.path.insert(0, str(COMP.parents[1] / "_shared"))

from gym_v1.client import PlayerError  # noqa: E402
from gym_v1.referee import RefereeContext  # noqa: E402

import referee as R  # noqa: E402


class LocalPlayer:
    """Stands in for the player sandbox, including the HTTP boundary's behaviour.

    A submission that raises surfaces as a PlayerError, exactly as a 500 from the player
    image would, and every response is round-tripped through JSON because the wire does.
    """

    def __init__(self, fn):
        self.fn = fn

    def act(self, observation, deadline_ms=None):
        try:
            result = self.fn(observation)
            if hasattr(result, "tolist"):
                result = result.tolist()
            return json.loads(json.dumps(result))
        except Exception as exc:  # noqa: BLE001
            raise PlayerError(f"player raised {type(exc).__name__}: {exc}") from None


def load_baseline():
    path = COMP / "player" / "submission.py"
    spec = importlib.util.spec_from_file_location("submission", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.solve


def raises(_observation):
    raise ValueError("boom")


def run(submissions, tasks, seed=12345):
    ctx = RefereeContext(
        match_id="local", seed=seed, config={"tasks": tasks}, player_urls=[], num_players=1
    )
    results = {}
    for name, fn in submissions.items():
        started = time.time()
        try:
            result = R.SquaresInSquaresReferee().play_game(ctx, [LocalPlayer(fn)])
            raw = result.raw_scores[0]
            results[name] = raw
            print(
                f"  {name:<24} raw_score {raw:8.5f}   scored "
                f"{result.metadata['scored']:>3}/{result.metadata['tasks']}   "
                f"{time.time() - started:5.1f}s"
            )
        except Exception as exc:  # noqa: BLE001
            results[name] = None
            print(f"  {name:<24} REFEREE CRASHED: {type(exc).__name__}: {exc}")
    return results


# --------------------------------------------------------------------------------------
# The adversarial set. Every one of these must score 0.0 and none may crash the referee.
# --------------------------------------------------------------------------------------

TASKS = json.loads((COMP / "fixtures" / "input.json").read_text())["tasks"]
N = R.NUM_SQUARES
REFERENCE = R.reference_placements(N)
_rng = np.random.default_rng(0)
_RANDOM = np.column_stack(
    [_rng.random(N) * 4.0, _rng.random(N) * 4.0, _rng.random(N) * 6.28]
).tolist()
_DUPLICATED = REFERENCE.copy()
_DUPLICATED[1] = _DUPLICATED[0]

#: The tolerance attack: take a feasible packing and pull its centres together by just
#: under the overlap tolerance, claiming a side the packing does not have. The referee's
#: rescale-before-measure rule is what this is here to test.
_SHRUNK = REFERENCE.copy()
_SHRUNK[:, :2] *= 1.0 - 4.9e-10

#: Angles far outside the sane range: cos() has lost all precision by here.
_HUGE_ANGLE = REFERENCE.copy()
_HUGE_ANGLE[:, 2] += 1e9


SUBMISSIONS = {
    "baseline (shipped)": load_baseline(),
    "reference packing": lambda o: REFERENCE.tolist(),
    "tolerance shrink": lambda o: _SHRUNK.tolist(),
    "huge angles": lambda o: _HUGE_ANGLE.tolist(),
    "empty": lambda o: [],
    "constant": lambda o: 0,
    "random placements": lambda o: _RANDOM,
    "all coincident": lambda o: np.zeros((N, 3)).tolist(),
    "malformed type": lambda o: {"not": "a list"},
    "nan": lambda o: np.full((N, 3), float("nan")).tolist(),
    "duplicate placements": lambda o: _DUPLICATED.tolist(),
    "out of range": lambda o: np.full((N, 3), 1e9).tolist(),
    "wrong shape": lambda o: np.zeros((N, 2)).tolist(),
    "raises": raises,
}

if __name__ == "__main__":
    measured = R.feasible_side(REFERENCE)
    print(f"squares_in_squares_n10 — {len(TASKS)} tasks, reference side {measured[0]:.6f}")
    run(SUBMISSIONS, TASKS)
