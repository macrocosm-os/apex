"""Drive the fast_matmul_2x3x3x2 referee against submissions locally, without Docker.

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
            result = R.FastMatmulReferee().play_game(ctx, [LocalPlayer(fn)])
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
INSTANCE = R.build_instance({"a": R.SHAPE[0], "b": R.SHAPE[1], "c": R.SHAPE[2]})
LENGTH = INSTANCE["factor_length"]
NAIVE = INSTANCE["naive_rank"]
RECORD = R.reference_factors(INSTANCE).tolist()
_rng = np.random.default_rng(0)
_RANDOM_ROWS = _rng.integers(-1, 2, size=(NAIVE, LENGTH)).tolist()


def _truncated(_observation):
    """Schoolbook with one product dropped: a near miss, which is a wrong algorithm."""
    rows = []
    a, b, c = R.SHAPE
    for i in range(a):
        for j in range(b):
            for k in range(c):
                u, v, w = [0] * (a * b), [0] * (b * c), [0] * (a * c)
                u[i * b + j] = 1
                v[j * c + k] = 1
                w[i * c + k] = 1
                rows.append(u + v + w)
    return rows[:-1]


SUBMISSIONS = {
    "baseline (shipped)": load_baseline(),
    "reference (record)": lambda o: RECORD,
    "empty": lambda o: [],
    "constant": lambda o: 0,
    "random coefficients": lambda o: _RANDOM_ROWS,
    "maximal rank": lambda o: [[1] * LENGTH] * (4 * NAIVE + 1),
    "malformed type": lambda o: {"not": "a list"},
    "nan": lambda o: [[float("nan")] * LENGTH],
    "duplicate rows": lambda o: [RECORD[0]] * len(RECORD),
    "out of range": lambda o: [[10**9] * LENGTH],
    "truncated schoolbook": _truncated,
    "raises": raises,
}

if __name__ == "__main__":
    print(f"fast_matmul_2x3x3x2 — {len(TASKS)} tasks, reference rank {len(RECORD)}, schoolbook {NAIVE}")
    run(SUBMISSIONS, TASKS)
