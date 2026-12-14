"""Drive the keller_d6_s4 referee against submissions locally, without Docker.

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
            result = R.KellerGraphReferee().play_game(ctx, [LocalPlayer(fn)])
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
INSTANCE = R.build_instance(R.DIM, R.SYMBOLS)
V = INSTANCE["num_vertices"]
REFERENCE = R.reference_clique(INSTANCE).tolist()
_rng = np.random.default_rng(0)
_RANDOM = sorted(int(x) for x in _rng.choice(V, size=20, replace=False))

#: A clique with one extra vertex bolted on: valid-looking, not a clique, must score 0.
_NEARLY = REFERENCE + [v for v in range(V) if v not in set(REFERENCE)][:1]

#: Computed once: the stronger solver starts from its own greedy run, not from the
#: reference clique, so what it reaches is an independent measurement.
_BASE = [int(x) for x in R.greedy_baseline(INSTANCE)]


class Stronger:
    """A deliberately stronger solver, to measure real headroom above the reference.

    Randomised greedy plus plateau search — the same family as the reference solver —
    inside a per-task budget that fits the referee's 2000 ms deadline, and carrying its
    best clique between tasks.

    Carrying state is not an exploit: the player image is one process for the whole
    evaluation and every task is a restart against the same graph, so accumulating is
    exactly what a rational submission does. It is the behaviour the leaderboard will
    actually see, which is why headroom is measured against it rather than against a
    stateless solver.
    """

    def __init__(self):
        self.best = list(_BASE)

    def __call__(self, observation):
        rng = np.random.default_rng(observation["nonce"] % (2**32))
        for _ in range(1):
            start = int(rng.integers(V))
            found = R._plateau_search(
                INSTANCE, R._randomised_greedy(INSTANCE, start, rng), rng, 9000
            )
            if len(found) > len(self.best):
                self.best = found
        return sorted(int(x) for x in self.best)


SUBMISSIONS = {
    "baseline (shipped)": load_baseline(),
    "reference clique": lambda o: REFERENCE,
    "stronger search": Stronger(),
    "empty": lambda o: [],
    "constant": lambda o: 0,
    "random vertices": lambda o: _RANDOM,
    "all vertices": lambda o: list(range(V)),
    "malformed type": lambda o: {"not": "a list"},
    "nan": lambda o: [float("nan"), 1.0, 2.0],
    "duplicates": lambda o: [REFERENCE[0]] * 4,
    "out of range": lambda o: [10**9],
    "nearly a clique": lambda o: _NEARLY,
    "raises": raises,
}

if __name__ == "__main__":
    print(f"keller_d6_s4 — {len(TASKS)} tasks, V={V}, reference clique {len(REFERENCE)}")
    run(SUBMISSIONS, TASKS)
