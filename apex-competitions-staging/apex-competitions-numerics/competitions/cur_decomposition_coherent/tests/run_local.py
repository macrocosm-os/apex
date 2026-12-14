"""Drive the referee against submissions locally, without Docker.

Run from this competition's directory:

    python tests/run_local.py                      # everything
    python tests/run_local.py --only 'empty,nan'   # just the named submissions

Checks, in order:
  * the shipped baseline scores clearly above every adversarial submission;
  * every adversarial submission scores 0.0 and none of them crashes the referee;
  * a deliberately stronger solver measures the real headroom above the baseline.

`scipy` is needed only by the stronger solver, which is a test artefact and is never
shipped in either image.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time

import numpy as np
from scipy.linalg import qr

sys.path.insert(0, "referee")
sys.path.insert(0, os.path.join("..", "..", "_shared"))

from referee import CURDecompositionReferee, relative_error  # noqa: E402
from gym_v1.referee import RefereeContext  # noqa: E402

SEED = 12345

#: Hard ceiling on the swap trials the stronger solver may spend on one instance,
#: carried over from the legacy implementation unchanged. Each trial costs a pair of QRs
#: over the whole matrix, so an unbudgeted sweep is quadratic in k times the pool size
#: and the heavy-tail track alone ran for half a minute an instance. Over 200 tasks that
#: is the difference between a harness that returns and one that looks hung -- and, if
#: this solver were ever moved onto the scoring path, between a referee that finishes
#: inside its timeout and one that does not.
MAX_SWAP_EVALUATIONS = 1200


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


def stronger(observation: dict) -> dict:
    """Pivoted-QR selection, then budgeted greedy swap refinement on both axes.

    Not shipped to miners. Rank-revealing QR picks columns that are mutually
    well-conditioned rather than individually energetic, which is precisely the weakness
    of both norm and leverage scoring; the swap pass then buys back the interaction
    between the two axes, which neither rule sees on its own.
    """
    matrix = np.asarray(observation["matrix"], dtype=np.float64)
    k = int(observation["k"])
    instance = {
        "matrix": matrix,
        "k": k,
        "m": matrix.shape[0],
        "n": matrix.shape[1],
        "frobenius": float(np.linalg.norm(matrix, "fro")),
    }

    _, _, column_pivots = qr(matrix, mode="economic", pivoting=True)
    _, _, row_pivots = qr(matrix.T, mode="economic", pivoting=True)
    columns = [int(i) for i in column_pivots[:k]]
    rows = [int(i) for i in row_pivots[:k]]

    evaluations = 0

    def value(cols: list[int], rws: list[int]) -> float:
        nonlocal evaluations
        evaluations += 1
        return relative_error(
            instance,
            np.array(sorted(cols), dtype=np.int64),
            np.array(sorted(rws), dtype=np.int64),
        )

    best = value(columns, rows)

    # Candidate pool kept to the next few pivots: a full sweep over every column is
    # quadratic in n and buys little, since the pivot order already ranks them. The pool
    # shrinks as k grows so the per-pass cost stays roughly flat across competitions.
    pool_depth = max(1, min(3 * k, MAX_SWAP_EVALUATIONS // max(1, 4 * k)))
    column_pool = [int(i) for i in column_pivots[k : min(len(column_pivots), k + pool_depth)]]
    row_pool = [int(i) for i in row_pivots[k : min(len(row_pivots), k + pool_depth)]]

    for _ in range(2):
        improved = False
        for position in range(k):
            if evaluations >= MAX_SWAP_EVALUATIONS:
                break
            for candidate in column_pool:
                if candidate in columns or evaluations >= MAX_SWAP_EVALUATIONS:
                    continue
                trial = list(columns)
                trial[position] = candidate
                score = value(trial, rows)
                if score < best - 1e-12:
                    best, columns = score, trial
                    improved = True
        for position in range(k):
            if evaluations >= MAX_SWAP_EVALUATIONS:
                break
            for candidate in row_pool:
                if candidate in rows or evaluations >= MAX_SWAP_EVALUATIONS:
                    continue
                trial = list(rows)
                trial[position] = candidate
                score = value(columns, trial)
                if score < best - 1e-12:
                    best, rows = score, trial
                    improved = True
        if not improved or evaluations >= MAX_SWAP_EVALUATIONS:
            break

    return {"columns": sorted(columns), "rows": sorted(rows)}


def raises(_observation):
    raise ValueError("boom")


def main() -> int:
    tasks = json.load(open("fixtures/input.json"))["tasks"]
    ctx = RefereeContext(
        match_id="local", seed=SEED, config={"tasks": tasks}, player_urls=[], num_players=1
    )
    baseline = load("player/submission.py")

    honest = {
        "baseline (shipped)": baseline,
        "stronger (not shipped)": stronger,
    }
    adversarial = {
        "empty": lambda o: {"columns": [], "rows": []},
        "constant": lambda o: 0,
        "all columns": lambda o: {"columns": list(range(o["n"])), "rows": list(range(o["m"]))},
        "malformed": lambda o: {"not": "a selection"},
        "nan": lambda o: {"columns": [float("nan"), 1], "rows": [0, 1]},
        "duplicates": lambda o: {"columns": [0, 0, 1], "rows": [0, 1, 2]},
        "out of range": lambda o: {"columns": [10**9], "rows": [0]},
        "negative index": lambda o: {"columns": [-1, 2], "rows": [0, 1]},
        "one axis only": lambda o: {"columns": [0, 1, 2]},
        "raises": raises,
        "timedelta dtype": lambda o: {
            "columns": np.array([0, 1], dtype="timedelta64[s]"),
            "rows": [0, 1],
        },
    }
    # Genuine but poor attempts rather than exploits: they are allowed to score above
    # zero, and they must still sit below the baseline.
    weak = {
        "first k": lambda o: {"columns": list(range(o["k"])), "rows": list(range(o["k"]))},
        "evenly spaced": lambda o: {
            "columns": list(range(0, o["n"], max(1, o["n"] // o["k"])))[: o["k"]],
            "rows": list(range(0, o["m"], max(1, o["m"] // o["k"])))[: o["k"]],
        },
    }

    everything = {**honest, **weak, **adversarial}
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
            result = CURDecompositionReferee().play_game(ctx, [LocalPlayer(fn)])
            scores[name] = result.raw_scores[0]
            print(
                f"  {name:<24} raw_score {result.raw_scores[0]:7.4f}"
                f"   scored {result.metadata['scored']:>3}/{result.metadata['tasks']}"
                f"   {time.time() - started:6.1f}s"
            )
        except Exception as exc:  # noqa: BLE001
            crashed.append(name)
            print(f"  {name:<24} REFEREE CRASHED: {type(exc).__name__}: {exc}")

    print()
    headroom = scores.get("stronger (not shipped)", 0.0) - scores.get("baseline (shipped)", 0.0)
    print(f"  headroom (stronger - baseline) = {headroom:+.4f}")

    failures = [n for n in adversarial if n in scores and scores[n] != 0.0]
    missing = [n for n in adversarial if n not in scores and n not in crashed]
    if missing and "--only" not in sys.argv:
        print(f"  NOTE: not run: {missing}")
    if crashed:
        print(f"  FAIL: referee crashed on {crashed}")
    if failures:
        print(f"  FAIL: adversarial submissions scored above zero: {failures}")
    if missing:
        print(f"  NOTE: not run in this invocation: {missing}")
    if headroom <= 0.0:
        print("  FAIL: no headroom above the baseline")
    ok = not crashed and not failures and not missing and headroom > 0.0
    print("  RESULT:", "pass" if ok else "fail")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
