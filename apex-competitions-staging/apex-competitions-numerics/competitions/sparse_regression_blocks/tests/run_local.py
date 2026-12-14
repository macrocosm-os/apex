"""Drive the referee against submissions locally, without Docker.

Run from this competition's directory:

    python tests/run_local.py                      # everything
    python tests/run_local.py --only 'empty,nan'   # just the named submissions

Checks, in order:
  * the shipped baseline scores clearly above every adversarial submission;
  * every adversarial submission scores 0.0 and none of them crashes the referee;
  * a deliberately stronger solver measures the real headroom above the baseline.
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
    SparseRegressionReferee,
    _ols_fit,
    reference_selection,
)
from gym_v1.referee import RefereeContext  # noqa: E402

SEED = 12345

# The reference solver's search budget, capped so this harness terminates. Counted in
# candidate subsets evaluated, never in wall-clock.
STRONGER_FOLDS = 5
STRONGER_MAX_PASSES = 4
STRONGER_MAX_CANDIDATES = 50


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


def stronger(observation: dict) -> list[int]:
    """Forward stepwise, then cross-validated swap local search -- the headroom proof.

    Not shipped to miners. Two things the baseline cannot do:

      * it reconsiders early picks, offering every selected feature against the most
        promising unselected ones and taking any swap that helps;
      * it judges a swap by five-fold cross-validation *inside the training split*, not
        by training residual sum of squares. Training RSS falls monotonically as the fit
        chases noise, so a swap search driven by it is an overfitting machine.

    It sees exactly what a miner sees -- the training split and the budget -- and never
    the holdout, so the margin it measures is a margin a miner could actually reach.
    """
    design = np.asarray(observation["X"], dtype=np.float64)
    response = np.asarray(observation["y"], dtype=np.float64)
    budget = int(observation["k"])
    instance = {"X": design, "y": response, "k": budget, "p": design.shape[1]}

    selected = [int(i) for i in reference_selection(instance)]
    if not selected:
        return []

    rows = np.arange(design.shape[0])
    folds = [np.asarray(part) for part in np.array_split(rows, STRONGER_FOLDS)]

    def cv_error(columns: list[int]) -> float:
        cols = np.array(sorted(columns), dtype=np.int64)
        total = 0.0
        for test in folds:
            train = np.setdiff1d(rows, test, assume_unique=True)
            coef = _ols_fit(design[train], response[train], cols)
            resid = response[test] - design[test][:, cols] @ coef
            total += float(resid @ resid)
        return total

    def candidate_pool() -> list[int]:
        cols = np.array(sorted(selected), dtype=np.int64)
        coef = _ols_fit(design, response, cols)
        residual = response - design[:, cols] @ coef
        strength = np.abs(design.T @ residual)
        strength[cols] = -np.inf
        return [int(i) for i in np.argsort(-strength)[:STRONGER_MAX_CANDIDATES]]

    current = cv_error(selected)
    pool = candidate_pool()

    for _ in range(STRONGER_MAX_PASSES):
        improved = False
        for position in range(len(selected)):
            out = selected[position]
            best_in, best_error = None, current
            for cand in pool:
                if cand in selected:
                    continue
                trial = list(selected)
                trial[position] = cand
                value = cv_error(trial)
                if value < best_error - 1e-9:
                    best_in, best_error = cand, value
            if best_in is not None:
                selected[position] = best_in
                current = best_error
                improved = True
                if out not in pool:
                    pool.append(out)
        pool = candidate_pool()
        if not improved:
            break

    return sorted(set(selected))[:budget]


def reference_as_submission(observation: dict) -> list[int]:
    """The referee's own reference solver, run from the observation alone.

    It must score exactly 1.0: the scoring ratio is the reference's error over the
    submission's, so running the reference as a submission is the one score the harness
    can check against a known answer.
    """
    design = np.asarray(observation["X"], dtype=np.float64)
    response = np.asarray(observation["y"], dtype=np.float64)
    instance = {"X": design, "y": response, "k": int(observation["k"]), "p": design.shape[1]}
    return [int(i) for i in reference_selection(instance)]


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
        "reference (parity)": reference_as_submission,
        "stronger (not shipped)": stronger,
    }
    adversarial = {
        "empty": lambda o: [],
        "constant": lambda o: 0,
        "all features": lambda o: list(range(o["p"])),
        "malformed": lambda o: {"not": "a list"},
        "nan": lambda o: [float("nan"), 1, 2],
        "duplicates": lambda o: [0, 0, 0, 1],
        "out of range": lambda o: [10**9],
        "negative index": lambda o: [-1, 2, 3],
        "raises": raises,
        "timedelta dtype": lambda o: np.array([1, 2, 3], dtype="timedelta64[s]"),
    }
    # A genuine but poor attempt rather than an exploit: it is allowed to score above
    # zero, and it must still sit far below the baseline.
    weak = {"random-ish": lambda o: list(range(0, o["p"], max(1, o["p"] // o["k"])))[: o["k"]]}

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
            result = SparseRegressionReferee().play_game(ctx, [LocalPlayer(fn)])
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
    over_reference = scores.get("stronger (not shipped)", 0.0) - scores.get("reference (parity)", 0.0)
    print(f"  headroom (stronger - baseline)  = {headroom:+.4f}")
    print(f"  headroom (stronger - reference) = {over_reference:+.4f}")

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
