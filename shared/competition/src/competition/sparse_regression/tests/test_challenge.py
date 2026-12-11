"""Tests for the sparse regression competition.

Runs under pytest, and also standalone
(`python -m competition.sparse_regression.tests.test_challenge`) so the competition's
Docker image can execute it without pytest installed.
"""

from __future__ import annotations

import numpy as np

from ...openkit.rng import instance_seed
from ..challenge import SparseRegression, stronger_solver

CHALLENGE = SparseRegression()
TRACK = CHALLENGE.tracks[0]
SEED = instance_seed(4242, TRACK.name, 0)


def _instance():
    return CHALLENGE.generate_instance(SEED, TRACK)


def test_instance_is_deterministic():
    first, second = _instance(), _instance()
    assert np.array_equal(first.X, second.X)
    assert np.array_equal(first.y, second.y)
    assert np.array_equal(first.X_holdout, second.X_holdout)
    assert np.array_equal(first.y_holdout, second.y_holdout)
    assert first.support == second.support


def test_holdout_is_a_separate_split():
    instance = _instance()
    assert instance.X_holdout.shape[0] != instance.X.shape[0]
    assert instance.X_holdout.shape[1] == instance.X.shape[1]
    # No training row may reappear in the scoring split, or the score would be partly
    # in-sample and the whole competition would reward overfitting.
    train_rows = {row.tobytes() for row in instance.X}
    assert not any(row.tobytes() in train_rows for row in instance.X_holdout)


def test_tracks_are_distinct():
    tracks = CHALLENGE.tracks
    assert len({t.name for t in tracks}) == len(tracks) == 3
    assert len({(t.params["p"], t.params["n_train"], t.params["k"]) for t in tracks}) == 3
    assert len({t.params["regime"] for t in tracks}) == 3


def test_baseline_is_feasible_and_within_budget():
    instance = _instance()
    solution = CHALLENGE.baseline(instance)
    assert CHALLENGE.verify(instance, solution).feasible
    assert solution.size <= instance.k
    assert np.isfinite(CHALLENGE.score(instance, solution))


def test_score_is_measured_out_of_sample():
    """A subset chosen to minimise training error must not automatically win.

    This is the property the competition rests on: `score` reads the holdout, so a
    solution tuned on the training split has no guarantee of a good score.
    """
    instance = _instance()
    columns = CHALLENGE.baseline(instance)
    coef, *_ = np.linalg.lstsq(instance.X[:, columns], instance.y, rcond=None)
    train_mse = float(np.mean((instance.y - instance.X[:, columns] @ coef) ** 2))
    holdout_mse = CHALLENGE.score(instance, columns)
    assert holdout_mse != train_mse


def test_mask_form_matches_index_form():
    instance = _instance()
    columns = CHALLENGE.baseline(instance)
    mask = np.zeros(instance.p, dtype=np.int64)
    mask[columns] = 1
    assert CHALLENGE.verify(instance, mask).feasible
    assert CHALLENGE.score(instance, mask) == CHALLENGE.score(instance, columns)


def test_over_budget_is_rejected():
    instance = _instance()
    too_many = np.arange(instance.k + 1, dtype=np.int64)
    verdict = CHALLENGE.verify(instance, too_many)
    assert not verdict.feasible
    assert "over budget" in verdict.reason


def test_empty_selection_is_legal_but_worthless():
    instance = _instance()
    assert CHALLENGE.verify(instance, []).feasible
    assert CHALLENGE.score(instance, []) > CHALLENGE.score(instance, CHALLENGE.baseline(instance))


def test_stronger_solver_beats_baseline_on_average():
    track = CHALLENGE.tracks[0]
    gains = []
    for nonce in range(3):
        instance = CHALLENGE.generate_instance(instance_seed(99, track.name, nonce), track)
        base = CHALLENGE.score(instance, CHALLENGE.baseline(instance))
        strong_solution = stronger_solver(instance)
        assert CHALLENGE.verify(instance, strong_solution).feasible
        gains.append((base - CHALLENGE.score(instance, strong_solution)) / base)
    assert sum(gains) / len(gains) > 0.0


def test_verify_rejects_hostile_input_without_raising():
    instance = _instance()
    hostile = [
        None,
        0,
        1.5,
        True,
        "not a solution",
        b"bytes",
        {"not": "a solution"},
        {1, 2, 3},
        np.array([np.nan, np.nan]),
        np.array([np.inf, 1.0]),
        np.zeros((3, 3, 3)),
        [-1, -2, -3],
        [0, 0, 1],
        [0.5, 1.5],
        list(range(10_000)),
        np.array([1 + 2j, 3 + 4j]),
        [[1, 2], [3]],
    ]
    for payload in hostile:
        verdict = CHALLENGE.verify(instance, payload)
        assert not verdict.feasible, payload
        assert verdict.reason


def _run_all() -> int:
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"ok   {name}")
            except AssertionError as exc:
                failures += 1
                print(f"FAIL {name}: {exc}")
    return failures


if __name__ == "__main__":
    raise SystemExit(_run_all())
