"""Tests for the maximum satisfiability competition.

Runs under pytest from `shared/competition/src`:

    python -m pytest competition/maximum_satisfiability/tests/test_challenge.py

and standalone (`python -m competition.maximum_satisfiability.tests.test_challenge`),
which is what the competition's Docker image runs as its smoke test. Plain functions
and explicit loops rather than fixtures and `parametrize`, so the image does not have
to carry pytest just to prove the competition imports and scores.
"""

from __future__ import annotations

import numpy as np

from competition.maximum_satisfiability.baseline import solve
from competition.maximum_satisfiability.challenge import MaximumSatisfiability, stronger_solver
from competition.openkit.rng import instance_seed

CHALLENGE = MaximumSatisfiability()
TRACK = CHALLENGE.tracks[0]
SEED = instance_seed(1234, TRACK.name, 0)


def _instance(nonce: int = 0):
    return CHALLENGE.generate_instance(instance_seed(1234, TRACK.name, nonce), TRACK)


def test_instance_shape():
    instance = _instance()
    assert instance.clause_vars.shape == (instance.num_clauses, 3)
    assert instance.clause_signs.shape == (instance.num_clauses, 3)
    assert instance.num_clauses == round(TRACK.params["ratio"] * TRACK.params["num_vars"])
    assert instance.clause_vars.min() >= 0
    assert instance.clause_vars.max() < instance.num_vars


def test_clause_variables_are_distinct():
    rows = _instance().clause_vars
    assert np.all(rows[:, 0] != rows[:, 1])
    assert np.all(rows[:, 1] != rows[:, 2])
    assert np.all(rows[:, 0] != rows[:, 2])


def test_generation_is_deterministic():
    first = CHALLENGE.generate_instance(SEED, TRACK)
    second = CHALLENGE.generate_instance(SEED, TRACK)
    assert np.array_equal(first.clause_vars, second.clause_vars)
    assert np.array_equal(first.clause_signs, second.clause_signs)


def test_different_seeds_give_different_formulas():
    assert not np.array_equal(_instance(0).clause_vars, _instance(1).clause_vars)


def test_baseline_is_feasible_and_beats_random():
    instance = _instance()
    assignment = CHALLENGE.baseline(instance)
    assert CHALLENGE.verify(instance, assignment).feasible
    # Score is measured above the 7m/8 random-assignment floor, so a positive score is
    # exactly the claim "better than guessing".
    assert CHALLENGE.score(instance, assignment) > 0.0


def test_shipped_baseline_module_matches_challenge_baseline():
    instance = _instance()
    assert np.array_equal(solve(instance), CHALLENGE.baseline(instance))


def test_stronger_solver_beats_baseline():
    instance = _instance()
    assert CHALLENGE.score(instance, stronger_solver(instance)) > CHALLENGE.score(
        instance, CHALLENGE.baseline(instance)
    )


def test_stronger_solver_is_deterministic():
    """Two runs on one instance must agree, or headroom is a coin flip."""
    instance = _instance()
    assert np.array_equal(stronger_solver(instance), stronger_solver(instance))


def test_score_recovers_raw_clause_count():
    instance = _instance()
    assignment = CHALLENGE.baseline(instance)
    raw = CHALLENGE.score(instance, assignment) + CHALLENGE.random_floor(instance)
    satisfied = (assignment[instance.clause_vars] == instance.clause_signs).any(axis=1).sum()
    assert abs(raw - float(satisfied)) < 1e-6
    assert satisfied <= instance.num_clauses


def test_all_true_assignment_is_feasible():
    instance = _instance()
    assert CHALLENGE.verify(instance, np.ones(instance.num_vars, dtype=bool)).feasible


def test_integer_assignment_accepted():
    instance = _instance()
    assignment = CHALLENGE.baseline(instance).astype(np.int64)
    assert CHALLENGE.verify(instance, assignment).feasible
    assert CHALLENGE.score(instance, assignment) == CHALLENGE.score(
        instance, CHALLENGE.baseline(instance)
    )


def test_verify_rejects_garbage_without_raising():
    instance = _instance()
    hostile = [
        None,
        0,
        1.5,
        True,
        "assignment",
        b"assignment",
        [],
        [0, 1, 0],
        {"x": 1},
        np.zeros((4, 4)),
        np.zeros((2, 2, 2)),
        [np.nan],
        [-1, 2],
        list(range(10_000)),
        [0.5] * TRACK.params["num_vars"],
        np.full(TRACK.params["num_vars"], np.inf),
    ]
    for payload in hostile:
        verdict = CHALLENGE.verify(instance, payload)
        assert not verdict.feasible, f"wrongly accepted: {payload!r}"
        assert verdict.reason


def test_verify_rejects_wrong_length():
    instance = _instance()
    assert not CHALLENGE.verify(instance, np.zeros(instance.num_vars - 1, dtype=bool)).feasible
    assert not CHALLENGE.verify(instance, np.zeros(instance.num_vars + 1, dtype=bool)).feasible


def test_verify_rejects_non_binary_values():
    instance = _instance()
    assignment = np.full(instance.num_vars, 2, dtype=np.int64)
    assert not CHALLENGE.verify(instance, assignment).feasible


def test_tracks_are_distinct():
    names = [t.name for t in CHALLENGE.tracks]
    assert len(names) == len(set(names)) == 3
    ratios = {t.params["ratio"] for t in CHALLENGE.tracks}
    assert len(ratios) == 3


def test_all_tracks_generate_and_score():
    for track in CHALLENGE.tracks:
        instance = CHALLENGE.generate_instance(instance_seed(11, track.name, 0), track)
        assert instance.num_vars == track.params["num_vars"]
        solution = CHALLENGE.baseline(instance)
        assert CHALLENGE.verify(instance, solution).feasible
        assert CHALLENGE.score(instance, solution) > 0.0


def _main() -> None:
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"ok   {name}")
            except AssertionError as exc:
                failures += 1
                print(f"FAIL {name}: {exc}")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    _main()
