"""Tests for the maximum satisfiability competition.

Run from `shared/competition/src`:

    python -m pytest competition/maximum_satisfiability/tests/test_challenge.py
"""

from __future__ import annotations

import numpy as np
import pytest

from competition.maximum_satisfiability.baseline import solve
from competition.maximum_satisfiability.challenge import MaximumSatisfiability, stronger_solver
from competition.openkit.rng import instance_seed

CHALLENGE = MaximumSatisfiability()
TRACK = CHALLENGE.tracks[0]
SEED = instance_seed(1234, TRACK.name, 0)


@pytest.fixture(scope="module")
def instance():
    return CHALLENGE.generate_instance(SEED, TRACK)


def test_instance_shape(instance):
    assert instance.clause_vars.shape == (instance.num_clauses, 3)
    assert instance.clause_signs.shape == (instance.num_clauses, 3)
    assert instance.num_clauses == round(TRACK.params["ratio"] * TRACK.params["num_vars"])
    assert instance.clause_vars.min() >= 0
    assert instance.clause_vars.max() < instance.num_vars


def test_clause_variables_are_distinct(instance):
    rows = instance.clause_vars
    assert np.all(rows[:, 0] != rows[:, 1])
    assert np.all(rows[:, 1] != rows[:, 2])
    assert np.all(rows[:, 0] != rows[:, 2])


def test_generation_is_deterministic(instance):
    again = CHALLENGE.generate_instance(SEED, TRACK)
    assert np.array_equal(instance.clause_vars, again.clause_vars)
    assert np.array_equal(instance.clause_signs, again.clause_signs)


def test_different_seeds_give_different_formulas(instance):
    other = CHALLENGE.generate_instance(instance_seed(1234, TRACK.name, 1), TRACK)
    assert not np.array_equal(instance.clause_vars, other.clause_vars)


def test_baseline_is_feasible_and_beats_random(instance):
    assignment = CHALLENGE.baseline(instance)
    assert CHALLENGE.verify(instance, assignment).feasible
    # Score is measured above the 7m/8 random-assignment floor, so a positive score is
    # exactly the claim "better than guessing".
    assert CHALLENGE.score(instance, assignment) > 0.0


def test_shipped_baseline_module_matches_challenge_baseline(instance):
    assert np.array_equal(solve(instance), CHALLENGE.baseline(instance))


def test_stronger_solver_beats_baseline(instance):
    assert CHALLENGE.score(instance, stronger_solver(instance)) > CHALLENGE.score(
        instance, CHALLENGE.baseline(instance)
    )


def test_score_recovers_raw_clause_count(instance):
    assignment = CHALLENGE.baseline(instance)
    raw = CHALLENGE.score(instance, assignment) + CHALLENGE.random_floor(instance)
    satisfied = (assignment[instance.clause_vars] == instance.clause_signs).any(axis=1).sum()
    assert raw == pytest.approx(float(satisfied))
    assert satisfied <= instance.num_clauses


def test_all_true_assignment_is_feasible(instance):
    assignment = np.ones(instance.num_vars, dtype=bool)
    assert CHALLENGE.verify(instance, assignment).feasible


def test_integer_assignment_accepted(instance):
    assignment = CHALLENGE.baseline(instance).astype(np.int64)
    assert CHALLENGE.verify(instance, assignment).feasible
    assert CHALLENGE.score(instance, assignment) == CHALLENGE.score(
        instance, CHALLENGE.baseline(instance)
    )


@pytest.mark.parametrize(
    "payload",
    [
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
    ],
)
def test_verify_rejects_garbage_without_raising(instance, payload):
    verdict = CHALLENGE.verify(instance, payload)
    assert not verdict.feasible
    assert verdict.reason


def test_verify_rejects_wrong_length(instance):
    short = np.zeros(instance.num_vars - 1, dtype=bool)
    assert not CHALLENGE.verify(instance, short).feasible
    long = np.zeros(instance.num_vars + 1, dtype=bool)
    assert not CHALLENGE.verify(instance, long).feasible


def test_verify_rejects_non_binary_values(instance):
    assignment = np.full(instance.num_vars, 2, dtype=np.int64)
    assert not CHALLENGE.verify(instance, assignment).feasible


def test_tracks_are_distinct():
    names = [t.name for t in CHALLENGE.tracks]
    assert len(names) == len(set(names)) == 3
    ratios = {t.params["ratio"] for t in CHALLENGE.tracks}
    assert len(ratios) == 3
