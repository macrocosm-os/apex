"""Tests for the discrete logarithm search competition.

Runs under pytest, and also standalone
(`python -m competition.discrete_log_search.tests.test_challenge`) so the competition's
Docker image can execute it without pytest installed.
"""

from __future__ import annotations

import numpy as np

from ...openkit.rng import instance_seed
from ..challenge import (
    DiscreteLogSearch,
    OracleBudgetExceeded,
    stronger_solver,
)

CHALLENGE = DiscreteLogSearch()
TRACK = CHALLENGE.tracks[0]
SEED = instance_seed(4242, TRACK.name, 0)


def _instance():
    return CHALLENGE.generate_instance(SEED, TRACK)


def test_instance_is_deterministic():
    first, second = _instance(), _instance()
    assert first.order == second.order
    assert first.order_factors == second.order_factors
    assert first.oracle == second.oracle


def test_group_is_well_formed():
    instance = _instance()
    product = 1
    for factor in instance.order_factors:
        product *= factor
    assert product == instance.order
    # g must have order exactly `order`, or the walk searches the wrong space.
    oracle = instance.oracle
    assert oracle._verifies(0) is False
    assert pow(oracle._g, instance.order, oracle._p) == 1
    for factor in instance.order_factors:
        assert pow(oracle._g, instance.order // factor, oracle._p) != 1


def test_tracks_are_distinct():
    tracks = CHALLENGE.tracks
    assert len({t.name for t in tracks}) == len(tracks) == 3
    assert len({tuple(t.params["factor_bits"]) for t in tracks}) == 3
    # One track must need the smooth-order decomposition rather than a single walk.
    assert any(len(t.params["factor_bits"]) > 1 for t in tracks)


def test_baseline_solves_and_verifies():
    instance = _instance()
    answer = CHALLENGE.baseline(instance)
    assert CHALLENGE.verify(instance, answer).feasible
    ops = CHALLENGE.score(instance, answer)
    assert 0 < ops <= instance.budget


def test_score_reports_operations_of_the_run_just_finished():
    instance = _instance()
    CHALLENGE.baseline(instance)
    first = CHALLENGE.score(instance, 0)
    # The counter resets on read, so a second read with no work in between is zero.
    assert CHALLENGE.score(instance, 0) == 0.0
    assert first > 0


def test_a_wrong_logarithm_is_infeasible_not_merely_cheap():
    """The cheapest answer must not be a wrong one."""
    instance = _instance()
    truth = CHALLENGE.baseline(instance)
    CHALLENGE.score(instance, truth)
    wrong = (int(truth) + 1) % instance.order
    verdict = CHALLENGE.verify(instance, wrong)
    assert not verdict.feasible
    assert "does not verify" in verdict.reason


def test_budget_is_enforced():
    instance = _instance()
    oracle = instance.oracle
    element = oracle.generator()
    try:
        for _ in range(instance.budget + 10):
            element = oracle.mul(element, oracle.target())
    except OracleBudgetExceeded:
        return
    raise AssertionError("oracle let a solver run past its budget")


def test_power_is_charged_like_square_and_multiply():
    instance = _instance()
    oracle = instance.oracle
    oracle._take_ops()
    oracle.power(oracle.generator(), 2**10)
    charged = oracle._take_ops()
    assert 10 <= charged <= 24


def test_stronger_solver_beats_baseline_on_average():
    track = CHALLENGE.tracks[0]
    gains = []
    for nonce in range(3):
        instance = CHALLENGE.generate_instance(instance_seed(99, track.name, nonce), track)
        CHALLENGE.baseline(instance)
        base_ops = CHALLENGE.score(instance, 0)
        answer = stronger_solver(instance)
        strong_ops = CHALLENGE.score(instance, 0)
        assert CHALLENGE.verify(instance, answer).feasible
        gains.append((base_ops - strong_ops) / base_ops)
    assert sum(gains) / len(gains) > 0.05


def test_verify_rejects_hostile_input_without_raising():
    instance = _instance()
    hostile = [
        None,
        True,
        "not a solution",
        b"bytes",
        {"not": "a solution"},
        {1, 2, 3},
        [1, 2, 3],
        (1, 2),
        np.array([np.nan, np.nan]),
        np.zeros((3, 3, 3)),
        np.float64("nan"),
        np.float64("inf"),
        1.5,
        -1,
        instance.order,
        instance.order + 10**9,
        list(range(10_000)),
    ]
    for payload in hostile:
        verdict = CHALLENGE.verify(instance, payload)
        assert not verdict.feasible, payload
        assert verdict.reason


def test_smooth_track_needs_the_decomposition():
    """A generic walk over the whole smooth group cannot fit in the budget."""
    track = CHALLENGE.track_by_name("smooth-n48")
    instance = CHALLENGE.generate_instance(instance_seed(7, track.name, 0), track)
    naive_ops = 3 * int(instance.order**0.5)
    assert naive_ops > instance.budget
    answer = CHALLENGE.baseline(instance)
    assert CHALLENGE.verify(instance, answer).feasible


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
