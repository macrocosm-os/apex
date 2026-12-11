"""Tests for the CUR decomposition competition.

Runs under pytest, and also standalone (`python -m competition.cur_decomposition.tests.test_challenge`)
so the competition's Docker image can execute it without pytest installed.
"""

from __future__ import annotations

import numpy as np

from ...openkit.rng import instance_seed
from ..challenge import CURDecomposition, stronger_solver

CHALLENGE = CURDecomposition()
TRACK = CHALLENGE.tracks[0]
SEED = instance_seed(4242, TRACK.name, 0)


def _instance():
    return CHALLENGE.generate_instance(SEED, TRACK)


def test_instance_is_deterministic():
    first, second = _instance(), _instance()
    assert np.array_equal(first.matrix, second.matrix)
    assert first.k == second.k
    assert first.frobenius == second.frobenius


def test_tracks_are_distinct():
    names = [t.name for t in CHALLENGE.tracks]
    assert len(names) == len(set(names)) == 3
    shapes = {(t.params["m"], t.params["n"], t.params["k"]) for t in CHALLENGE.tracks}
    assert len(shapes) == 3


def test_baseline_is_feasible_and_scores_sensibly():
    instance = _instance()
    solution = CHALLENGE.baseline(instance)
    assert CHALLENGE.verify(instance, solution).feasible
    error = CHALLENGE.score(instance, solution)
    assert 0.0 <= error <= 1.0 + 1e-9


def test_full_budget_beats_a_single_pick():
    instance = _instance()
    one = {"columns": [0], "rows": [0]}
    many = CHALLENGE.baseline(instance)
    assert CHALLENGE.score(instance, many) < CHALLENGE.score(instance, one)


def test_tuple_form_matches_dict_form():
    instance = _instance()
    base = CHALLENGE.baseline(instance)
    pair = (base["columns"], base["rows"])
    assert CHALLENGE.verify(instance, pair).feasible
    assert CHALLENGE.score(instance, pair) == CHALLENGE.score(instance, base)


def test_stronger_solver_beats_baseline():
    instance = _instance()
    strong = stronger_solver(instance)
    assert CHALLENGE.verify(instance, strong).feasible
    assert CHALLENGE.score(instance, strong) < CHALLENGE.score(instance, CHALLENGE.baseline(instance))


def test_verify_rejects_hostile_input_without_raising():
    instance = _instance()
    hostile = [
        None,
        0,
        "not a solution",
        b"bytes",
        {"not": "a solution"},
        {"columns": [0], "rows": None},
        np.array([np.nan, np.nan]),
        np.zeros((3, 3, 3)),
        [-1, -2, -3],
        list(range(10_000)),
        [],
        {"columns": [0.5], "rows": [0]},
        {"columns": [0, 0], "rows": [1]},
        {"columns": [instance.n], "rows": [0]},
        {"columns": [0], "rows": [instance.m]},
        {"columns": list(range(instance.k + 1)), "rows": [0]},
        {"columns": np.array([1 + 2j]), "rows": [0]},
        {"columns": np.array([np.inf]), "rows": [0]},
        {"columns": [[0, 1], [2, 3]], "rows": [0]},
        ([0], [0], [0]),
    ]
    for payload in hostile:
        verdict = CHALLENGE.verify(instance, payload)
        assert not verdict.feasible, f"wrongly accepted: {payload!r}"
        assert verdict.reason


def test_verify_accepts_under_budget_selection():
    instance = _instance()
    assert CHALLENGE.verify(instance, {"columns": [0, 1], "rows": [2]}).feasible


def test_describe_instance_is_json_safe():
    described = CHALLENGE.describe_instance(_instance())
    assert set(described) == {"m", "n", "k"}
    assert all(isinstance(v, int) for v in described.values())


def _main() -> int:
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except AssertionError as exc:
                failures += 1
                print(f"FAIL {name}: {exc}")
    print("ok" if not failures else f"{failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_main())
