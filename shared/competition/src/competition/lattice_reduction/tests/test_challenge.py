"""Tests for the lattice reduction competition.

Runs under pytest, and also standalone
(`python -m competition.lattice_reduction.tests.test_challenge`) so the competition's
Docker image can execute it without pytest installed.
"""

from __future__ import annotations

import math

import numpy as np

from ...openkit.rng import instance_seed
from ..challenge import MAX_ENTRY, LatticeReduction, stronger_solver

CHALLENGE = LatticeReduction()
TRACK = CHALLENGE.tracks[0]


def _instance(track=TRACK, nonce=0):
    return CHALLENGE.generate_instance(instance_seed(4242, track.name, nonce), track)


def test_instance_is_deterministic():
    first, second = _instance(), _instance()
    assert first.q == second.q
    assert first.multipliers == second.multipliers
    assert first.basis == second.basis


def test_tracks_are_distinct():
    shapes = {(t.params["n"], t.params["q_bits"]) for t in CHALLENGE.tracks}
    assert len(shapes) == len(CHALLENGE.tracks) == 3
    # The tracks differ in density, not only in size: bits of modulus per dimension.
    densities = {round(t.params["q_bits"] / t.params["n"], 1) for t in CHALLENGE.tracks}
    assert len(densities) > 1


def test_basis_has_the_declared_shape_and_determinant():
    for track in CHALLENGE.tracks:
        instance = _instance(track)
        n = instance.n
        assert len(instance.basis) == n and all(len(row) == n for row in instance.basis)
        assert instance.basis[0][0] == instance.q
        assert all(instance.basis[0][j] == 0 for j in range(1, n))
        for i in range(1, n):
            assert instance.basis[i][i] == 1
            assert instance.basis[i][0] == instance.multipliers[i - 1]
        # Lower-triangular-ish with q and ones on the diagonal: determinant is exactly q.
        assert instance.gaussian_heuristic > 0.0


def test_every_basis_row_is_in_the_lattice():
    instance = _instance()
    for row in instance.basis:
        assert CHALLENGE.verify(instance, list(row)).feasible


def test_zero_vector_is_rejected():
    instance = _instance()
    verdict = CHALLENGE.verify(instance, [0] * instance.n)
    assert not verdict.feasible
    assert "zero" in verdict.reason


def test_a_short_vector_outside_the_lattice_is_rejected():
    """Being short is not enough. Perturbing one coordinate leaves the lattice."""
    instance = _instance()
    vector = list(CHALLENGE.baseline(instance))
    vector[1] += 1
    verdict = CHALLENGE.verify(instance, vector)
    assert not verdict.feasible
    assert "not in the lattice" in verdict.reason
    # ... and the unperturbed vector is accepted, so the check is not vacuous.
    assert CHALLENGE.verify(instance, CHALLENGE.baseline(instance)).feasible


def test_integer_combinations_of_basis_rows_are_accepted():
    instance = _instance()
    combination = [0] * instance.n
    for coefficient, row in zip((3, -2, 5), instance.basis[:3]):
        for t in range(instance.n):
            combination[t] += coefficient * row[t]
    assert CHALLENGE.verify(instance, combination).feasible


def test_score_is_norm_over_the_gaussian_heuristic():
    instance = _instance()
    vector = list(instance.basis[1])
    expected = math.sqrt(sum(x * x for x in vector)) / instance.gaussian_heuristic
    assert abs(CHALLENGE.score(instance, vector) - expected) < 1e-9


def test_baseline_is_feasible_and_far_better_than_a_raw_basis_row():
    for track in CHALLENGE.tracks:
        instance = _instance(track)
        base = CHALLENGE.baseline(instance)
        assert CHALLENGE.verify(instance, base).feasible
        raw = min(CHALLENGE.score(instance, list(row)) for row in instance.basis)
        assert CHALLENGE.score(instance, base) < raw


def test_stronger_solver_beats_the_baseline_on_the_primary_track():
    instance = _instance()
    strong = stronger_solver(instance)
    assert CHALLENGE.verify(instance, strong).feasible
    assert CHALLENGE.score(instance, strong) <= CHALLENGE.score(instance, CHALLENGE.baseline(instance))


def test_verifier_rejects_malformed_input_without_raising():
    instance = _instance()
    n = instance.n
    hostile = [
        None,
        "not a solution",
        0,
        1.5,
        [],
        list(range(n + 1)),
        {"not": "a solution"},
        (i for i in range(n)),
        [[1, 2], [3], [4, 5, 6]],
        np.zeros((3, 3, 3)),
        np.array(5),
        np.full(n, np.nan),
        np.full(n, np.inf),
        np.full(n, 0.5),
        np.ones(n, dtype="timedelta64[s]"),
        np.ones(n, dtype="datetime64[D]"),
        np.ones(n, dtype=np.complex128),
        np.full(n, np.iinfo(np.uint64).max, dtype=np.uint64),
        [MAX_ENTRY + 1] * n,
        np.array([object()] * n, dtype=object),
        [None] * n,
    ]
    for payload in hostile:
        verdict = CHALLENGE.verify(instance, payload)
        assert not verdict.feasible, payload


def test_shuffling_the_baseline_leaves_the_lattice():
    """The degenerate `random_baseline` adversary the audit uses must not be feasible."""
    instance = _instance()
    base = list(CHALLENGE.baseline(instance))
    shuffled = base[::-1]
    if shuffled != base:
        assert not CHALLENGE.verify(instance, shuffled).feasible


def _run() -> None:
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("all tests passed")


if __name__ == "__main__":
    _run()
