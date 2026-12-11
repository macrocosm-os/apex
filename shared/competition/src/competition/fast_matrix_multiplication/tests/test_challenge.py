"""Tests for the fast matrix multiplication competition.

Runs under pytest, and also standalone
(`python -m competition.fast_matrix_multiplication.tests.test_challenge`) so the
competition's Docker image can execute it without pytest installed.
"""

from __future__ import annotations

import numpy as np

from ...openkit.rng import instance_seed
from ..challenge import (
    MAX_COEFF,
    FastMatrixMultiplication,
    matmul_tensor,
    stronger_solver,
)

CHALLENGE = FastMatrixMultiplication()
TRACK = CHALLENGE.tracks[0]
SEED = instance_seed(4242, TRACK.name, 0)


def _instance(track=TRACK):
    return CHALLENGE.generate_instance(instance_seed(4242, track.name, 0), track)


def test_instance_is_deterministic():
    first, second = _instance(), _instance()
    assert np.array_equal(first.tensor, second.tensor)
    assert (first.a, first.b, first.c) == (second.a, second.b, second.c)


def test_tracks_are_distinct():
    shapes = {(t.params["a"], t.params["b"], t.params["c"]) for t in CHALLENGE.tracks}
    assert len(shapes) == len(CHALLENGE.tracks) == 3


def test_tensor_encodes_matrix_multiplication():
    """The tensor is right iff contracting it with A and B gives A @ B, for any A, B."""
    for a, b, c in ((2, 2, 2), (3, 3, 3), (2, 3, 2)):
        tensor = matmul_tensor(a, b, c)
        rng = np.random.default_rng(11)
        A = rng.integers(-9, 9, size=(a, b))
        B = rng.integers(-9, 9, size=(b, c))
        got = np.einsum("pqs,p,q->s", tensor, A.reshape(-1), B.reshape(-1))
        assert np.array_equal(got.reshape(a, c), A @ B)


def test_baseline_is_schoolbook_and_feasible():
    for track in CHALLENGE.tracks:
        instance = _instance(track)
        base = CHALLENGE.baseline(instance)
        assert CHALLENGE.verify(instance, base).feasible
        assert CHALLENGE.score(instance, base) == float(instance.naive_rank)


def test_stronger_solver_beats_schoolbook_on_every_track():
    expected = {"2x2x2": 7.0, "3x3x3": 23.0, "2x3-by-3x2": 11.0}
    for track in CHALLENGE.tracks:
        instance = _instance(track)
        strong = stronger_solver(instance)
        verdict = CHALLENGE.verify(instance, strong)
        assert verdict.feasible, verdict.reason
        assert CHALLENGE.score(instance, strong) == expected[track.name]
        assert CHALLENGE.score(instance, strong) < instance.naive_rank


def test_reordering_terms_does_not_change_feasibility_or_score():
    """Rank-1 terms commute, so a shuffled submission is the same algorithm."""
    instance = _instance()
    strong = stronger_solver(instance)
    shuffled = strong[::-1].copy()
    assert CHALLENGE.verify(instance, shuffled).feasible
    assert CHALLENGE.score(instance, shuffled) == CHALLENGE.score(instance, strong)


def test_a_near_miss_is_rejected_rather_than_scored():
    """One wrong entry is a wrong algorithm, not a worse one. No tolerance anywhere."""
    instance = _instance()
    broken = stronger_solver(instance).copy()
    broken[0, 0] += 1
    verdict = CHALLENGE.verify(instance, broken)
    assert not verdict.feasible
    assert "tensor" in verdict.reason


def test_float_factors_that_are_not_integral_are_rejected():
    instance = _instance()
    nearly = stronger_solver(instance).astype(np.float64)
    nearly[0, 0] += 1e-9
    assert not CHALLENGE.verify(instance, nearly).feasible
    # The same array without the perturbation is accepted: integral floats are fine.
    assert CHALLENGE.verify(instance, stronger_solver(instance).astype(np.float64)).feasible


def test_verifier_rejects_malformed_input_without_raising():
    instance = _instance()
    width = instance.factor_length
    hostile = [
        None,
        "not a solution",
        0,
        [],
        {"not": "a solution"},
        (i for i in range(10)),
        [[1, 2], [3], [4, 5, 6]],
        np.zeros((3, 3, 3)),
        np.array(5),
        np.full((4, width), np.nan),
        np.full((4, width), np.inf),
        np.zeros((4, width + 1), dtype=np.int64),
        np.zeros((0, width), dtype=np.int64),
        np.ones((4, width), dtype="timedelta64[s]"),
        np.ones((4, width), dtype="datetime64[D]"),
        np.ones((4, width), dtype=np.complex128),
        np.full((4, width), np.iinfo(np.uint64).max, dtype=np.uint64),
        np.full((4, width), MAX_COEFF + 1, dtype=np.int64),
        np.zeros((10_000, width), dtype=np.int64),
        np.array([[object()] * width], dtype=object),
    ]
    for payload in hostile:
        verdict = CHALLENGE.verify(instance, payload)
        assert not verdict.feasible, payload


def test_zero_decomposition_is_rejected():
    instance = _instance()
    assert not CHALLENGE.verify(instance, np.zeros((7, instance.factor_length), dtype=np.int64)).feasible


def _run() -> None:
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("all tests passed")


if __name__ == "__main__":
    _run()
