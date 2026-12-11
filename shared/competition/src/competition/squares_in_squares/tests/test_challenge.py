"""Tests for the squares-in-squares competition.

Runs under pytest, and also standalone
(`python -m competition.squares_in_squares.tests.test_challenge`) so the competition's
Docker image can execute it without pytest installed.
"""

from __future__ import annotations

import math

import numpy as np

from ...openkit.rng import instance_seed
from ..challenge import (
    OVERLAP_EPS,
    SquaresInSquares,
    bounding_side,
    pairwise_penetration,
    stronger_solver,
)

CHALLENGE = SquaresInSquares()
TRACK = CHALLENGE.tracks[0]
SEED = instance_seed(4242, TRACK.name, 0)


def _instance(track=TRACK):
    return CHALLENGE.generate_instance(instance_seed(4242, track.name, 0), track)


def test_instance_is_deterministic():
    first, second = _instance(), _instance()
    assert first == second
    assert first.num_squares == TRACK.params["num_squares"]


def test_tracks_are_distinct_and_all_of_the_square_plus_one_family():
    names = [t.name for t in CHALLENGE.tracks]
    assert len(names) == len(set(names)) == 3
    for track in CHALLENGE.tracks:
        n = track.params["num_squares"]
        root = int(round(math.sqrt(n - 1)))
        assert root * root + 1 == n, f"{track.name} is not of the form m^2 + 1"


def test_penetration_is_zero_for_squares_that_only_touch():
    touching = np.array([[0.5, 0.5, 0.0], [1.5, 0.5, 0.0]])
    assert abs(float(pairwise_penetration(touching)[0])) < 1e-12
    apart = np.array([[0.5, 0.5, 0.0], [3.0, 0.5, 0.0]])
    assert float(pairwise_penetration(apart)[0]) < 0.0
    overlapping = np.array([[0.5, 0.5, 0.0], [1.0, 0.5, 0.0]])
    assert abs(float(pairwise_penetration(overlapping)[0]) - 0.5) < 1e-12


def test_penetration_sees_a_rotated_overlap_an_axis_aligned_test_would_miss():
    """Two squares whose bounding boxes overlap but which are genuinely disjoint."""
    disjoint = np.array([[0.0, 0.0, 0.0], [1.4, 0.0, math.pi / 4]])
    assert float(pairwise_penetration(disjoint)[0]) < 0.0
    # Nudge them together and the separating-axis test must notice.
    overlapping = np.array([[0.0, 0.0, 0.0], [1.1, 0.0, math.pi / 4]])
    assert float(pairwise_penetration(overlapping)[0]) > 0.0


def test_score_is_the_axis_aligned_bounding_square():
    placements = np.array([[0.5, 0.5, 0.0], [2.5, 0.5, 0.0]])
    assert abs(bounding_side(placements) - 3.0) < 1e-12
    diamond = np.array([[0.0, 0.0, math.pi / 4]])
    assert abs(bounding_side(diamond) - math.sqrt(2.0)) < 1e-12


def test_score_is_invariant_under_translation():
    instance = _instance()
    placements = CHALLENGE.baseline(instance)
    moved = placements.copy()
    moved[:, :2] += 17.25
    assert abs(CHALLENGE.score(instance, placements) - CHALLENGE.score(instance, moved)) < 1e-12


def test_baseline_is_the_grid_and_feasible_on_every_track():
    for track in CHALLENGE.tracks:
        instance = _instance(track)
        placements = CHALLENGE.baseline(instance)
        assert placements.shape == (instance.n, 3)
        assert CHALLENGE.verify(instance, placements).feasible
        side = math.ceil(math.sqrt(instance.n))
        assert abs(CHALLENGE.score(instance, placements) - side) < 1e-12


def test_reference_construction_beats_the_baseline_on_every_track():
    for track in CHALLENGE.tracks:
        instance = _instance(track)
        reference = stronger_solver(instance)
        assert CHALLENGE.verify(instance, reference).feasible
        gap = CHALLENGE.score(instance, CHALLENGE.baseline(instance)) - CHALLENGE.score(
            instance, reference
        )
        assert gap > 0.0
        # m + 1/sqrt(2) rather than m + 1.
        m = int(round(math.sqrt(instance.n - 1)))
        assert abs(CHALLENGE.score(instance, reference) - (m + 1 / math.sqrt(2))) < 1e-9


def test_overlap_is_rejected_but_a_touching_packing_is_not():
    instance = _instance()
    reference = stronger_solver(instance)
    assert CHALLENGE.verify(instance, reference).feasible
    # The reference touches at machine precision; an overlap a thousand times the
    # tolerance must be rejected.
    cheating = reference.copy()
    cheating[1, 0] -= 1000 * OVERLAP_EPS
    assert not CHALLENGE.verify(instance, cheating).feasible


def test_verifier_rejects_hostile_input_without_raising():
    instance = _instance()
    n = instance.n
    hostile = [
        None,
        "not a solution",
        5,
        {"not": "a solution"},
        np.zeros((n, 2)),
        np.zeros((n + 1, 3)),
        np.zeros((3, 3, 3)),
        np.array(5),
        np.full((n, 3), np.nan),
        np.full((n, 3), np.inf),
        np.zeros((n, 3), dtype="timedelta64[s]"),
        np.zeros((n, 3), dtype="datetime64[D]"),
        np.zeros((n, 3), dtype=complex),
        np.full((n, 3), object(), dtype=object),
        np.full((n, 3), 1e300),
        [[1, 2], [3], [4, 5, 6]],
        (i for i in range(10)),
        [None, None, None],
        [],
    ]
    for payload in hostile:
        verdict = CHALLENGE.verify(instance, payload)
        assert not verdict.feasible, f"wrongly accepted: {payload!r}"
        assert verdict.reason


def test_describe_instance_is_json_safe():
    described = CHALLENGE.describe_instance(_instance())
    assert set(described) == {"num_squares", "grid_side"}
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
