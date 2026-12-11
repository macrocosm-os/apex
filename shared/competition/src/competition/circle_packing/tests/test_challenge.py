"""Tests for the circle-packing competition.

Runs under pytest, and also standalone
(`python -m competition.circle_packing.tests.test_challenge`) so the competition's
Docker image can execute it without pytest installed.
"""

from __future__ import annotations

import math

import numpy as np

from ...openkit.rng import instance_seed
from ..challenge import (
    CONTACT_EPS,
    CirclePacking,
    minimum_enclosing_radius,
)

CHALLENGE = CirclePacking()
TRACK = CHALLENGE.tracks[0]


def _instance(track=TRACK):
    return CHALLENGE.generate_instance(instance_seed(4242, track.name, 0), track)


def test_instance_is_deterministic():
    assert _instance() == _instance()
    assert _instance().num_circles == TRACK.params["num_circles"]


def test_tracks_are_distinct():
    sizes = [t.params["num_circles"] for t in CHALLENGE.tracks]
    assert len(sizes) == len(set(sizes)) == 3


def test_minimum_enclosing_radius_matches_known_cases():
    assert abs(minimum_enclosing_radius(np.array([[0.0, 0.0]]))) < 1e-12
    assert abs(minimum_enclosing_radius(np.array([[-1.0, 0.0], [1.0, 0.0]])) - 1.0) < 1e-12
    # Equilateral triangle of side 2: circumradius 2/sqrt(3).
    triangle = np.array([[0.0, 0.0], [2.0, 0.0], [1.0, math.sqrt(3.0)]])
    assert abs(minimum_enclosing_radius(triangle) - 2.0 / math.sqrt(3.0)) < 1e-12
    # A point strictly inside must not change the answer.
    with_interior = np.vstack([triangle, [[1.0, 0.5]]])
    assert abs(minimum_enclosing_radius(with_interior) - 2.0 / math.sqrt(3.0)) < 1e-12
    # Collinear points: the farthest pair decides.
    collinear = np.array([[0.0, 0.0], [1.0, 0.0], [4.0, 0.0]])
    assert abs(minimum_enclosing_radius(collinear) - 2.0) < 1e-12


def test_score_is_invariant_under_translation():
    instance = _instance()
    centres = CHALLENGE.baseline(instance)
    assert abs(CHALLENGE.score(instance, centres) - CHALLENGE.score(instance, centres + 31.5)) < 1e-9


def test_baseline_is_feasible_on_every_track():
    for track in CHALLENGE.tracks:
        instance = _instance(track)
        centres = CHALLENGE.baseline(instance)
        assert centres.shape == (instance.n, 2)
        assert CHALLENGE.verify(instance, centres).feasible
        assert CHALLENGE.score(instance, centres) > 1.0


def test_hexagonal_seven_is_exactly_three():
    """The classic case, as a check that score and lattice agree with the textbook."""
    instance = CHALLENGE.generate_instance(b"\x00" * 32, CHALLENGE.tracks[0])
    centres = [(0.0, 0.0)] + [
        (2 * math.cos(k * math.pi / 3), 2 * math.sin(k * math.pi / 3)) for k in range(6)
    ]
    assert abs(minimum_enclosing_radius(np.array(centres)) + 1.0 - 3.0) < 1e-12
    assert instance.n != 7  # 7 is excluded as a track precisely because it is exact


def test_touching_circles_are_accepted_and_overlapping_ones_are_not():
    instance = _instance()
    centres = CHALLENGE.baseline(instance)
    assert CHALLENGE.verify(instance, centres).feasible
    squeezed = centres.copy()
    squeezed *= 0.5  # halves every distance, so everything overlaps
    verdict = CHALLENGE.verify(instance, squeezed)
    assert not verdict.feasible and "apart" in verdict.reason
    # A contact exactly on the tolerance is still a contact.
    pair = np.zeros((instance.n, 2))
    pair[:, 0] = np.arange(instance.n) * (2.0 - CONTACT_EPS / 2.0)
    assert CHALLENGE.verify(instance, pair).feasible


def test_verifier_rejects_hostile_input_without_raising():
    instance = _instance()
    n = instance.n
    hostile = [
        None,
        "not a solution",
        5,
        {"not": "a solution"},
        np.zeros((n, 3)),
        np.zeros((n + 1, 2)),
        np.zeros((3, 3, 3)),
        np.array(5),
        np.full((n, 2), np.nan),
        np.full((n, 2), np.inf),
        np.zeros((n, 2), dtype="timedelta64[s]"),
        np.zeros((n, 2), dtype="datetime64[D]"),
        np.zeros((n, 2), dtype=complex),
        np.full((n, 2), object(), dtype=object),
        np.full((n, 2), 1e300),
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
    assert set(described) == {"num_circles"}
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
