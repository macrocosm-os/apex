"""Tests for the error-correcting codes competition.

Runs under pytest, and also standalone
(`python -m competition.error_correcting_codes.tests.test_challenge`) so the
competition's Docker image can execute it without pytest installed.
"""

from __future__ import annotations

import time

import numpy as np

from ...openkit.rng import instance_seed
from ..challenge import (
    ErrorCorrectingCodes,
    _rank,
    _rows_to_masks,
    min_distance,
    stronger_solver,
    weight_profile,
)

CHALLENGE = ErrorCorrectingCodes()
TRACK = CHALLENGE.tracks[0]
SEED = instance_seed(4242, TRACK.name, 0)


def _instance():
    return CHALLENGE.generate_instance(SEED, TRACK)


def test_instance_is_deterministic():
    first, second = _instance(), _instance()
    assert np.array_equal(first.fixed_rows, second.fixed_rows)
    assert (first.n, first.k) == (second.n, second.k)


def test_fixed_subcode_is_full_rank_and_heavy():
    instance = _instance()
    masks = _rows_to_masks(instance.fixed_rows)
    assert len(masks) == instance.r
    floor = int(TRACK.params["fixed_min_weight"])
    assert min_distance(masks) >= floor


def test_tracks_are_distinct_and_tractable():
    tracks = CHALLENGE.tracks
    assert len({t.name for t in tracks}) == len(tracks) == 3
    assert len({(t.params["n"], t.params["k"]) for t in tracks}) == 3
    # Exact minimum distance is exponential in k. k <= 12 is what keeps exhaustive
    # codeword enumeration affordable for the referee, the verifier and the miner.
    assert all(t.params["k"] <= 12 for t in tracks)


def test_exact_distance_evaluation_is_fast_enough_for_the_inner_loop():
    """k <= 12 has to mean milliseconds, not seconds; measure rather than assume."""
    instance = CHALLENGE.generate_instance(
        instance_seed(1, "n24-k12", 0), CHALLENGE.track_by_name("n24-k12")
    )
    solution = CHALLENGE.baseline(instance)
    masks = _rows_to_masks(np.asarray(solution["generator"]))
    started = time.perf_counter()
    for _ in range(5):
        weight_profile(masks)
    elapsed = (time.perf_counter() - started) / 5
    assert elapsed < 0.05, f"exact evaluation took {elapsed:.3f}s per call"


def test_known_code_scores_its_known_distance():
    """A hand-checkable case: the [7, 4] Hamming code has minimum distance 3."""
    hamming = [
        [1, 0, 0, 0, 0, 1, 1],
        [0, 1, 0, 0, 1, 0, 1],
        [0, 0, 1, 0, 1, 1, 0],
        [0, 0, 0, 1, 1, 1, 1],
    ]
    assert min_distance(_rows_to_masks(np.array(hamming))) == 3


def test_baseline_is_feasible_and_beats_a_random_code():
    instance = _instance()
    solution = CHALLENGE.baseline(instance)
    verdict = CHALLENGE.verify(instance, solution)
    assert verdict.feasible, verdict.reason
    assert CHALLENGE.score(instance, solution) == solution["distance"]
    identity_like = np.zeros((instance.k, instance.n), dtype=np.int64)
    identity_like[: instance.r] = instance.fixed_rows
    for row in range(instance.r, instance.k):
        identity_like[row, row] = 1
    weak = {"generator": identity_like, "distance": min_distance(_rows_to_masks(identity_like))}
    assert CHALLENGE.verify(instance, weak).feasible
    assert CHALLENGE.score(instance, solution) > CHALLENGE.score(instance, weak)


def test_claimed_distance_must_be_exact():
    instance = _instance()
    solution = CHALLENGE.baseline(instance)
    for delta in (+1, -1):
        bluff = dict(solution)
        bluff["distance"] = solution["distance"] + delta
        verdict = CHALLENGE.verify(instance, bluff)
        assert not verdict.feasible
        assert "not the code's distance" in verdict.reason


def test_rank_deficient_generator_is_rejected():
    instance = _instance()
    solution = CHALLENGE.baseline(instance)
    matrix = np.asarray(solution["generator"]).copy()
    matrix[-1] = matrix[0]
    verdict = CHALLENGE.verify(instance, {"generator": matrix, "distance": 1})
    assert not verdict.feasible
    assert "rank deficient" in verdict.reason


def test_dropping_the_fixed_subcode_is_rejected():
    instance = _instance()
    matrix = np.zeros((instance.k, instance.n), dtype=np.int64)
    for row in range(instance.k):
        matrix[row, row] = 1
    masks = _rows_to_masks(matrix)
    verdict = CHALLENGE.verify(instance, {"generator": matrix, "distance": min_distance(masks)})
    assert not verdict.feasible
    assert "not in the code's row space" in verdict.reason


def test_pair_form_matches_dict_form():
    instance = _instance()
    solution = CHALLENGE.baseline(instance)
    pair = (solution["generator"], solution["distance"])
    assert CHALLENGE.verify(instance, pair).feasible
    assert CHALLENGE.score(instance, pair) == CHALLENGE.score(instance, solution)


def test_stronger_solver_beats_baseline_on_average():
    track = CHALLENGE.tracks[0]
    gains = []
    for nonce in range(3):
        instance = CHALLENGE.generate_instance(instance_seed(99, track.name, nonce), track)
        base = CHALLENGE.score(instance, CHALLENGE.baseline(instance))
        strong = stronger_solver(instance)
        assert CHALLENGE.verify(instance, strong).feasible
        gains.append((CHALLENGE.score(instance, strong) - base) / base)
    assert sum(gains) / len(gains) > 0.0


def test_verify_rejects_hostile_input_without_raising():
    instance = _instance()
    good = CHALLENGE.baseline(instance)
    hostile = [
        None,
        0,
        1.5,
        True,
        "not a solution",
        b"bytes",
        {"not": "a solution"},
        {"generator": None, "distance": 3},
        {"generator": good["generator"], "distance": "three"},
        {"generator": good["generator"], "distance": float("nan")},
        {"generator": good["generator"], "distance": 10**9},
        {"generator": np.full((instance.k, instance.n), np.nan), "distance": 3},
        {"generator": np.full((instance.k, instance.n), 2), "distance": 3},
        {"generator": np.zeros((instance.k + 1, instance.n)), "distance": 3},
        {1, 2, 3},
        np.array([np.nan, np.nan]),
        np.zeros((3, 3, 3)),
        [-1, -2, -3],
        list(range(10_000)),
        [],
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


# ---------------------------------------------------------------- known-good codes


def test_known_good_codes_are_what_they_claim():
    """A construction error here would ship as a silent change to the difficulty.

    Each table entry is rebuilt from its definition and its minimum distance computed
    exhaustively, so the ceiling every instance is drawn against is checked rather than
    asserted in a comment.
    """
    from ..goodcodes import GOOD_CODES, good_code, known_distance

    for (n, k), _ in GOOD_CODES.items():
        rows = good_code(n, k)
        assert len(rows) == k, f"[{n}, {k}] good code has {len(rows)} rows"
        assert _rank(rows) == k, f"[{n}, {k}] good code is not full rank"
        assert max(row.bit_length() for row in rows) <= n
        assert min_distance(rows) == known_distance(n, k), (
            f"[{n}, {k}] good code has distance {min_distance(rows)}, "
            f"table claims {known_distance(n, k)}"
        )


def test_every_track_has_a_reachable_ceiling():
    """A track whose parameters have no recorded good code has no ceiling to aim at."""
    from ..goodcodes import good_code

    for track in CHALLENGE.tracks:
        rows = good_code(int(track.params["n"]), int(track.params["k"]))
        assert len(rows) == int(track.params["k"])


def test_the_fixed_subcode_lies_inside_the_good_code():
    """The property that makes the ceiling reachable, asserted rather than assumed."""
    from ..goodcodes import good_code, known_distance

    for track in CHALLENGE.tracks:
        n, k = int(track.params["n"]), int(track.params["k"])
        instance = CHALLENGE.generate_instance(instance_seed(5150, track.name, 0), track)
        parent = good_code(n, k)
        span = set()
        for combination in range(1 << k):
            word = 0
            for index in range(k):
                if (combination >> index) & 1:
                    word ^= parent[index]
            span.add(word)
        for row in _rows_to_masks(instance.fixed_rows):
            assert row in span, "a fixed row is not a codeword of the good code"
        # ...so the good code is itself a legal completion at the ceiling distance.
        assert min_distance(parent) == known_distance(n, k)
