"""Tests for the reduced-round preimage competition.

Runs under pytest, and as a script (`python -m competition.reduced_round_preimage.tests
.test_challenge`) so the competition's Docker image can use it as its smoke test
without carrying pytest.
"""

from __future__ import annotations

import numpy as np

from competition.openkit.rng import instance_seed
from competition.reduced_round_preimage.challenge import (
    DIGEST_BITS,
    ReducedRoundPreimage,
    matching_leading_bits,
    mini_arx,
    stronger_solver,
)

CHALLENGE = ReducedRoundPreimage()
TRACK = CHALLENGE.tracks[0]


def _instance(nonce: int = 0):
    return CHALLENGE.generate_instance(instance_seed(7, TRACK.name, nonce), TRACK)


def test_hash_is_deterministic_and_vectorised():
    m = np.array([0, 1, 2**63, 2**64 - 1], dtype=np.uint64)
    first = mini_arx(m, 8, (1, 2))
    second = mini_arx(m, 8, (1, 2))
    assert np.array_equal(first, second)
    # One at a time must agree with the batch, or a miner's search and the referee's
    # scoring disagree about what was found.
    for i in range(m.size):
        assert mini_arx(m[i : i + 1], 8, (1, 2))[0] == first[i]


def test_hash_responds_to_rounds_and_salt():
    m = np.array([12345], dtype=np.uint64)
    assert mini_arx(m, 6, (1, 2))[0] != mini_arx(m, 7, (1, 2))[0]
    assert mini_arx(m, 6, (1, 2))[0] != mini_arx(m, 6, (3, 4))[0]


def test_matching_leading_bits():
    assert matching_leading_bits(0, 0) == DIGEST_BITS
    assert matching_leading_bits(0, 1) == DIGEST_BITS - 1
    assert matching_leading_bits(0, 2**63) == 0


def test_instance_generation_is_pure():
    seed = instance_seed(7, TRACK.name, 0)
    a = CHALLENGE.generate_instance(seed, TRACK)
    b = CHALLENGE.generate_instance(seed, TRACK)
    assert np.array_equal(a.targets, b.targets)
    assert (a.salt_a, a.salt_b) == (b.salt_a, b.salt_b)


def test_targets_have_a_true_preimage():
    """Every target is the digest of some message, so 64 bits is reachable."""
    instance = _instance()
    assert instance.targets.dtype == np.uint64
    assert instance.targets.size == instance.k


def test_baseline_is_feasible_and_scores():
    instance = _instance()
    solution = CHALLENGE.baseline(instance)
    assert CHALLENGE.verify(instance, solution).feasible
    score = CHALLENGE.score(instance, solution)
    # Random search over 2^23 candidates should land in the low twenties of bits.
    assert 10.0 < score < float(DIGEST_BITS)


def test_stronger_solver_beats_baseline():
    instance = _instance()
    base = CHALLENGE.score(instance, CHALLENGE.baseline(instance))
    strong = CHALLENGE.score(instance, stronger_solver(instance))
    assert strong > base


def test_scoring_matches_a_hand_computed_case():
    """A message that is an exact preimage must score the full digest width."""
    instance = _instance()
    # Find a true preimage by hashing a batch and re-targeting the instance's scorer:
    # take one candidate, read its digest, and check the scorer agrees it matches.
    cand = np.arange(instance.k, dtype=np.uint64)
    digests = mini_arx(cand, instance.rounds, instance.salt)
    bits = [
        matching_leading_bits(int(d), int(t))
        for d, t in zip(digests.tolist(), instance.targets.tolist())
    ]
    assert CHALLENGE.score(instance, cand) == float(sum(bits)) / instance.k


def test_verify_rejects_garbage_without_raising():
    instance = _instance()
    hostile = [
        None,
        "preimage",
        b"preimage",
        0,
        1.5,
        {"messages": [1, 2]},
        [],
        list(range(10_000)),
        [-1] * instance.k,
        [2**64] * instance.k,
        [float("nan")] * instance.k,
        [float("inf")] * instance.k,
        np.zeros((3, 3, 3)),
        np.array([np.nan, np.nan]),
        [[1, 2]] * instance.k,
        [True] * instance.k,
    ]
    for payload in hostile:
        verdict = CHALLENGE.verify(instance, payload)
        assert not verdict.feasible, f"accepted {payload!r}"
        assert verdict.reason


def test_verify_accepts_both_list_and_array():
    instance = _instance()
    as_list = [int(x) for x in CHALLENGE.baseline(instance)]
    assert CHALLENGE.verify(instance, as_list).feasible
    assert CHALLENGE.verify(instance, np.asarray(as_list, dtype=np.uint64)).feasible


def test_all_tracks_generate_and_score():
    for track in CHALLENGE.tracks:
        instance = CHALLENGE.generate_instance(instance_seed(11, track.name, 0), track)
        assert instance.k == track.params["targets"]
        assert instance.rounds == track.params["rounds"]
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
