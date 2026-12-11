"""Tests for the minimum weight set cover competition.

Runs under pytest, and also standalone
(`python -m competition.set_cover.tests.test_challenge`) so the competition's Docker
image can execute it without pytest installed.
"""

from __future__ import annotations

import numpy as np

from ...openkit.rng import instance_seed
from ..challenge import SetCover, stronger_solver

CHALLENGE = SetCover()
TRACK = CHALLENGE.tracks[0]
SEED = instance_seed(4242, TRACK.name, 0)


def _instance():
    return CHALLENGE.generate_instance(SEED, TRACK)


def test_instance_is_deterministic():
    first, second = _instance(), _instance()
    assert np.array_equal(first.weights, second.weights)
    assert np.array_equal(first.sets_ptr, second.sets_ptr)
    assert np.array_equal(first.sets_elems, second.sets_elems)


def test_minimisation_direction_is_declared():
    assert CHALLENGE.higher_is_better is False


def test_tracks_are_distinct():
    names = [t.name for t in CHALLENGE.tracks]
    assert len(names) == len(set(names)) == 3
    families = {t.params["family"] for t in CHALLENGE.tracks}
    assert len(families) == 3


def test_every_track_is_well_formed_and_coverable():
    for track in CHALLENGE.tracks:
        instance = CHALLENGE.generate_instance(instance_seed(7, track.name, 0), track)
        assert np.all(instance.weights > 0)
        assert instance.sets_ptr.shape[0] == instance.num_sets + 1
        assert int(instance.sets_ptr[-1]) == instance.sets_elems.size
        assert np.all(np.diff(instance.sets_ptr) > 0)  # no empty sets
        assert instance.sets_elems.min() >= 0
        assert instance.sets_elems.max() < instance.num_elements
        # Every element must be in at least one set, or the instance is unsolvable.
        assert np.unique(instance.sets_elems).size == instance.num_elements


def test_score_matches_a_direct_sum():
    instance = _instance()
    cover = CHALLENGE.baseline(instance)
    direct = sum(int(instance.weights[int(i)]) for i in cover)
    assert CHALLENGE.score(instance, cover) == float(direct)


def test_baseline_is_a_feasible_cover():
    instance = _instance()
    cover = CHALLENGE.baseline(instance)
    assert CHALLENGE.verify(instance, cover).feasible
    covered = np.zeros(instance.num_elements, dtype=bool)
    for index in cover:
        covered[instance.members(int(index))] = True
    assert covered.all()


def test_baseline_beats_buying_everything():
    instance = _instance()
    everything = np.arange(instance.num_sets, dtype=np.int64)
    assert CHALLENGE.verify(instance, everything).feasible
    assert CHALLENGE.score(instance, CHALLENGE.baseline(instance)) < CHALLENGE.score(
        instance, everything
    )


def test_partial_cover_is_infeasible():
    """The whole weight of `verify` in this competition."""
    instance = _instance()
    cover = [int(i) for i in CHALLENGE.baseline(instance)]
    verdict = CHALLENGE.verify(instance, np.array(cover[:-1], dtype=np.int64))
    assert not verdict.feasible
    assert "uncovered" in verdict.reason


def test_empty_solution_is_rejected():
    """Required by this competition's own rules: an empty selection covers nothing."""
    instance = _instance()
    for empty in ([], np.array([], dtype=np.int64), np.zeros(instance.num_sets, dtype=np.int64)):
        verdict = CHALLENGE.verify(instance, empty)
        assert not verdict.feasible, f"wrongly accepted: {empty!r}"
        assert verdict.reason


def test_indicator_form_matches_index_form():
    instance = _instance()
    cover = CHALLENGE.baseline(instance)
    mask = np.zeros(instance.num_sets, dtype=np.int64)
    mask[cover] = 1
    assert CHALLENGE.verify(instance, mask).feasible
    assert CHALLENGE.score(instance, mask) == CHALLENGE.score(instance, cover)


def test_stronger_solver_beats_baseline_on_every_track():
    for track in CHALLENGE.tracks:
        instance = CHALLENGE.generate_instance(instance_seed(99, track.name, 0), track)
        strong = stronger_solver(instance)
        assert CHALLENGE.verify(instance, strong).feasible
        assert CHALLENGE.score(instance, strong) < CHALLENGE.score(
            instance, CHALLENGE.baseline(instance)
        )


def test_stronger_solver_is_deterministic():
    instance = _instance()
    assert np.array_equal(stronger_solver(instance), stronger_solver(instance))


def test_verify_rejects_hostile_input_without_raising():
    instance = _instance()
    n = instance.num_sets
    hostile = [
        None,
        0,
        1.5,
        True,
        "not a solution",
        b"bytes",
        {"not": "a solution"},
        {1, 2, 3},
        [],
        [-1, -2, -3],
        [0, 0, 1],  # duplicates
        np.array([n]),
        np.array([n + 1000]),
        np.zeros((3, 3, 3)),
        np.array(5),
        np.array([np.nan, np.nan]),
        np.array([np.inf, -np.inf]),
        np.array([1 + 2j, 3 + 4j]),
        np.arange(5).astype("timedelta64[s]"),
        np.array(["2026-01-01", "2026-01-02"], dtype="datetime64[D]"),
        np.array([np.iinfo(np.uint64).max], dtype=np.uint64),
        np.array([object(), object()], dtype=object),
        np.array(["a", "b"], dtype="U3"),
        [[1, 2], [3], [4, 5, 6]],
        [None, None, None],
        list(range(10_000)),
        (i for i in range(10)),
    ]
    for payload in hostile:
        verdict = CHALLENGE.verify(instance, payload)
        assert not verdict.feasible, f"wrongly accepted: {payload!r}"
        assert verdict.reason


def test_describe_instance_is_json_safe():
    described = CHALLENGE.describe_instance(_instance())
    assert set(described) == {"elements", "sets", "total_memberships"}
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
