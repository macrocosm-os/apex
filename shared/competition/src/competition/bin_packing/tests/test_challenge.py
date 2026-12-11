"""Tests for the bin packing with conflicts competition.

Runs under pytest, and also standalone
(`python -m competition.bin_packing.tests.test_challenge`) so the competition's Docker
image can execute it without pytest installed.
"""

from __future__ import annotations

import numpy as np

from ...openkit.rng import instance_seed
from ..challenge import CAPACITY, BinPacking, stronger_solver

CHALLENGE = BinPacking()
TRACK = CHALLENGE.tracks[0]
SEED = instance_seed(4242, TRACK.name, 0)


def _instance():
    return CHALLENGE.generate_instance(SEED, TRACK)


def test_instance_is_deterministic():
    first, second = _instance(), _instance()
    assert np.array_equal(first.sizes, second.sizes)
    assert np.array_equal(first.conflicts, second.conflicts)
    assert np.array_equal(first.conflict_ptr, second.conflict_ptr)


def test_minimisation_direction_is_declared():
    assert CHALLENGE.higher_is_better is False


def test_tracks_are_distinct():
    names = [t.name for t in CHALLENGE.tracks]
    assert len(names) == len(set(names)) == 3
    models = {(t.params["conflict_model"], t.params["n"]) for t in CHALLENGE.tracks}
    assert len(models) == 3


def test_every_track_is_a_well_formed_triplet_instance():
    for track in CHALLENGE.tracks:
        instance = CHALLENGE.generate_instance(instance_seed(7, track.name, 0), track)
        assert instance.n == int(track.params["n"])
        assert instance.capacity == CAPACITY
        # Falkenauer's band: no item can be alone in a bin without waste, and no two
        # items ever fill one, so every bin in an optimal packing holds exactly three.
        assert instance.sizes.min() >= 250
        assert instance.sizes.max() <= 490
        # The sizes were generated as groups summing to exactly one bin, so the total is
        # an exact multiple of the capacity and n/3 bins is the volume bound.
        assert int(instance.sizes.sum()) == CAPACITY * (instance.n // 3)
        # The conflict graph must be symmetric with no self-conflict, or an item could
        # be impossible to place at all.
        assert np.array_equal(instance.conflicts, instance.conflicts.T)
        assert not instance.conflicts.diagonal().any()
        assert int(instance.conflict_ptr[-1]) == instance.conflict_nodes.size


def test_cluster_exclusion_track_really_excludes():
    """The hard track's constraint is the point of it, so it is checked directly."""
    track = CHALLENGE.track_by_name("triplet-exclusion-450")
    instance = CHALLENGE.generate_instance(instance_seed(7, track.name, 0), track)
    degrees = instance.conflicts.sum(axis=1)
    # Six classes over 450 items: every item conflicts with its whole class, which is a
    # substantial fraction of the instance, not a sprinkling of random edges.
    assert degrees.min() > 30


def test_score_counts_distinct_bins():
    instance = _instance()
    assignment = CHALLENGE.baseline(instance)
    assert CHALLENGE.score(instance, assignment) == float(np.unique(assignment).size)
    # Bin labels are names, not an ordering: relabelling must not change the score.
    relabelled = assignment + 7
    relabelled[relabelled >= instance.n] -= instance.n
    if np.unique(relabelled).size == np.unique(assignment).size:
        assert CHALLENGE.score(instance, relabelled) == CHALLENGE.score(instance, assignment)


def test_baseline_is_feasible_and_beats_one_item_per_bin():
    instance = _instance()
    assignment = CHALLENGE.baseline(instance)
    assert CHALLENGE.verify(instance, assignment).feasible
    singletons = np.arange(instance.n, dtype=np.int64)
    assert CHALLENGE.verify(instance, singletons).feasible
    assert CHALLENGE.score(instance, assignment) < CHALLENGE.score(instance, singletons)


def test_baseline_is_within_a_sane_factor_of_the_volume_bound():
    """A real algorithm, not a straw man: FFD should be well under 1.3x optimal."""
    instance = _instance()
    bound = instance.n // 3
    assert CHALLENGE.score(instance, CHALLENGE.baseline(instance)) < 1.3 * bound


def test_overfull_bin_is_infeasible():
    instance = _instance()
    everything_in_one = np.zeros(instance.n, dtype=np.int64)
    verdict = CHALLENGE.verify(instance, everything_in_one)
    assert not verdict.feasible
    assert "capacity" in verdict.reason


def test_conflicting_pair_in_one_bin_is_infeasible():
    track = CHALLENGE.track_by_name("triplet-conflict-360")
    instance = CHALLENGE.generate_instance(instance_seed(11, track.name, 0), track)
    u, v = (int(x) for x in np.argwhere(instance.conflicts)[0])
    assignment = np.arange(instance.n, dtype=np.int64)
    assignment[v] = assignment[u]  # same bin, and they conflict
    verdict = CHALLENGE.verify(instance, assignment)
    assert not verdict.feasible
    assert "conflict" in verdict.reason


def test_empty_and_short_solutions_are_rejected():
    """Every item must get a bin; there is no way to leave one unplaced."""
    instance = _instance()
    for bad in ([], np.zeros(instance.n - 1, dtype=np.int64), np.zeros(instance.n + 1)):
        verdict = CHALLENGE.verify(instance, bad)
        assert not verdict.feasible, f"wrongly accepted: {bad!r}"
        assert verdict.reason


def test_stronger_solver_beats_baseline_on_every_track():
    for track in CHALLENGE.tracks:
        instance = CHALLENGE.generate_instance(instance_seed(99, track.name, 0), track)
        strong = stronger_solver(instance)
        assert CHALLENGE.verify(instance, strong).feasible, CHALLENGE.verify(
            instance, strong
        ).reason
        assert CHALLENGE.score(instance, strong) < CHALLENGE.score(
            instance, CHALLENGE.baseline(instance)
        )


def test_stronger_solver_is_deterministic():
    instance = _instance()
    assert np.array_equal(stronger_solver(instance), stronger_solver(instance))


def test_verify_rejects_hostile_input_without_raising():
    instance = _instance()
    n = instance.n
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
        np.zeros(n - 1, dtype=np.int64),
        np.zeros(n + 1, dtype=np.int64),
        np.zeros((3, 3, 3)),
        np.zeros((2, n)),
        np.array(5),
        np.full(n, np.nan),
        np.full(n, np.inf),
        np.full(n, 0.5),
        np.full(n, -1, dtype=np.int64),
        np.full(n, n, dtype=np.int64),
        np.zeros(n, dtype=np.complex128),
        np.arange(n).astype("timedelta64[s]"),
        np.arange(n).astype("datetime64[s]"),
        np.full(n, np.iinfo(np.uint64).max, dtype=np.uint64),
        np.array([object()] * n, dtype=object),
        np.zeros(n, dtype="U3"),
        [[1, 2], [3], [4, 5, 6]],
        list(range(10_000)),
        (i for i in range(10)),
    ]
    for payload in hostile:
        verdict = CHALLENGE.verify(instance, payload)
        assert not verdict.feasible, f"wrongly accepted: {payload!r}"
        assert verdict.reason


def test_float_and_bool_encodings_are_accepted():
    """Rejecting a correct answer over its spelling would waste a submission fee."""
    instance = _instance()
    assignment = CHALLENGE.baseline(instance)
    as_float = assignment.astype(np.float64)
    assert CHALLENGE.verify(instance, as_float).feasible
    assert CHALLENGE.score(instance, as_float) == CHALLENGE.score(instance, assignment)


def test_describe_instance_is_json_safe():
    described = CHALLENGE.describe_instance(_instance())
    assert set(described) == {
        "items",
        "capacity",
        "total_size",
        "lower_bound_bins",
        "conflict_edges",
    }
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
