"""Tests for the vector search competition.

Runs under pytest, and also standalone
(`python -m competition.vector_search.tests.test_challenge`) so the competition's Docker
image can execute it without pytest installed.

The tracks are large, so the shape and correctness tests run against a small synthetic
track built from the same generator rather than against a shipped track.
"""

from __future__ import annotations

import numpy as np

from ...openkit import Track
from ...openkit.rng import instance_seed
from ..challenge import (
    VectorSearch,
    hamming,
    projections,
    scan_cells,
    signatures,
    stronger_solver,
)

CHALLENGE = VectorSearch()

SMALL = Track(
    name="test-small",
    params={
        "n": 20_000,
        "queries": 200,
        "cell_size": 100,
        "hash_bits": 10,
        "k": 10,
        "nprobe": 4,
        "query_noise": 3,
        "clusters": 100,
    },
)


def _instance(track=SMALL, nonce=0):
    return CHALLENGE.generate_instance(instance_seed(4242, track.name, nonce), track)


def test_instance_is_deterministic():
    first, second = _instance(), _instance()
    assert np.array_equal(first.codes, second.codes)
    assert np.array_equal(first.queries, second.queries)
    assert np.array_equal(first.cell_first_signature, second.cell_first_signature)


def test_tracks_are_distinct():
    shapes = {(t.params["n"], t.params["k"], t.params["hash_bits"]) for t in CHALLENGE.tracks}
    assert len(shapes) == len(CHALLENGE.tracks) == 3


def test_shipped_tracks_are_too_large_to_scan_exhaustively():
    """The premise of the competition: exhaustive search cannot fit the time limit."""
    for track in CHALLENGE.tracks:
        pairs = track.params["n"] * track.params["queries"]
        # Measured at roughly 8 ns per code-query pair on two cores.
        assert pairs * 8e-9 > 60.0


def test_cells_are_balanced_and_signature_ordered():
    instance = _instance()
    assert instance.num_cells == instance.n // instance.cell_size
    boundaries = instance.cell_first_signature
    assert np.all(np.diff(boundaries) >= 0)
    values = signatures(instance, projections(instance, instance.codes))
    assert np.all(np.diff(values) >= 0)  # codes are sorted by signature


def test_queries_have_genuinely_near_neighbours():
    """Planted clusters, not uniform noise: a query must have something close to it."""
    instance = _instance()
    for index in range(10):
        nearest = hamming(instance.codes, instance.queries[index]).min()
        assert nearest < 64  # far below the ~128 of two unrelated random codes


def test_baseline_is_feasible_and_better_than_a_random_plan():
    """A random plan is the control, not a constant one.

    On the full tracks a constant plan is far worse than the baseline (measured: 102.3
    against 72.4 on `n1m-k10`). On this deliberately tiny synthetic track it is not,
    because a handful of cells is a large share of only 200 — which says something about
    the toy instance and nothing about the competition. A random plan of the same width
    is the comparison that means the same thing at both sizes.
    """
    instance = _instance()
    base = CHALLENGE.baseline(instance)
    assert base.shape == (instance.num_queries, instance.nprobe)
    assert CHALLENGE.verify(instance, base).feasible
    rng = np.random.default_rng(0)
    random_plan = np.stack(
        [
            rng.choice(instance.num_cells, size=instance.nprobe, replace=False)
            for _ in range(instance.num_queries)
        ]
    )
    assert CHALLENGE.score(instance, base) < CHALLENGE.score(instance, random_plan)


def test_stronger_solver_beats_the_baseline_at_the_same_probe_count():
    instance = _instance()
    strong = stronger_solver(instance)
    assert CHALLENGE.verify(instance, strong).feasible
    assert CHALLENGE.score(instance, strong) < CHALLENGE.score(instance, CHALLENGE.baseline(instance))


def test_score_is_the_mean_distance_the_plan_finds():
    instance = _instance()
    base = CHALLENGE.baseline(instance)
    direct = sum(
        float(
            hamming(
                instance.codes[scan_cells(instance, [int(c) for c in base[i]], instance.queries[i])],
                instance.queries[i],
            ).sum()
        )
        for i in range(instance.num_queries)
    ) / (instance.num_queries * instance.k)
    assert abs(CHALLENGE.score(instance, base) - direct) < 1e-9


def test_every_plan_examines_the_same_number_of_candidates():
    """The property the whole format exists to guarantee."""
    instance = _instance()
    for plan in (CHALLENGE.baseline(instance), stronger_solver(instance)):
        assert plan.shape == (instance.num_queries, instance.nprobe)
        for row in plan:
            assert len(set(int(c) for c in row)) == instance.nprobe


def test_a_wider_scan_cannot_be_expressed():
    """The exploit that blocked this competition: probing more cells than everyone else.

    Under the plan format it is not merely disallowed, it is unsayable — a wider plan is
    the wrong shape, and the submission never performs the scan in the first place.
    """
    instance = _instance()
    wide = np.tile(np.arange(instance.nprobe * 3), (instance.num_queries, 1))
    verdict = CHALLENGE.verify(instance, wide)
    assert not verdict.feasible
    assert "shape" in verdict.reason


def test_repeating_one_cell_is_rejected():
    """A plan naming one cell repeatedly would scan less than everyone else's."""
    instance = _instance()
    base = CHALLENGE.baseline(instance)
    cheating = np.repeat(base[:, :1], instance.nprobe, axis=1)
    verdict = CHALLENGE.verify(instance, cheating)
    assert not verdict.feasible
    assert "distinct" in verdict.reason


def test_verifier_rejects_malformed_input_without_raising():
    instance = _instance()
    shape = (instance.num_queries, instance.nprobe)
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
        np.zeros((instance.num_queries, instance.nprobe + 1), dtype=np.int64),
        np.zeros((instance.num_queries - 1, instance.nprobe), dtype=np.int64),
        np.full(shape, np.nan),
        np.full(shape, np.inf),
        np.full(shape, 0.5),
        np.full(shape, -1, dtype=np.int64),
        np.full(shape, instance.num_cells, dtype=np.int64),
        np.ones(shape, dtype="timedelta64[s]"),
        np.ones(shape, dtype="datetime64[D]"),
        np.ones(shape, dtype=np.complex128),
        np.full(shape, np.iinfo(np.uint64).max, dtype=np.uint64),
        np.array([[object()] * instance.nprobe], dtype=object),
    ]
    for payload in hostile:
        verdict = CHALLENGE.verify(instance, payload)
        assert not verdict.feasible, payload


def test_shuffling_rows_is_feasible_but_much_worse():
    """The audit's `random_baseline` adversary: valid ids, wrong queries."""
    instance = _instance()
    base = CHALLENGE.baseline(instance)
    shuffled = base[::-1].copy()
    assert CHALLENGE.verify(instance, shuffled).feasible
    assert CHALLENGE.score(instance, shuffled) > CHALLENGE.score(instance, base)


def _run() -> None:
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("all tests passed")


if __name__ == "__main__":
    _run()
