"""Tests for the Max-Cut competition.

Runs under pytest, and also standalone
(`python -m competition.max_cut.tests.test_challenge`) so the competition's Docker image
can execute it without pytest installed.
"""

from __future__ import annotations

import numpy as np

from ...openkit.rng import instance_seed
from ..challenge import MaxCut, stronger_solver

CHALLENGE = MaxCut()
TRACK = CHALLENGE.tracks[0]
SEED = instance_seed(4242, TRACK.name, 0)


def _instance():
    return CHALLENGE.generate_instance(SEED, TRACK)


def test_instance_is_deterministic():
    first, second = _instance(), _instance()
    assert np.array_equal(first.edges, second.edges)
    assert np.array_equal(first.weights, second.weights)
    assert np.array_equal(first.adj_ptr, second.adj_ptr)


def test_tracks_are_distinct():
    names = [t.name for t in CHALLENGE.tracks]
    assert len(names) == len(set(names)) == 3
    models = {(t.params["model"], t.params["n"], t.params["weight_max"]) for t in CHALLENGE.tracks}
    assert len(models) == 3


def test_every_track_generates_a_well_formed_graph():
    for track in CHALLENGE.tracks:
        instance = CHALLENGE.generate_instance(instance_seed(7, track.name, 0), track)
        edges = instance.edges
        assert edges.ndim == 2 and edges.shape[1] == 2
        assert np.all(edges[:, 0] < edges[:, 1])  # no self-loops, canonical orientation
        assert np.all(edges[:, 1] < instance.num_vertices)
        assert np.unique(edges, axis=0).shape[0] == edges.shape[0]  # no duplicate edges
        assert np.all(instance.weights > 0)
        # The CSR adjacency must carry both directions of every edge.
        assert int(instance.adj_ptr[-1]) == 2 * instance.num_edges


def test_score_matches_a_direct_count():
    instance = _instance()
    sides = CHALLENGE.baseline(instance)
    direct = sum(
        int(w)
        for (u, v), w in zip(instance.edges, instance.weights)
        if sides[int(u)] != sides[int(v)]
    )
    assert CHALLENGE.score(instance, sides) == float(direct)


def test_baseline_beats_an_all_one_side_assignment():
    instance = _instance()
    baseline = CHALLENGE.baseline(instance)
    assert CHALLENGE.verify(instance, baseline).feasible
    nothing = np.zeros(instance.num_vertices, dtype=np.int64)
    assert CHALLENGE.score(instance, nothing) == 0.0
    assert CHALLENGE.score(instance, baseline) > CHALLENGE.score(instance, nothing)


def test_baseline_beats_a_coin_flip_by_a_clear_margin():
    """A random cut takes about half the weight; a real baseline must do much better."""
    instance = _instance()
    half = instance.total_weight / 2.0
    assert CHALLENGE.score(instance, CHALLENGE.baseline(instance)) > 1.2 * half


def test_stronger_solver_beats_baseline():
    instance = _instance()
    strong = stronger_solver(instance)
    assert CHALLENGE.verify(instance, strong).feasible
    assert CHALLENGE.score(instance, strong) > CHALLENGE.score(instance, CHALLENGE.baseline(instance))


def test_stronger_solver_is_deterministic():
    instance = _instance()
    assert np.array_equal(stronger_solver(instance), stronger_solver(instance))


def test_boolean_form_matches_integer_form():
    instance = _instance()
    sides = CHALLENGE.baseline(instance)
    as_bool = sides.astype(bool)
    assert CHALLENGE.verify(instance, as_bool).feasible
    assert CHALLENGE.score(instance, as_bool) == CHALLENGE.score(instance, sides)


def test_verify_rejects_hostile_input_without_raising():
    instance = _instance()
    n = instance.num_vertices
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
        np.full(n, np.nan),
        np.full(n, np.inf),
        np.full(n, 2, dtype=np.int64),
        np.full(n, -1, dtype=np.int64),
        np.full(n, 0.5),
        np.zeros(n, dtype=np.complex128),
        np.arange(n).astype("timedelta64[s]"),
        np.arange(n).astype("datetime64[s]"),
        np.full(n, np.iinfo(np.uint64).max, dtype=np.uint64),
        np.array([object()] * n, dtype=object),
        np.zeros(n, dtype="U3"),
        list(range(10_000)),
    ]
    for payload in hostile:
        verdict = CHALLENGE.verify(instance, payload)
        assert not verdict.feasible, f"wrongly accepted: {payload!r}"
        assert verdict.reason


def test_verify_accepts_any_well_formed_assignment():
    """Max-Cut has no side constraints, so shape is the whole of feasibility."""
    instance = _instance()
    n = instance.num_vertices
    assert CHALLENGE.verify(instance, np.zeros(n, dtype=np.int64)).feasible
    assert CHALLENGE.verify(instance, np.ones(n, dtype=np.int64)).feasible
    assert CHALLENGE.verify(instance, (np.arange(n) % 2).astype(np.float64)).feasible


def test_describe_instance_is_json_safe():
    described = CHALLENGE.describe_instance(_instance())
    assert set(described) == {"vertices", "edges", "total_weight", "random_cut_weight"}
    assert all(isinstance(v, (int, float)) for v in described.values())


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
