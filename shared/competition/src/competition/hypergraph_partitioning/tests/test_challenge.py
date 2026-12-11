"""Tests for the hypergraph partitioning competition.

Runs under pytest, and also standalone
(`python -m competition.hypergraph_partitioning.tests.test_challenge`) so the
competition's Docker image can execute it without pytest installed.
"""

from __future__ import annotations

import numpy as np

from ...openkit.rng import instance_seed
from ..challenge import HypergraphPartitioning, stronger_solver

CHALLENGE = HypergraphPartitioning()
TRACK = CHALLENGE.tracks[0]
SEED = instance_seed(4242, TRACK.name, 0)


def _instance():
    return CHALLENGE.generate_instance(SEED, TRACK)


def test_instance_is_deterministic():
    first, second = _instance(), _instance()
    assert np.array_equal(first.net_ptr, second.net_ptr)
    assert np.array_equal(first.net_vertices, second.net_vertices)
    assert np.array_equal(first.vertex_nets, second.vertex_nets)


def test_tracks_are_distinct():
    names = [t.name for t in CHALLENGE.tracks]
    assert len(names) == len(set(names)) == 3
    shapes = {(t.params["n"], t.params["k"], t.params["epsilon"]) for t in CHALLENGE.tracks}
    assert len(shapes) == 3


def test_incidence_and_its_transpose_agree():
    for track in CHALLENGE.tracks:
        instance = CHALLENGE.generate_instance(instance_seed(7, track.name, 0), track)
        assert int(instance.net_ptr[-1]) == instance.net_vertices.size
        assert int(instance.vertex_ptr[-1]) == instance.vertex_nets.size
        assert instance.net_vertices.size == instance.vertex_nets.size
        # Every (net, vertex) pin must appear in both directions.
        forward = {
            (net, int(v))
            for net in range(instance.num_nets)
            for v in instance.net_vertices[instance.net_ptr[net] : instance.net_ptr[net + 1]]
        }
        backward = {
            (int(net), v)
            for v in range(instance.num_vertices)
            for net in instance.vertex_nets[instance.vertex_ptr[v] : instance.vertex_ptr[v + 1]]
        }
        assert forward == backward
        assert np.all(instance.net_vertices < instance.num_vertices)


def test_score_matches_a_direct_cut_count():
    instance = _instance()
    parts = CHALLENGE.baseline(instance)
    direct = sum(
        1
        for net in range(instance.num_nets)
        if np.unique(parts[instance.net_vertices[instance.net_ptr[net] : instance.net_ptr[net + 1]]]).size
        > 1
    )
    assert CHALLENGE.score(instance, parts) == float(direct)


def test_baseline_is_feasible_and_beats_a_balanced_scramble():
    instance = _instance()
    baseline = CHALLENGE.baseline(instance)
    assert CHALLENGE.verify(instance, baseline).feasible
    round_robin = np.arange(instance.num_vertices) % instance.k
    assert CHALLENGE.verify(instance, round_robin).feasible
    assert CHALLENGE.score(instance, baseline) < CHALLENGE.score(instance, round_robin)


def test_baseline_respects_balance_on_every_track():
    for track in CHALLENGE.tracks:
        instance = CHALLENGE.generate_instance(instance_seed(11, track.name, 0), track)
        parts = CHALLENGE.baseline(instance)
        sizes = np.bincount(parts, minlength=instance.k)
        assert int(sizes.max()) <= instance.max_part_size
        assert int(sizes.sum()) == instance.num_vertices


def test_stronger_solver_never_loses_to_the_baseline():
    """On the bisect track one refinement pass often already converges, so the reference
    solver ties the baseline as often as it beats it. Ties are fine; regressions are not,
    and a regression would mean `_refine` is accepting moves it scores as improvements.
    """
    for nonce in range(3):
        instance = CHALLENGE.generate_instance(instance_seed(4242, TRACK.name, nonce), TRACK)
        strong = stronger_solver(instance)
        assert CHALLENGE.verify(instance, strong).feasible
        assert CHALLENGE.score(instance, strong) <= CHALLENGE.score(instance, CHALLENGE.baseline(instance))


def test_stronger_solver_beats_baseline_on_the_harder_tracks():
    """Where the headroom the audit measures actually comes from: refining to
    convergence from several BFS roots, rather than committing to one ordering.
    """
    for track in CHALLENGE.tracks[1:]:
        instance = CHALLENGE.generate_instance(instance_seed(4242, track.name, 0), track)
        strong = stronger_solver(instance)
        assert CHALLENGE.verify(instance, strong).feasible
        assert CHALLENGE.score(instance, strong) < CHALLENGE.score(instance, CHALLENGE.baseline(instance))


def test_stronger_solver_is_deterministic():
    instance = _instance()
    assert np.array_equal(stronger_solver(instance), stronger_solver(instance))


def test_verify_rejects_the_trivial_single_part_answer():
    """Everything in one part cuts nothing, so balance is what has to stop it."""
    instance = _instance()
    verdict = CHALLENGE.verify(instance, np.zeros(instance.num_vertices, dtype=np.int64))
    assert not verdict.feasible
    assert "balance" in verdict.reason


def test_verify_rejects_a_part_one_vertex_over_the_limit():
    instance = _instance()
    limit = instance.max_part_size
    parts = np.arange(instance.num_vertices) % instance.k
    over = np.flatnonzero(parts != 0)[: limit + 1 - int((parts == 0).sum())]
    parts[over] = 0
    assert int(np.bincount(parts, minlength=instance.k).max()) == limit + 1
    assert not CHALLENGE.verify(instance, parts).feasible


def test_verify_accepts_an_empty_part_within_the_limit():
    """Balance caps part sizes from above only; leaving a part unused is legal."""
    instance = _instance()
    if instance.k < 3:
        return
    parts = np.arange(instance.num_vertices) % (instance.k - 1)
    assert CHALLENGE.verify(instance, parts).feasible


def test_verify_rejects_hostile_input_without_raising():
    instance = _instance()
    n, k = instance.num_vertices, instance.k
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
        np.full(n, k, dtype=np.int64),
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


def test_describe_instance_is_json_safe():
    described = CHALLENGE.describe_instance(_instance())
    assert set(described) == {"vertices", "nets", "pins", "k", "max_part_size"}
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
