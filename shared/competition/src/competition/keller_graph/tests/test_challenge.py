"""Tests for the Keller-graph competition.

Runs under pytest, and also standalone
(`python -m competition.keller_graph.tests.test_challenge`) so the competition's Docker
image can execute it without pytest installed.
"""

from __future__ import annotations

import numpy as np

from ...openkit import Track
from ...openkit.rng import instance_seed
from ..challenge import KellerGraph, _bitset_members

CHALLENGE = KellerGraph()
TRACK = CHALLENGE.tracks[0]

#: A deliberately tiny Keller graph, so the tests can check adjacency exhaustively
#: against a direct implementation of the rule without waiting for G(6, 4).
TINY = Track(name="tiny", params={"dim": 3, "symbols": 4})


def _instance(track=TRACK):
    return CHALLENGE.generate_instance(instance_seed(4242, track.name, 0), track)


def test_instance_is_deterministic():
    first, second = _instance(TINY), _instance(TINY)
    assert np.array_equal(first.vertices, second.vertices)
    assert np.array_equal(first.adjacency, second.adjacency)


def test_vertices_enumerate_every_tuple_exactly_once():
    instance = _instance(TINY)
    assert instance.num_vertices == 4**3
    assert np.unique(instance.vertices, axis=0).shape[0] == instance.num_vertices
    assert instance.vertices.min() == 0 and instance.vertices.max() == 3
    # Vertex i must be the base-s digits of i, most significant first.
    assert tuple(instance.vertices[1 * 16 + 2 * 4 + 3]) == (1, 2, 3)


def test_adjacency_matches_the_published_rule_everywhere():
    instance = _instance(TINY)
    half = instance.symbols // 2
    for u in range(instance.num_vertices):
        neighbours = set(int(x) for x in _bitset_members(instance.adjacency[u], instance.num_vertices))
        for v in range(instance.num_vertices):
            delta = np.abs(
                instance.vertices[u].astype(np.int16) - instance.vertices[v].astype(np.int16)
            )
            expected = bool((delta != 0).sum() >= 2 and (delta == half).any())
            assert (v in neighbours) == expected, (u, v)


def test_adjacency_is_symmetric_and_loop_free_and_regular():
    instance = _instance(TINY)
    degrees = np.bitwise_count(instance.adjacency).sum(axis=1)
    assert len(set(int(d) for d in degrees)) == 1
    assert int(degrees[0]) == instance.degree
    for u in range(instance.num_vertices):
        row = _bitset_members(instance.adjacency[u], instance.num_vertices)
        assert u not in set(int(x) for x in row)
        for v in row:
            assert u in set(int(x) for x in _bitset_members(instance.adjacency[v], instance.num_vertices))


def test_tracks_are_distinct():
    params = {(t.params["dim"], t.params["symbols"]) for t in CHALLENGE.tracks}
    assert len(params) == len(CHALLENGE.tracks) == 3


def test_baseline_is_a_clique_on_every_track():
    for track in CHALLENGE.tracks:
        instance = _instance(track)
        clique = CHALLENGE.baseline(instance)
        assert CHALLENGE.verify(instance, clique).feasible
        assert CHALLENGE.score(instance, clique) == float(clique.size)
        assert clique.size >= 2


def test_verify_rejects_a_set_that_is_not_a_clique():
    instance = _instance(TINY)
    clique = [int(x) for x in CHALLENGE.baseline(instance)]
    neighbours = set(
        int(x) for x in _bitset_members(instance.adjacency[clique[0]], instance.num_vertices)
    )
    intruder = next(v for v in range(instance.num_vertices) if v not in neighbours and v != clique[0])
    verdict = CHALLENGE.verify(instance, np.array(sorted(set(clique) | {intruder})))
    assert not verdict.feasible
    assert "not adjacent" in verdict.reason


def test_indicator_vector_and_index_list_agree():
    instance = _instance(TINY)
    clique = CHALLENGE.baseline(instance)
    mask = np.zeros(instance.num_vertices, dtype=np.int64)
    mask[clique] = 1
    assert CHALLENGE.verify(instance, mask).feasible
    assert CHALLENGE.score(instance, mask) == CHALLENGE.score(instance, clique)
    # Order must not matter.
    shuffled = clique[::-1].copy()
    assert CHALLENGE.score(instance, shuffled) == CHALLENGE.score(instance, clique)


def test_verifier_rejects_hostile_input_without_raising():
    instance = _instance(TINY)
    v = instance.num_vertices
    hostile = [
        None,
        "not a solution",
        5,
        {"not": "a solution"},
        np.zeros((3, 3, 3)),
        np.array(5),
        [-1, -2, -3],
        [v, v + 1],
        list(range(10_000)),
        np.array([np.nan, np.nan]),
        np.array([np.inf, -np.inf]),
        np.array([1, 2, 3], dtype="timedelta64[s]"),
        np.array(["2026-01-01", "2026-01-02"], dtype="datetime64[D]"),
        np.array([1 + 2j, 3 + 4j]),
        np.array([object(), object()], dtype=object),
        np.array([np.iinfo(np.uint64).max], dtype=np.uint64),
        [[1, 2], [3], [4, 5, 6]],
        (i for i in range(10)),
        [None, None, None],
        [0.5, 1.5],
        [3, 3, 3],
    ]
    for payload in hostile:
        verdict = CHALLENGE.verify(instance, payload)
        assert not verdict.feasible, f"wrongly accepted: {payload!r}"
        assert verdict.reason


def test_describe_instance_is_json_safe():
    described = CHALLENGE.describe_instance(_instance(TINY))
    assert set(described) == {"dim", "symbols", "num_vertices", "degree"}
    assert all(isinstance(value, int) for value in described.values())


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
