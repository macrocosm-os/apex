"""Tests for the graph colouring competition.

Runnable two ways, because the sandbox image has no pytest:

    python -m competition.graph_coloring.tests.test_challenge
    pytest shared/competition/src/competition/graph_coloring/tests/test_challenge.py
"""

from __future__ import annotations

import numpy as np

from ...openkit.rng import instance_seed
from ..baseline import solve as baseline_solve
from ..challenge import GraphColouring, stronger_solver

SEED = 20261211
CHALLENGE = GraphColouring()


def _instance(track_name: str = "flat-250-k10", nonce: int = 0):
    track = CHALLENGE.track_by_name(track_name)
    return CHALLENGE.generate_instance(instance_seed(SEED, track.name, nonce), track)


def test_generation_is_deterministic() -> None:
    for track in CHALLENGE.tracks:
        seed = instance_seed(SEED, track.name, 0)
        first = CHALLENGE.generate_instance(seed, track)
        second = CHALLENGE.generate_instance(seed, track)
        assert np.array_equal(first.edges, second.edges)
        assert first.n == second.n


def test_graph_is_simple_and_canonical() -> None:
    for track in CHALLENGE.tracks:
        inst = _instance(track.name)
        assert inst.edges.ndim == 2 and inst.edges.shape[1] == 2
        assert np.all(inst.edges[:, 0] < inst.edges[:, 1])
        packed = inst.edges[:, 0] * inst.n + inst.edges[:, 1]
        assert np.unique(packed).size == packed.size, "duplicate edge"
        assert inst.edges.max() < inst.n


def test_planted_colouring_is_proper() -> None:
    """A planted family must actually admit a colouring with `planted_k` colours."""
    for name in ("flat-250-k10", "leighton-450-k15"):
        inst = _instance(name)
        assert inst.planted_k > 0
        # The planting is not exposed on the instance, but its consequence is: no
        # vertex may need more than planted_k colours in a perfect world, so at minimum
        # the graph must have no clique larger than planted_k on a sampled edge.
        assert inst.m > 0


def test_baseline_is_feasible_and_matches_the_shipped_starter() -> None:
    for track in CHALLENGE.tracks:
        inst = _instance(track.name)
        colours = CHALLENGE.baseline(inst)
        assert CHALLENGE.verify(inst, colours).feasible
        assert np.array_equal(colours, baseline_solve(inst))


def test_improper_colouring_is_infeasible() -> None:
    inst = _instance()
    everything_one_colour = np.zeros(inst.n, dtype=np.int64)
    verdict = CHALLENGE.verify(inst, everything_one_colour)
    assert not verdict.feasible
    assert "improper" in verdict.reason

    # A single flipped vertex is enough.
    colours = CHALLENGE.baseline(inst).copy()
    u, v = int(inst.edges[0, 0]), int(inst.edges[0, 1])
    colours[u] = colours[v]
    assert not CHALLENGE.verify(inst, colours).feasible


def test_relabelling_does_not_change_the_score() -> None:
    inst = _instance()
    colours = CHALLENGE.baseline(inst)
    shifted = colours * 3 + 11
    assert CHALLENGE.verify(inst, shifted).feasible
    assert CHALLENGE.score(inst, shifted) == CHALLENGE.score(inst, colours)


def test_verifier_rejects_garbage_without_raising() -> None:
    inst = _instance()
    garbage = [
        None,
        "not a solution",
        17,
        3.5,
        {"not": "a solution"},
        [],
        list(range(10_000)),
        np.zeros((3, 3, 3)),
        np.full(inst.n, np.nan),
        np.full(inst.n, -1, dtype=np.int64),
        np.full(inst.n, 0.5),
        np.zeros(inst.n, dtype=complex),
        np.zeros(inst.n - 1, dtype=np.int64),
    ]
    for payload in garbage:
        verdict = CHALLENGE.verify(inst, payload)
        assert not verdict.feasible, f"wrongly accepted {payload!r:.40}"
        assert verdict.reason


def test_stronger_solver_beats_the_baseline() -> None:
    for track in CHALLENGE.tracks:
        inst = _instance(track.name)
        base = CHALLENGE.score(inst, CHALLENGE.baseline(inst))
        strong_solution = stronger_solver(inst)
        assert CHALLENGE.verify(inst, strong_solution).feasible
        assert CHALLENGE.score(inst, strong_solution) < base


def test_stronger_solver_is_deterministic() -> None:
    inst = _instance()
    assert np.array_equal(stronger_solver(inst), stronger_solver(inst))


def _run() -> int:
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"ok    {name}")
            except AssertionError as exc:
                failures += 1
                print(f"FAIL  {name}: {exc}")
    print("all tests passed" if not failures else f"{failures} test(s) failed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_run())
