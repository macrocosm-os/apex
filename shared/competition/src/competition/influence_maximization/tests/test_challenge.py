"""Tests for the influence maximisation competition.

Runnable two ways, because the sandbox image has no pytest:

    python -m competition.influence_maximization.tests.test_challenge
    pytest shared/competition/src/competition/influence_maximization/tests/test_challenge.py
"""

from __future__ import annotations

import numpy as np

from ...openkit.rng import instance_seed
from ..baseline import solve as baseline_solve
from ..challenge import InfluenceMaximization, _reachable_count, stronger_solver

SEED = 20261211
CHALLENGE = InfluenceMaximization()


def _instance(track_name: str = "wc-1000-k10", nonce: int = 0):
    track = CHALLENGE.track_by_name(track_name)
    return CHALLENGE.generate_instance(instance_seed(SEED, track.name, nonce), track)


def test_generation_is_deterministic() -> None:
    for track in CHALLENGE.tracks:
        seed = instance_seed(SEED, track.name, 0)
        first = CHALLENGE.generate_instance(seed, track)
        second = CHALLENGE.generate_instance(seed, track)
        assert np.array_equal(first.edges, second.edges)
        assert np.allclose(first.probs, second.probs)
        assert first.samples == second.samples, "live-edge samples must be reproducible"


def test_scoring_does_not_resample() -> None:
    """The point of the fixed samples: the same seed set always scores the same."""
    inst = _instance()
    seeds = CHALLENGE.baseline(inst)
    scores = {CHALLENGE.score(inst, seeds) for _ in range(5)}
    assert len(scores) == 1

    # And the same instance rebuilt from the same seed scores it identically too.
    track = CHALLENGE.track_by_name("wc-1000-k10")
    rebuilt = CHALLENGE.generate_instance(instance_seed(SEED, track.name, 0), track)
    assert CHALLENGE.score(rebuilt, seeds) == CHALLENGE.score(inst, seeds)


def test_graph_is_simple_and_probabilities_are_valid() -> None:
    for track in CHALLENGE.tracks:
        inst = _instance(track.name)
        assert inst.m > 0
        assert np.all(inst.edges[:, 0] != inst.edges[:, 1]), "self-loop"
        packed = inst.edges[:, 0] * inst.n + inst.edges[:, 1]
        assert np.unique(packed).size == packed.size, "duplicate directed edge"
        assert inst.edges.max() < inst.n
        assert np.all((inst.probs > 0.0) & (inst.probs <= 1.0))
        assert inst.num_samples == int(track.params["samples"])


def test_worked_example_from_the_readme() -> None:
    samples = (((1, 2), (), (), ()), ((1,), (3,), (), ()))
    assert _reachable_count(samples[0], [0], 4) == 3
    assert _reachable_count(samples[1], [0], 4) == 3
    assert _reachable_count(samples[0], [1], 4) == 1
    assert _reachable_count(samples[1], [1], 4) == 2


def test_baseline_is_feasible_and_matches_the_shipped_starter() -> None:
    for track in CHALLENGE.tracks:
        inst = _instance(track.name)
        seeds = CHALLENGE.baseline(inst)
        assert CHALLENGE.verify(inst, seeds).feasible
        assert seeds.size == inst.k
        assert np.array_equal(seeds, baseline_solve(inst))
        assert CHALLENGE.score(inst, seeds) > 0.0


def test_more_seeds_never_hurt() -> None:
    """Monotonicity of the objective, which the whole greedy argument rests on."""
    inst = _instance()
    seeds = CHALLENGE.baseline(inst).tolist()
    previous = 0.0
    for size in range(1, len(seeds) + 1):
        value = CHALLENGE.score(inst, seeds[:size])
        assert value >= previous
        previous = value


def test_verifier_rejects_garbage_without_raising() -> None:
    inst = _instance()
    garbage = [
        None,
        "not a solution",
        17,
        3.5,
        {"not": "a solution"},
        list(range(10_000)),
        np.zeros((3, 3, 3)),
        np.array([np.nan, np.nan]),
        [-1, -2, -3],
        [0, 0, 1],
        [0.5, 1.5],
        [inst.n],
        np.zeros(2, dtype=complex),
        list(range(inst.k + 1)),
    ]
    for payload in garbage:
        verdict = CHALLENGE.verify(inst, payload)
        assert not verdict.feasible, f"wrongly accepted {payload!r:.40}"
        assert verdict.reason


def test_empty_seed_set_is_valid_but_worthless() -> None:
    inst = _instance()
    assert CHALLENGE.verify(inst, []).feasible
    assert CHALLENGE.score(inst, []) == 0.0
    assert CHALLENGE.score(inst, []) < CHALLENGE.score(inst, CHALLENGE.baseline(inst))


def test_stronger_solver_beats_the_baseline() -> None:
    for track in CHALLENGE.tracks:
        inst = _instance(track.name)
        base = CHALLENGE.score(inst, CHALLENGE.baseline(inst))
        strong_solution = stronger_solver(inst)
        assert CHALLENGE.verify(inst, strong_solution).feasible
        assert CHALLENGE.score(inst, strong_solution) > base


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
