"""Tests for the capacitated vehicle routing competition.

Runs under pytest, and also standalone
(`python -m competition.capacitated_vehicle_routing.tests.test_challenge`) so the
competition's Docker image can execute it without pytest installed.
"""

from __future__ import annotations

import numpy as np

from ...openkit.rng import instance_seed
from ..challenge import CapacitatedVehicleRouting, stronger_solver

CHALLENGE = CapacitatedVehicleRouting()
TRACK = CHALLENGE.tracks[0]
SEED = instance_seed(4242, TRACK.name, 0)


def _instance():
    return CHALLENGE.generate_instance(SEED, TRACK)


def test_instance_is_deterministic():
    first, second = _instance(), _instance()
    assert np.array_equal(first.coords, second.coords)
    assert np.array_equal(first.demands, second.demands)
    assert np.array_equal(first.ready, second.ready)
    assert np.array_equal(first.due, second.due)
    assert first.horizon == second.horizon


def test_tracks_are_distinct():
    names = [t.name for t in CHALLENGE.tracks]
    assert len(names) == len(set(names)) == 3
    shapes = {(t.params["n"], t.params["layout"], t.params["capacity"]) for t in CHALLENGE.tracks}
    assert len(shapes) == 3


def test_instance_shape_is_consistent():
    instance = _instance()
    n = instance.n
    assert instance.coords.shape == (n + 1, 2)
    assert instance.demands.shape == (n + 1,)
    assert instance.distance.shape == (n + 1, n + 1)
    assert int(instance.demands[0]) == 0
    assert float(instance.service[0]) == 0.0
    # The depot's distance matrix must be symmetric and zero on the diagonal, or every
    # route cost below is quietly wrong.
    assert np.allclose(instance.distance, instance.distance.T)
    assert np.allclose(np.diag(instance.distance), 0.0)


def test_every_customer_is_servable_alone():
    """The generator lays windows over a feasible reference plan, so this must hold."""
    instance = _instance()
    singletons = [[c] for c in range(1, instance.n + 1)]
    assert CHALLENGE.verify(instance, singletons).feasible


def test_baseline_is_feasible_and_beats_the_trivial_plan():
    instance = _instance()
    baseline = CHALLENGE.baseline(instance)
    assert CHALLENGE.verify(instance, baseline).feasible
    singletons = [[c] for c in range(1, instance.n + 1)]
    assert CHALLENGE.score(instance, baseline) < CHALLENGE.score(instance, singletons)


def test_baseline_serves_every_customer_once():
    instance = _instance()
    served = sorted(c for route in CHALLENGE.baseline(instance) for c in route)
    assert served == list(range(1, instance.n + 1))


def test_stronger_solver_beats_baseline():
    instance = _instance()
    strong = stronger_solver(instance)
    assert CHALLENGE.verify(instance, strong).feasible
    assert CHALLENGE.score(instance, strong) < CHALLENGE.score(instance, CHALLENGE.baseline(instance))


def test_padded_array_form_matches_list_form():
    instance = _instance()
    routes = CHALLENGE.baseline(instance)
    width = max(len(r) for r in routes)
    padded = np.zeros((len(routes), width), dtype=np.int64)
    for i, route in enumerate(routes):
        padded[i, : len(route)] = route
    assert CHALLENGE.verify(instance, padded).feasible
    assert CHALLENGE.score(instance, padded) == CHALLENGE.score(instance, routes)


def test_verify_rejects_incomplete_and_duplicated_plans():
    instance = _instance()
    full = [c for route in CHALLENGE.baseline(instance) for c in route]
    assert not CHALLENGE.verify(instance, [full[:-1]]).feasible  # one customer dropped
    assert not CHALLENGE.verify(instance, [full, [full[0]]]).feasible  # one served twice
    assert not CHALLENGE.verify(instance, []).feasible  # nobody served
    assert not CHALLENGE.verify(instance, [[], []]).feasible


def test_verify_rejects_capacity_violation():
    instance = _instance()
    everyone = [list(range(1, instance.n + 1))]
    total = int(instance.demands.sum())
    if total > instance.capacity:
        verdict = CHALLENGE.verify(instance, everyone)
        assert not verdict.feasible
        assert "capacity" in verdict.reason or "window" in verdict.reason


def test_verify_rejects_time_window_violation():
    """Visiting customers in reverse order of their windows must break the clock."""
    instance = _instance()
    by_due = sorted(range(1, instance.n + 1), key=lambda c: -float(instance.due[c]))
    load, route, routes = 0, [], []
    for cust in by_due:
        demand = int(instance.demands[cust])
        if route and load + demand > instance.capacity:
            routes.append(route)
            route, load = [], 0
        route.append(cust)
        load += demand
    if route:
        routes.append(route)
    assert not CHALLENGE.verify(instance, routes).feasible


def test_verify_rejects_hostile_input_without_raising():
    instance = _instance()
    hostile = [
        None,
        0,
        1.5,
        True,
        "not a solution",
        b"bytes",
        {"not": "a solution"},
        {1, 2, 3},
        np.array([np.nan, np.nan]),
        np.zeros((3, 3, 3)),
        [[-1, -2, -3]],
        [list(range(10_000))],
        [[0.5, 1.5]],
        [[1, 1]],
        [[instance.n + 1]],
        [np.array([1 + 2j])],
        [np.array([np.inf])],
        [np.arange(6).astype("timedelta64[s]")],
        [np.arange(6).astype("datetime64[s]")],
        [np.array([np.iinfo(np.uint64).max], dtype=np.uint64)],
        [[[1, 2], [3, 4]]],
        [{"customer": 1}],
    ]
    for payload in hostile:
        verdict = CHALLENGE.verify(instance, payload)
        assert not verdict.feasible, f"wrongly accepted: {payload!r}"
        assert verdict.reason


def test_describe_instance_is_json_safe():
    described = CHALLENGE.describe_instance(_instance())
    assert set(described) == {"customers", "capacity", "total_demand", "horizon", "min_vehicles"}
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
