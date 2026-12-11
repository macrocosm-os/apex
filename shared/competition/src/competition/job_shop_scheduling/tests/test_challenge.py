"""Tests for the flexible job shop scheduling competition.

Runs under pytest, and also standalone
(`python -m competition.job_shop_scheduling.tests.test_challenge`) so the competition's
Docker image can execute it without pytest installed.
"""

from __future__ import annotations

import numpy as np

from ...openkit.rng import instance_seed
from ..challenge import MAX_START, JobShopScheduling, stronger_solver

CHALLENGE = JobShopScheduling()
TRACK = CHALLENGE.tracks[0]
SEED = instance_seed(4242, TRACK.name, 0)


def _instance():
    return CHALLENGE.generate_instance(SEED, TRACK)


def test_instance_is_deterministic():
    first, second = _instance(), _instance()
    assert np.array_equal(first.durations, second.durations)
    assert np.array_equal(first.eligible, second.eligible)
    assert np.array_equal(first.op_ptr, second.op_ptr)


def test_minimisation_direction_is_declared():
    assert CHALLENGE.higher_is_better is False


def test_tracks_are_distinct():
    names = [t.name for t in CHALLENGE.tracks]
    assert len(names) == len(set(names)) == 3
    shapes = {
        (t.params["num_jobs"], t.params["num_machines"], t.params["flexibility"])
        for t in CHALLENGE.tracks
    }
    assert len(shapes) == 3


def test_every_track_is_well_formed_and_schedulable():
    for track in CHALLENGE.tracks:
        instance = CHALLENGE.generate_instance(instance_seed(7, track.name, 0), track)
        assert instance.num_ops == instance.num_jobs * int(track.params["ops_per_job"])
        assert instance.durations.shape == (instance.num_ops, instance.num_machines)
        assert np.all(instance.durations > 0)  # no zero-length operations
        # Every operation must have somewhere to run, or no feasible schedule exists.
        assert np.all(instance.eligible.sum(axis=1) >= 1)
        # Job chains must be contiguous and in order.
        assert np.array_equal(instance.op_ptr, np.sort(instance.op_ptr))
        assert int(instance.op_ptr[-1]) == instance.num_ops


def test_predecessor_marks_job_boundaries():
    instance = _instance()
    for job in range(instance.num_jobs):
        first = int(instance.op_ptr[job])
        last = int(instance.op_ptr[job + 1]) - 1
        assert instance.predecessor(first) == -1
        assert instance.predecessor(last) == last - 1


def test_bottleneck_machines_really_are_hot():
    """The mechanism the whole competition rests on, checked directly."""
    for track in CHALLENGE.tracks:
        instance = CHALLENGE.generate_instance(instance_seed(7, track.name, 0), track)
        hot = int(track.params["bottleneck_machines"])
        eligibility = instance.eligible.sum(axis=0)
        # The hot machines must be eligible for far more work than the cold ones, or the
        # instance is just a uniform flexible job shop and the baseline is near-optimal.
        assert eligibility[:hot].min() > eligibility[hot:].max()
        # ...and they must be faster, which is what draws the greedy rule onto them.
        assert instance.durations[:, :hot].mean() < instance.durations[:, hot:].mean()


def test_score_is_the_makespan():
    instance = _instance()
    schedule = CHALLENGE.baseline(instance)
    durations = instance.durations[np.arange(instance.num_ops), schedule[:, 0]]
    assert CHALLENGE.score(instance, schedule) == float((schedule[:, 1] + durations).max())


def test_baseline_is_feasible_and_respects_the_lower_bound():
    instance = _instance()
    schedule = CHALLENGE.baseline(instance)
    verdict = CHALLENGE.verify(instance, schedule)
    assert verdict.feasible, verdict.reason
    bound = CHALLENGE.describe_instance(instance)["job_chain_lower_bound"]
    assert CHALLENGE.score(instance, schedule) >= bound


def test_baseline_beats_scheduling_everything_end_to_end():
    """A real algorithm: it must beat running every operation one after another."""
    instance = _instance()
    schedule = np.zeros((instance.num_ops, 2), dtype=np.int64)
    clock = 0
    for op in range(instance.num_ops):
        machine = int(instance.machines_for(op)[0])
        schedule[op] = (machine, clock)
        clock += int(instance.durations[op, machine])
    assert CHALLENGE.verify(instance, schedule).feasible
    assert CHALLENGE.score(instance, CHALLENGE.baseline(instance)) < CHALLENGE.score(
        instance, schedule
    )


def test_precedence_violation_is_infeasible():
    instance = _instance()
    schedule = CHALLENGE.baseline(instance).copy()
    # Drag the second operation of job 0 back to time zero, under its predecessor.
    second = int(instance.op_ptr[0]) + 1
    schedule[second, 1] = 0
    verdict = CHALLENGE.verify(instance, schedule)
    assert not verdict.feasible
    assert "same job" in verdict.reason


def test_machine_capacity_violation_is_infeasible():
    instance = _instance()
    schedule = CHALLENGE.baseline(instance).copy()
    machine = int(schedule[0, 0])
    on_machine = np.flatnonzero(schedule[:, 0] == machine)
    assert on_machine.size >= 2
    # Two operations on one machine at the same instant.
    schedule[on_machine[1], 1] = schedule[on_machine[0], 1]
    # ...but keep precedence intact so the capacity check is what fires.
    victim = int(on_machine[1])
    prev = instance.predecessor(victim)
    if prev >= 0:
        schedule[prev, 1] = 0
        schedule[prev, 0] = schedule[prev, 0]
    verdict = CHALLENGE.verify(instance, schedule)
    assert not verdict.feasible
    assert verdict.reason


def test_ineligible_machine_is_infeasible():
    instance = _instance()
    schedule = CHALLENGE.baseline(instance).copy()
    for op in range(instance.num_ops):
        banned = np.flatnonzero(~instance.eligible[op])
        if banned.size:
            schedule[op, 0] = int(banned[0])
            break
    verdict = CHALLENGE.verify(instance, schedule)
    assert not verdict.feasible
    assert "cannot run on machine" in verdict.reason


def test_stronger_solver_beats_baseline_on_every_track():
    for track in CHALLENGE.tracks:
        instance = CHALLENGE.generate_instance(instance_seed(99, track.name, 0), track)
        strong = stronger_solver(instance)
        verdict = CHALLENGE.verify(instance, strong)
        assert verdict.feasible, verdict.reason
        assert CHALLENGE.score(instance, strong) < CHALLENGE.score(
            instance, CHALLENGE.baseline(instance)
        )


def test_stronger_solver_is_deterministic():
    instance = _instance()
    assert np.array_equal(stronger_solver(instance), stronger_solver(instance))


def test_verify_rejects_hostile_input_without_raising():
    instance = _instance()
    ops = instance.num_ops
    good = CHALLENGE.baseline(instance)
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
        np.zeros((ops, 3), dtype=np.int64),
        np.zeros((ops - 1, 2), dtype=np.int64),
        np.zeros(ops, dtype=np.int64),
        np.zeros((3, 3, 3)),
        np.array(5),
        np.full((ops, 2), np.nan),
        np.full((ops, 2), np.inf),
        np.full((ops, 2), 0.5),
        np.full((ops, 2), -1, dtype=np.int64),
        np.full((ops, 2), MAX_START + 1, dtype=np.int64),
        np.zeros((ops, 2), dtype=np.complex128),
        np.zeros((ops, 2), dtype=np.int64).astype("timedelta64[s]"),
        np.zeros((ops, 2), dtype=np.int64).astype("datetime64[s]"),
        np.full((ops, 2), np.iinfo(np.uint64).max, dtype=np.uint64),
        np.array([[object(), object()]] * ops, dtype=object),
        np.zeros((ops, 2), dtype="U3"),
        [[1, 2], [3], [4, 5, 6]],
        list(range(10_000)),
        (i for i in range(10)),
        # Well-shaped but with an out-of-range machine index.
        np.column_stack([np.full(ops, instance.num_machines), good[:, 1]]),
    ]
    for payload in hostile:
        verdict = CHALLENGE.verify(instance, payload)
        assert not verdict.feasible, f"wrongly accepted: {payload!r}"
        assert verdict.reason


def test_float_encoding_of_a_valid_schedule_is_accepted():
    """Rejecting a correct answer over its spelling would waste a submission fee."""
    instance = _instance()
    schedule = CHALLENGE.baseline(instance)
    as_float = schedule.astype(np.float64)
    assert CHALLENGE.verify(instance, as_float).feasible
    assert CHALLENGE.score(instance, as_float) == CHALLENGE.score(instance, schedule)


def test_delaying_everything_stays_feasible_but_scores_worse():
    """Idle time is legal; it just costs you. Feasibility is not the objective."""
    instance = _instance()
    schedule = CHALLENGE.baseline(instance)
    delayed = schedule.copy()
    delayed[:, 1] += 100
    assert CHALLENGE.verify(instance, delayed).feasible
    assert CHALLENGE.score(instance, delayed) > CHALLENGE.score(instance, schedule)


def test_describe_instance_is_json_safe():
    described = CHALLENGE.describe_instance(_instance())
    assert set(described) == {
        "jobs",
        "operations",
        "machines",
        "mean_flexibility",
        "job_chain_lower_bound",
    }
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
