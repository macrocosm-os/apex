"""Baseline submission for job_shop_scheduling.

Earliest-completion dispatching under a single priority rule (most work remaining first).
Walk the clock forward; at each step every job offers its next unscheduled operation, the
offer goes to whichever eligible machine would finish it soonest, and ties among the
operations that could start earliest are broken by how much work the job has left.

It is a working, scoring submission and a starting point - not a strong one. It commits to a
machine for every operation as it goes and never revisits the choice, and on a shop where a
couple of machines are both fast and widely eligible that is exactly the mistake: the work
piles onto them and the makespan becomes their load.

Copy this file, beat it locally against the fixture, then submit.
"""

from __future__ import annotations

import numpy as np


def solve(observation: dict) -> list[list[int]]:
    """Return one [machine, start_time] pair per operation, in operation order.

    observation:
        num_jobs     int                number of jobs
        num_machines int                number of machines
        num_ops      int                total operations, labelled 0..num_ops-1
        op_ptr       list[int]          job j owns operations op_ptr[j]:op_ptr[j+1], in order
        op_job       list[int]          the job each operation belongs to
        eligible     list[list[int]]    eligible[op][machine] is 1 if op may run there
        durations    list[list[int]]    durations[op][machine], meaningless where ineligible

    A schedule is valid when every operation runs on an eligible machine, no operation
    starts before the previous operation of its own job has finished, and no machine runs
    two operations at once. A shorter makespan - the time the last operation finishes - is
    better. An invalid schedule scores zero, so check yours before you submit it.
    """
    num_jobs = int(observation["num_jobs"])
    num_machines = int(observation["num_machines"])
    num_ops = int(observation["num_ops"])
    op_ptr = np.asarray(observation["op_ptr"], dtype=np.int64)
    eligible = np.asarray(observation["eligible"], dtype=bool).reshape(num_ops, num_machines)
    durations = np.asarray(observation["durations"], dtype=np.int64).reshape(num_ops, num_machines)

    machine_free = np.zeros(num_machines, dtype=np.int64)
    job_ready = np.zeros(num_jobs, dtype=np.int64)
    next_op = op_ptr[:-1].copy()

    fastest = np.where(eligible, durations, np.iinfo(np.int64).max).min(axis=1)
    remaining = np.array(
        [int(fastest[int(op_ptr[j]) : int(op_ptr[j + 1])].sum()) for j in range(num_jobs)],
        dtype=np.int64,
    )

    schedule = np.zeros((num_ops, 2), dtype=np.int64)
    for _ in range(num_ops):
        ready = [j for j in range(num_jobs) if next_op[j] < op_ptr[j + 1]]
        if not ready:
            break

        offers = {}
        for j in ready:
            op = int(next_op[j])
            candidates = np.flatnonzero(eligible[op])
            completion = np.maximum(machine_free[candidates], job_ready[j]) + durations[op, candidates]
            machine = int(candidates[int(np.argmin(completion))])
            offers[j] = (machine, int(max(int(machine_free[machine]), int(job_ready[j]))))

        # Scheduled in time order, with the priority rule only breaking ties among the jobs
        # that could start earliest. Letting the rule select outright leaves machines idle.
        floor = min(start for _, start in offers.values())
        startable = [j for j in ready if offers[j][1] <= floor]
        job = max(startable, key=lambda j: (int(remaining[j]), -j))

        op = int(next_op[job])
        machine, start = offers[job]
        schedule[op] = (machine, start)
        end = start + int(durations[op, machine])
        machine_free[machine] = end
        job_ready[job] = end
        remaining[job] -= int(fastest[op])
        next_op[job] += 1

    return schedule.tolist()
