"""Starter submission for `job_shop_scheduling`.

Copy this file, improve `solve`, submit it. The referee imports your file and calls
`solve(instance)` once per instance, so the module must define a callable named `solve`.

What you get:

    instance.num_jobs           int
    instance.num_ops            int    operations are numbered 0 .. num_ops - 1
    instance.num_machines       int
    instance.op_ptr             (num_jobs + 1,) int64; job j owns ops op_ptr[j]:op_ptr[j+1]
    instance.op_job             (num_ops,) int64, the job each operation belongs to
    instance.eligible           (num_ops, num_machines) bool
    instance.durations          (num_ops, num_machines) int64 — meaningless where ineligible
    instance.machines_for(op)   the machines operation `op` may run on
    instance.predecessor(op)    the operation that must finish first, or -1

Operations within a job are numbered consecutively and run in that order.

What you return: a `(num_ops, 2)` int array. Row `op` is `(machine, start_time)`.
Your score is the makespan — the latest finishing time of any operation.
**Lower is better.**

A schedule is INFEASIBLE, and scores nothing at all, if any operation is placed on a
machine it is not eligible for, if any operation starts before its job's previous
operation has finished, or if any machine is asked to run two operations at once. There
is no partial credit.

This starter is the shipped baseline: earliest-completion dispatching under three
priority rules, keeping the best of the three. Read it before you replace it — in
particular read the comment about scheduling in *time* order rather than in priority
order, which is worth more than the choice of rule.

Where the room is, and where it is not:

  * **Do not buy it with compute.** Re-running dispatching with randomised tie-breaks is
    the obvious way to spend more cycles, and it is measured: best-of-nine randomised
    dispatches does not beat this baseline at all on these tracks, and best-of-120 beats
    it by about 3%. The gap to a real local search is two to three times that. This is
    not a competition you win by restarting.
  * **The bottleneck is the point.** Two or three machines are both the fastest and
    eligible for most operations. Earliest-completion dispatching sends work to whatever
    finishes it soonest, which means those machines, and the makespan then equals their
    load. Resequencing cannot fix that — the work has to move.
  * Moving it costs you. Every reassignment puts an operation on a slower machine, so
    total processing time goes *up* and the makespan usually goes up too, at first. A
    search that only accepts a shorter makespan will never make the first move. Balance
    on **machine load**, then recover the lost time by resequencing.
  * Once the load is balanced, work on the **critical path** — the chain of operations
    that fixes the makespan. Nothing off it matters. The classical move is to reverse
    two operations that are adjacent on the same machine and both critical.
  * Keep the schedule as a graph (job edges plus machine-sequence edges) and recompute
    start times by longest path. It is much faster than rebuilding a schedule from
    scratch after every move, and it tells you when a move has created a cycle, which
    is not a schedule at all.
  * A plain descent stops early. Kick it — a few random critical reversals, accepted
    even when they hurt — and descend again.

Whatever you write must finish inside the per-instance time limit on the competition
page; an answer that arrives late scores the same as no answer at all.
"""

from __future__ import annotations

import numpy as np

#: The priority rules tried, best schedule kept.
RULES = ("MWKR", "SPT", "LPT")


def _dispatch(instance, rule: str) -> np.ndarray:
    num_jobs, num_ops = instance.num_jobs, instance.num_ops
    durations, eligible, op_ptr = instance.durations, instance.eligible, instance.op_ptr

    machine_free = np.zeros(instance.num_machines, dtype=np.int64)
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

        # Each ready job's best offer: the eligible machine that finishes its next
        # operation soonest, and when that operation would start.
        offers = {}
        for j in ready:
            op = int(next_op[j])
            candidates = np.flatnonzero(eligible[op])
            completion = (
                np.maximum(machine_free[candidates], job_ready[j]) + durations[op, candidates]
            )
            machine = int(candidates[int(np.argmin(completion))])
            offers[j] = (machine, int(max(int(machine_free[machine]), int(job_ready[j]))))

        # Scheduled in time order, with the priority rule only breaking ties among the
        # operations that could start earliest. Letting the rule choose outright leaves
        # machines standing idle waiting for one particular job, and that costs far more
        # than any rule choice gains — it is the single biggest mistake in a hand-rolled
        # dispatcher.
        floor = min(start for _, start in offers.values())
        startable = [j for j in ready if offers[j][1] <= floor]

        if rule == "MWKR":
            job = max(startable, key=lambda j: (int(remaining[j]), -j))
        elif rule == "SPT":
            job = min(startable, key=lambda j: (int(fastest[int(next_op[j])]), j))
        else:  # LPT
            job = max(startable, key=lambda j: (int(fastest[int(next_op[j])]), -j))

        op = int(next_op[job])
        machine, start = offers[job]
        schedule[op] = (machine, start)
        end = start + int(durations[op, machine])
        machine_free[machine] = end
        job_ready[job] = end
        remaining[job] -= int(fastest[op])
        next_op[job] += 1
    return schedule


def _makespan(instance, schedule: np.ndarray) -> int:
    durations = instance.durations[np.arange(instance.num_ops), schedule[:, 0]]
    return int((schedule[:, 1] + durations).max())


def solve(instance) -> np.ndarray:
    """Earliest-completion dispatching under three priority rules; best of three."""
    best, best_makespan = None, np.inf
    for rule in RULES:
        schedule = _dispatch(instance, rule)
        makespan = _makespan(instance, schedule)
        if makespan < best_makespan:
            best, best_makespan = schedule, makespan
    return best
