"""A deliberately stronger job-shop solver, used only to measure headroom locally.

Not shipped to miners and not part of either image: it exists so `tests/run_local.py` can
show how much room sits above the shipped baseline and above the referee's reference.

The reference decides assignment and sequence together, greedily, in one forward pass, and
the cost of an early choice only becomes visible much later. This solver keeps the schedule
as an explicit disjunctive graph and repairs it, using the two moves a forward dispatcher
structurally cannot make:

* **Critical-block reversal.** Two operations adjacent on the same machine and both on the
  critical path get their order swapped - the classical N1 neighbourhood, and the only way
  to shorten the longest path without touching assignment.
* **Critical reassignment.** An operation on the critical path moves to another machine it
  is allowed to use. This is the flexible half of the problem and it is what lets a schedule
  stop feeding a bottleneck.

Only operations on a longest path are considered: moving anything else cannot change the
makespan. Every budget here is an explicit iteration count, never a wall-clock check.
"""

from __future__ import annotations

import numpy as np

MAX_ITERATIONS = 120
MAX_MOVES_PER_ITERATION = 80
MAX_BALANCE_MOVES = 300
MAX_RESTARTS = 1
PERTURBATION_SIZE = 4


def _prepare(observation: dict) -> dict:
    num_ops = int(observation["num_ops"])
    num_machines = int(observation["num_machines"])
    return {
        "num_jobs": int(observation["num_jobs"]),
        "num_machines": num_machines,
        "num_ops": num_ops,
        "op_ptr": np.asarray(observation["op_ptr"], dtype=np.int64),
        "op_job": np.asarray(observation["op_job"], dtype=np.int64),
        "eligible": np.asarray(observation["eligible"], dtype=bool).reshape(num_ops, num_machines),
        "durations": np.asarray(observation["durations"], dtype=np.int64).reshape(num_ops, num_machines),
    }


def _predecessor(inst, op):
    job = int(inst["op_job"][op])
    return op - 1 if op > int(inst["op_ptr"][job]) else -1


def _machines_for(inst, op):
    return np.flatnonzero(inst["eligible"][op]).astype(np.int64)


def _makespan(inst, schedule):
    d = inst["durations"][np.arange(inst["num_ops"]), schedule[:, 0]]
    return int((schedule[:, 1] + d).max())


def _dispatch(inst, rule, assignment=None):
    num_jobs, num_ops = inst["num_jobs"], inst["num_ops"]
    durations, eligible, op_ptr = inst["durations"], inst["eligible"], inst["op_ptr"]
    machine_free = np.zeros(inst["num_machines"], dtype=np.int64)
    job_ready = np.zeros(num_jobs, dtype=np.int64)
    next_op = op_ptr[:-1].copy()
    fastest = np.where(eligible, durations, np.iinfo(np.int64).max).min(axis=1)
    remaining = np.array(
        [int(fastest[int(op_ptr[j]) : int(op_ptr[j + 1])].sum()) for j in range(num_jobs)], dtype=np.int64
    )
    schedule = np.zeros((num_ops, 2), dtype=np.int64)
    for _ in range(num_ops):
        ready = [j for j in range(num_jobs) if next_op[j] < op_ptr[j + 1]]
        if not ready:
            break
        offers = {}
        for j in ready:
            op = int(next_op[j])
            if assignment is None:
                cand = np.flatnonzero(eligible[op])
                completion = np.maximum(machine_free[cand], job_ready[j]) + durations[op, cand]
                m = int(cand[int(np.argmin(completion))])
            else:
                m = int(assignment[op])
            offers[j] = (m, int(max(int(machine_free[m]), int(job_ready[j]))))
        floor = min(s for _, s in offers.values())
        startable = [j for j in ready if offers[j][1] <= floor]
        if rule == "SPT":
            job = min(startable, key=lambda j: (int(fastest[int(next_op[j])]), j))
        elif rule == "LPT":
            job = max(startable, key=lambda j: (int(fastest[int(next_op[j])]), -j))
        else:  # MWKR
            job = max(startable, key=lambda j: (int(remaining[j]), -j))
        op = int(next_op[job])
        m, start = offers[job]
        schedule[op] = (m, start)
        end = start + int(durations[op, m])
        machine_free[m] = end
        job_ready[job] = end
        remaining[job] -= int(fastest[op])
        next_op[job] += 1
    return schedule


def _machine_orders(inst, schedule):
    machines, starts = schedule[:, 0], schedule[:, 1]
    orders = []
    for m in range(inst["num_machines"]):
        on = np.flatnonzero(machines == m)
        orders.append([int(o) for o in on[np.argsort(starts[on], kind="stable")]])
    return orders


def _decode(inst, assignment, orders):
    """Longest path on the disjunctive graph. None when the edges form a cycle."""
    num_ops = inst["num_ops"]
    preds = [[] for _ in range(num_ops)]
    indeg = np.zeros(num_ops, dtype=np.int64)
    for op in range(num_ops):
        p = _predecessor(inst, op)
        if p >= 0:
            preds[op].append(p)
            indeg[op] += 1
    for seq in orders:
        for a, b in zip(seq, seq[1:]):
            preds[b].append(a)
            indeg[b] += 1
    succ = [[] for _ in range(num_ops)]
    for op in range(num_ops):
        for p in preds[op]:
            succ[p].append(op)
    durations = inst["durations"][np.arange(num_ops), assignment]
    start = np.zeros(num_ops, dtype=np.int64)
    queue = [op for op in range(num_ops) if indeg[op] == 0]
    seen = 0
    while queue:
        op = queue.pop()
        seen += 1
        end = int(start[op]) + int(durations[op])
        for nxt in succ[op]:
            if end > start[nxt]:
                start[nxt] = end
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)
    if seen != num_ops:
        return None
    out = np.empty((num_ops, 2), dtype=np.int64)
    out[:, 0] = assignment
    out[:, 1] = start
    return out


def _critical_ops(inst, schedule):
    durations = inst["durations"][np.arange(inst["num_ops"]), schedule[:, 0]]
    starts = schedule[:, 1]
    ends = starts + durations
    machine_prev = {}
    for seq in _machine_orders(inst, schedule):
        for a, b in zip(seq, seq[1:]):
            machine_prev[b] = a
    op = int(np.argmax(ends))
    path = [op]
    while True:
        step = -1
        for cand in (_predecessor(inst, op), machine_prev.get(op, -1)):
            if cand >= 0 and int(ends[cand]) == int(starts[op]):
                step = cand
                break
        if step < 0:
            break
        path.append(step)
        op = step
    return path


def _apply_swap(inst, best, orders, earlier, later):
    m = int(best[earlier, 0])
    seq = list(orders[m])
    try:
        i, j = seq.index(earlier), seq.index(later)
    except ValueError:
        return None
    if j != i + 1:
        return None
    seq[i], seq[j] = seq[j], seq[i]
    trial = list(orders)
    trial[m] = seq
    return _decode(inst, best[:, 0].copy(), trial)


def _apply_reassign(inst, best, orders, op, machine):
    assignment = best[:, 0].copy()
    assignment[op] = machine
    trial = [[o for o in seq if o != op] for seq in orders]
    position = len(trial[machine])
    for index, other in enumerate(trial[machine]):
        if int(best[other, 1]) > int(best[op, 1]):
            position = index
            break
    trial[machine].insert(position, op)
    return _decode(inst, assignment, trial)


def _balance_assignment(inst, assignment):
    """Shift work off the most loaded machine until the heaviest load stops falling.

    Every single reassignment adds total work, because the alternative machine is slower, so
    a search that only accepts a shorter makespan sits on a plateau. Balancing on machine
    load instead of on makespan is what gets off it.
    """
    durations = inst["durations"]
    assignment = assignment.copy()
    ops_on = [list(np.flatnonzero(assignment == m)) for m in range(inst["num_machines"])]
    load = np.array(
        [int(sum(int(durations[o, m]) for o in ops_on[m])) for m in range(inst["num_machines"])],
        dtype=np.int64,
    )
    for _ in range(MAX_BALANCE_MOVES):
        heaviest = int(np.argmax(load))
        best_move, best_peak = None, int(load.max())
        for op in ops_on[heaviest]:
            for machine in _machines_for(inst, op):
                machine = int(machine)
                if machine == heaviest:
                    continue
                trial = load.copy()
                trial[heaviest] -= int(durations[op, heaviest])
                trial[machine] += int(durations[op, machine])
                if int(trial.max()) < best_peak:
                    best_move, best_peak = (int(op), machine), int(trial.max())
        if best_move is None:
            break
        op, machine = best_move
        ops_on[heaviest].remove(op)
        ops_on[machine].append(op)
        load[heaviest] -= int(durations[op, heaviest])
        load[machine] += int(durations[op, machine])
        assignment[op] = machine
    return assignment


def _local_search(inst, schedule, max_iterations):
    best = schedule
    best_makespan = _makespan(inst, best)
    for _ in range(max_iterations):
        orders = _machine_orders(inst, best)
        path = _critical_ops(inst, best)
        moves = []
        for successor, predecessor in zip(path, path[1:]):
            if int(best[successor, 0]) == int(best[predecessor, 0]):
                moves.append(("swap", predecessor, successor))
        for op in path:
            for machine in _machines_for(inst, op):
                if int(machine) != int(best[op, 0]):
                    moves.append(("move", op, int(machine)))
        improved = False
        for kind, first, second in moves[:MAX_MOVES_PER_ITERATION]:
            cand = (
                _apply_swap(inst, best, orders, first, second)
                if kind == "swap"
                else _apply_reassign(inst, best, orders, first, second)
            )
            if cand is None:
                continue
            makespan = _makespan(inst, cand)
            if makespan < best_makespan:
                best, best_makespan = cand, makespan
                improved = True
                break
        if not improved:
            break
    return best


def _perturb(inst, schedule, rng):
    current = schedule
    for _ in range(PERTURBATION_SIZE):
        orders = _machine_orders(inst, current)
        path = _critical_ops(inst, current)
        arcs = [
            (p, s)
            for s, p in zip(path, path[1:])
            if int(current[s, 0]) == int(current[p, 0])
        ]
        if not arcs:
            return None if current is schedule else current
        a, b = arcs[int(rng.integers(0, len(arcs)))]
        kicked = _apply_swap(inst, current, orders, a, b)
        if kicked is None:
            return None if current is schedule else current
        current = kicked
    return current


def solve(observation: dict, max_iterations: int = MAX_ITERATIONS, restarts: int = MAX_RESTARTS) -> list[list[int]]:
    inst = _prepare(observation)
    starts = [_dispatch(inst, rule) for rule in ("MWKR", "SPT", "LPT")]
    balanced = _balance_assignment(inst, starts[0][:, 0].copy())
    starts += [_dispatch(inst, rule, assignment=balanced) for rule in ("MWKR", "LPT")]

    # Deterministic perturbation stream: a fixed seed, not a clock and not global numpy
    # state, so the same shop always gets the same answer.
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(0xF15B)))

    best, best_makespan = starts[0], _makespan(inst, starts[0])
    for schedule in starts:
        current = _local_search(inst, schedule, max_iterations)
        if _makespan(inst, current) < best_makespan:
            best, best_makespan = current, _makespan(inst, current)
        for _ in range(restarts):
            kicked = _perturb(inst, current, rng)
            if kicked is None:
                break
            kicked = _local_search(inst, kicked, max_iterations)
            if _makespan(inst, kicked) < best_makespan:
                best, best_makespan = kicked, _makespan(inst, kicked)
            current = kicked
    return best.tolist()
