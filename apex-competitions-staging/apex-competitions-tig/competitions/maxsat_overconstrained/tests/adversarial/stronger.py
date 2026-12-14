"""A deliberately stronger submission, used only to measure headroom locally.

NOT shipped to miners and not part of the player image. It is a submission-shaped
`solve(observation)` so `tests/run_local.py` can drive it exactly like any other entry.

Jeroslow-Wang greedy for the start point, then WalkSAT: pick an unsatisfied clause, flip
the variable in it that breaks fewest currently-satisfied clauses, and take a random
literal instead with probability `noise` to escape local optima. Incremental occurrence
lists keep each flip proportional to the number of clauses the flipped variable touches
rather than to the whole formula.

The flip budget is sized to fit inside the referee's per-task deadline on two cores, so
the headroom it measures is headroom a miner could actually realise, not headroom bought
with unlimited compute. FLIP_BUDGET_PER_VAR is the dial.
"""

from __future__ import annotations

import numpy as np

FLIP_BUDGET_PER_VAR = 60
NOISE = 0.40


def _jw_greedy(num_vars: int, clause_vars: np.ndarray, clause_signs: np.ndarray) -> np.ndarray:
    num_clauses = clause_vars.shape[0]
    active = np.ones(num_clauses, dtype=bool)
    live = np.ones(clause_vars.shape, dtype=bool)
    assignment = np.zeros(num_vars, dtype=bool)
    assigned = np.zeros(num_vars, dtype=bool)

    flat_literals = clause_vars.reshape(-1) * 2 + clause_signs.reshape(-1).astype(np.int64)

    for _ in range(num_vars):
        remaining = live.sum(axis=1)
        usable = active & (remaining > 0)
        if not usable.any():
            break
        weights = np.where(usable, np.exp2(-remaining.astype(np.float64)), 0.0)
        flat_weights = np.repeat(weights, 3) * live.reshape(-1)
        scores = np.bincount(flat_literals, weights=flat_weights, minlength=2 * num_vars)
        scores[np.repeat(assigned, 2)] = 0.0
        best = int(np.argmax(scores))
        if scores[best] <= 0.0:
            break
        var, value = best // 2, bool(best % 2)
        assignment[var] = value
        assigned[var] = True
        occurs = clause_vars == var
        satisfies = occurs & (clause_signs == value)
        active &= ~satisfies.any(axis=1)
        live &= ~(occurs & ~satisfies)
    return assignment


def _occurrence_lists(num_vars: int, clause_vars: np.ndarray, clause_signs: np.ndarray):
    num_literals = 2 * num_vars
    literals = (clause_vars * 2 + clause_signs.astype(np.int64)).reshape(-1)
    clauses = np.repeat(np.arange(clause_vars.shape[0], dtype=np.int64), 3)
    order = np.argsort(literals, kind="stable")
    counts = np.bincount(literals, minlength=num_literals)
    offsets = np.concatenate(([0], np.cumsum(counts)))
    return clauses[order].tolist(), offsets.tolist()


def solve(observation: dict) -> list[bool]:
    num_vars = int(observation["num_vars"])
    clause_vars = np.asarray(observation["clause_vars"], dtype=np.int64)
    clause_signs = np.asarray(observation["clause_signs"], dtype=bool)

    assignment = _jw_greedy(num_vars, clause_vars, clause_signs)
    occ_list, off_list = _occurrence_lists(num_vars, clause_vars, clause_signs)
    vars_list = clause_vars.tolist()

    def counts_for(x: np.ndarray) -> np.ndarray:
        return (x[clause_vars] == clause_signs).sum(axis=1).astype(np.int64)

    true_list = counts_for(assignment).tolist()
    assign_list = assignment.tolist()
    unsat = [i for i, t in enumerate(true_list) if t == 0]
    position = {c: i for i, c in enumerate(unsat)}

    best_assignment = list(assign_list)
    best_unsat = len(unsat)
    since_improvement = 0
    restart_after = 10 * num_vars

    rng = np.random.default_rng(0)
    block = 4096
    choices = rng.random(block)
    picks = rng.integers(0, 1 << 30, size=block)
    cursor = 0

    for _ in range(FLIP_BUDGET_PER_VAR * num_vars):
        if not unsat:
            break
        if cursor >= block:
            choices = rng.random(block)
            picks = rng.integers(0, 1 << 30, size=block)
            cursor = 0
        coin = choices[cursor]
        pick = int(picks[cursor])
        cursor += 1

        clause = unsat[pick % len(unsat)]
        candidates = vars_list[clause]

        flip_var, best_break = candidates[0], None
        for var in candidates:
            lit = var * 2 + (1 if assign_list[var] else 0)
            broken = 0
            for idx in range(off_list[lit], off_list[lit + 1]):
                if true_list[occ_list[idx]] == 1:
                    broken += 1
                    if best_break is not None and broken >= best_break:
                        break
            if best_break is None or broken < best_break:
                flip_var, best_break = var, broken

        if best_break and coin < NOISE:
            flip_var = candidates[pick % 3]

        old_value = assign_list[flip_var]
        assign_list[flip_var] = not old_value

        losing = flip_var * 2 + (1 if old_value else 0)
        for idx in range(off_list[losing], off_list[losing + 1]):
            c = occ_list[idx]
            true_list[c] -= 1
            if true_list[c] == 0:
                position[c] = len(unsat)
                unsat.append(c)

        gaining = flip_var * 2 + (0 if old_value else 1)
        for idx in range(off_list[gaining], off_list[gaining + 1]):
            c = occ_list[idx]
            if true_list[c] == 0:
                i = position.pop(c)
                last = unsat.pop()
                if last != c:
                    unsat[i] = last
                    position[last] = i
            true_list[c] += 1

        if len(unsat) < best_unsat:
            best_unsat = len(unsat)
            best_assignment = list(assign_list)
            since_improvement = 0
        else:
            since_improvement += 1
            if since_improvement >= restart_after:
                # Over-constrained formulas have no satisfying assignment, so a plain walk
                # drifts away from the good region and never returns. Restarting from the
                # incumbent turns the walk into an optimiser.
                since_improvement = 0
                assign_list = list(best_assignment)
                true_list = counts_for(np.array(assign_list, dtype=bool)).tolist()
                unsat = [i for i, t in enumerate(true_list) if t == 0]
                position = {c: i for i, c in enumerate(unsat)}

    return assign_list if not unsat else best_assignment
