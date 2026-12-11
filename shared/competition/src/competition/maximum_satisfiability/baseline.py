"""Starter submission for `maximum_satisfiability`.

Copy this file, improve `solve`, submit it. The referee imports your file and calls
`solve(instance)` once per instance, so the module must define a callable named `solve`.

What you get and what you must return:

    instance.clause_vars   (m, 3) int64   variable index of each literal
    instance.clause_signs  (m, 3) bool    True where that literal is positive
    instance.num_vars      int            number of variables, n
    instance.num_clauses   int            number of clauses, m

    return                 (n,) bool / 0-1 array — a truth value for every variable

Anything that is not a length-n 0/1 or boolean vector is rejected before scoring, and a
rejected instance counts as a loss, not as a zero you can average away.

This starter is the shipped baseline: Jeroslow-Wang greedy. It is the number you have to
beat, so read it before you replace it. The obvious direction is local search — WalkSAT,
GSAT, or a tabu walk — started from this assignment, because greedy fixes every variable
once and never reconsiders a clause it sacrificed early. Whatever you write must finish
inside the per-instance time limit printed on the competition page; an answer that
arrives late scores the same as no answer at all.
"""

from __future__ import annotations

import numpy as np


def solve(instance) -> np.ndarray:
    """Return a truth assignment for every variable in the formula."""
    num_vars = instance.num_vars
    clause_vars = instance.clause_vars
    clause_signs = instance.clause_signs

    active = np.ones(instance.num_clauses, dtype=bool)
    live = np.ones(clause_vars.shape, dtype=bool)
    assignment = np.zeros(num_vars, dtype=bool)
    assigned = np.zeros(num_vars, dtype=bool)

    flat_literals = (clause_vars * 2 + clause_signs.astype(np.int64)).reshape(-1)

    for _ in range(num_vars):
        remaining = live.sum(axis=1)
        usable = active & (remaining > 0)
        if not usable.any():
            break
        # Jeroslow-Wang weight 2^-|clause|: short clauses are urgent.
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
