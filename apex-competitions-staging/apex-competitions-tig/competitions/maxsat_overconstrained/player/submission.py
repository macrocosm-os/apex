"""Baseline submission for maxsat_overconstrained.

Majority-literal assignment: count how often each variable appears positively and how
often negatively across the whole formula, and give it whichever polarity is commoner.
One pass, no search. It is a working, scoring submission and a starting point — not a
strong one. It decides every variable from statistics of the *original* formula and never
notices that fixing one variable changes which clauses still need help.

Copy this file, beat it locally against the fixture, then submit.
"""

from __future__ import annotations

import numpy as np


def solve(observation: dict) -> list[bool]:
    """Assign every variable a truth value.

    observation:
        num_vars      int                 number of Boolean variables
        clause_vars   list[list[int]]     (m, 3) variable index of each literal
        clause_signs  list[list[bool]]    (m, 3) True when that literal is positive

    A clause is satisfied when, for some j, assignment[clause_vars[c][j]] equals
    clause_signs[c][j].

    Returns a list of num_vars truth values, one per variable, in variable order.
    """
    num_vars = int(observation["num_vars"])
    clause_vars = np.asarray(observation["clause_vars"], dtype=np.int64)
    clause_signs = np.asarray(observation["clause_signs"], dtype=bool)

    positive = np.bincount(clause_vars[clause_signs], minlength=num_vars)
    negative = np.bincount(clause_vars[~clause_signs], minlength=num_vars)
    return (positive >= negative).tolist()
