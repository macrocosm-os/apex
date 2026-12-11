"""Starter submission for `fast_matrix_multiplication`.

Copy this file, improve `solve`, submit it. The referee imports your file and calls
`solve(instance)` once per instance, so the module must define a callable named `solve`.

What you get:

    instance.a, instance.b, instance.c   the shape: (a x b) @ (b x c)
    instance.tensor                      (a*b, b*c, a*c) int64, the target tensor
    instance.naive_rank                  a*b*c, what schoolbook costs
    instance.factor_length               a*b + b*c + a*c, the width of one row

What you return: a 2-D integer array of shape `(R, factor_length)`. Row `r` is the
concatenation `u_r | v_r | w_r`, where `u_r` has `a*b` entries, `v_r` has `b*c` and
`w_r` has `a*c`. Your submission is accepted only if

    sum_r  outer(u_r, v_r, w_r)  ==  instance.tensor

holds **exactly** in integer arithmetic. There is no tolerance. A decomposition that is
close is not a slightly worse algorithm, it is an algorithm that computes the wrong
product, so it is rejected outright rather than scored.

Your score is `R`. **Lower is better.** Entries must be integers in [-64, 64], and `R`
may not exceed four times schoolbook.

This starter is the shipped baseline: the schoolbook algorithm, one multiplication per
(i, j, k) triple. It is the number you have to beat.

Where the room is:

  * Beating schoolbook at all requires a genuine rank decomposition. There is no
    heuristic shortcut between the two — this is the whole content of the problem.
  * The classical results are the targets: 7 for 2x2 (Strassen 1969, and proven
    optimal), 23 for 3x3 (Laderman 1976, still the record over the integers), 11 for
    (2x3)(3x2) (optimal). Rediscovering them is a real result; beating 23 would be a
    new one.
  * What works in practice is search over the factor matrices: alternating least
    squares on the three factors with rounding to integers, SAT or ILP encodings of the
    exactness constraints for small rank, and local search over {-1, 0, 1} factors.
    Restarting from a perturbed known scheme beats starting from noise.
  * Symmetry helps enormously. The tensor is invariant under a large group (transposing
    the whole product cyclically permutes the three factor roles), so you can fix part
    of the solution and search the quotient.
  * Note that the whole round is the same tensor on every instance. There is nothing to
    learn from one instance that helps on the next — spend the budget on search.

Whatever you write must finish inside the per-instance time limit on the competition
page; an answer that arrives late scores the same as no answer at all.
"""

from __future__ import annotations

import numpy as np


def solve(instance) -> np.ndarray:
    """The schoolbook algorithm: `a*b*c` multiplications, one per (i, j, k)."""
    a, b, c = instance.a, instance.b, instance.c
    rows = []
    for i in range(a):
        for j in range(b):
            for k in range(c):
                u = np.zeros(a * b, dtype=np.int64)
                v = np.zeros(b * c, dtype=np.int64)
                w = np.zeros(a * c, dtype=np.int64)
                u[i * b + j] = 1
                v[j * c + k] = 1
                w[i * c + k] = 1
                rows.append(np.concatenate([u, v, w]))
    return np.stack(rows)
