"""Baseline submission for fast_matmul_2x3x3x2.

The schoolbook algorithm: one scalar multiplication per (i, j, k). It is correct, it
verifies exactly, and it is the honest floor for this problem — there is no "competent
heuristic" between schoolbook and a genuine rank decomposition. Beating it by even one
multiplication is a real result.

Copy this file, beat it locally, then submit.
"""

from __future__ import annotations


def solve(observation: dict) -> list[list[int]]:
    """Return a rank decomposition of the matrix multiplication tensor.

    observation:
        a, b, c        the shape: an (a x b) matrix times a (b x c) matrix
        naive_rank     a*b*c, the schoolbook multiplication count
        factor_length  a*b + b*c + a*c, the width of one row of the answer
        max_rank       the largest number of rows accepted
        max_coeff      the largest absolute value accepted in any entry
        restart        which restart this is, 0-based
        nonce          a round-specific integer you may seed your own RNG from

    Return an (R, factor_length) list of integer rows. Row r is `u_r | v_r | w_r`:
    `u_r` has a*b entries indexed `i*b + j`, `v_r` has b*c entries indexed `j*c + k`, and
    `w_r` has a*c entries indexed `i*c + k`. The decomposition is accepted when

        sum_r  u_r (x) v_r (x) w_r  ==  T

    exactly, in integer arithmetic, where T is the matrix multiplication tensor. The
    score is R, and lower is better.
    """
    a, b, c = observation["a"], observation["b"], observation["c"]
    rows: list[list[int]] = []
    for i in range(a):
        for j in range(b):
            for k in range(c):
                u = [0] * (a * b)
                v = [0] * (b * c)
                w = [0] * (a * c)
                u[i * b + j] = 1
                v[j * c + k] = 1
                w[i * c + k] = 1
                rows.append(u + v + w)
    return rows
