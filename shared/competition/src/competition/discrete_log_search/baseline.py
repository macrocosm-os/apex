"""Miner-facing starter for the discrete logarithm search competition.

Submit a file that defines `solve(instance)` and returns the logarithm `x` with
`g^x == h`. This file is a working submission exactly as it stands: it is the shipped
baseline — Pohlig-Hellman decomposition with Pollard rho and Floyd cycle detection —
and it is the score you have to beat.

Run it locally with:

    cd shared/competition/src
    python -m competition.discrete_log_search.harness evaluate \\
        --submission competition/discrete_log_search/baseline.py --seed 1

What you are given per instance:

    instance.oracle         the only way to touch the group (see below)
    instance.order          the order of the group
    instance.order_factors  its prime factorisation
    instance.expected_ops   roughly what a textbook walk costs here
    instance.budget         the hard cap; exceed it and the instance is infeasible

The oracle:

    oracle.generator()      handle of g                        free
    oracle.target()         handle of h = g^x                  free
    oracle.identity()       handle of the identity             free
    oracle.mul(a, b)        multiply                           1 operation
    oracle.square(a)        square                             1 operation
    oracle.power(a, e)      square-and-multiply                charged per step
    oracle.ops              operations spent so far            free
    oracle.order            the group order                    free

Handles are opaque integers. Two handles are equal exactly when the elements are equal,
which is how you detect that two walks have met, and `handle % 3` is a serviceable
pseudo-random partition of the group. You cannot multiply handles yourself: the modulus
is not published.

**You are scored on operations, not on time.** A correct answer that cost fewer
operations wins; an answer that does not satisfy `g^x == h` is rejected outright and
scores as infeasible for that instance.

Where the gains are:
  * Floyd's cycle detection costs three walk evaluations per step and observes only one
    kind of collision. Brent's costs one, and distinguished-point methods fewer still.
  * The branch function, the number of branches, and the starting point all move the
    constant in front of sqrt(q). The textbook three-branch walk is not optimal.
  * On the smooth track, how you split effort between the two subgroups is yours to
    choose. The baseline treats them identically.
  * `oracle.power` is charged honestly, so a projection you can avoid is operations you
    keep.
"""

from __future__ import annotations


def _invert(value: int, modulus: int):
    try:
        return pow(value % modulus, -1, modulus)
    except ValueError:
        return None


def _crt(residues, moduli) -> int:
    total, product = 0, 1
    for residue, modulus in zip(residues, moduli):
        inverse = _invert(product, modulus)
        shift = (residue - total) * inverse % modulus
        total += product * shift
        product *= modulus
    return total % product


def _isqrt(value: int) -> int:
    root = int(value**0.5)
    while root * root > value:
        root -= 1
    while (root + 1) * (root + 1) <= value:
        root += 1
    return root


def _step(oracle, factor, g, h, state):
    element, a, b = state
    branch = element % 3
    if branch == 0:
        return oracle.mul(element, g), (a + 1) % factor, b
    if branch == 1:
        return oracle.square(element), (2 * a) % factor, (2 * b) % factor
    return oracle.mul(element, h), a, (b + 1) % factor


def _rho(oracle, g, h, factor):
    """Pollard rho with Floyd cycle detection inside a prime-order subgroup."""
    if factor == 1:
        return 0
    cap = 20 * _isqrt(factor) + 64
    for attempt in range(8):
        a = (1 + 7919 * attempt) % factor
        b = (1 + 104_729 * attempt) % factor
        start = (oracle.mul(oracle.power(g, a), oracle.power(h, b)), a, b)
        slow = fast = start
        for _ in range(cap):
            slow = _step(oracle, factor, g, h, slow)
            fast = _step(oracle, factor, g, h, _step(oracle, factor, g, h, fast))
            if slow[0] == fast[0]:
                denominator = (fast[2] - slow[2]) % factor
                inverse = _invert(denominator, factor) if denominator else None
                if inverse is not None:
                    return (slow[1] - fast[1]) * inverse % factor
                break
    raise RuntimeError("rho failed to find a usable collision")


def solve(instance) -> int:
    """Pohlig-Hellman over the known factorisation, Pollard rho inside each subgroup."""
    oracle = instance.oracle
    order = instance.order
    factors = list(instance.order_factors)

    if len(factors) == 1:
        return _rho(oracle, oracle.generator(), oracle.target(), factors[0]) % order

    residues = []
    for factor in factors:
        exponent = order // factor
        sub_g = oracle.power(oracle.generator(), exponent)
        sub_h = oracle.power(oracle.target(), exponent)
        residues.append(_rho(oracle, sub_g, sub_h, factor) % factor)
    return _crt(residues, factors) % order
