"""Baseline submission for discrete_log_smooth.

Pohlig-Hellman decomposition, then baby-step giant-step in each prime-order subgroup, with
both chains expressed as ONE batch of oracle operations. It is a working, scoring submission
and a starting point — not a strong one.

How the protocol works
----------------------
`act(observation, memory)` is called repeatedly for one task. `memory` is a dict that
survives between steps of the same task and is cleared at `step == 0`.

`observation` carries:
    step               int    0 on the first call of a task
    order              int    the group order
    order_factors      list   its prime factorisation (public: every generic algorithm needs it)
    field_bits         int    bit length of the underlying prime field
    generator          int    an opaque HANDLE for g
    target             int    an opaque HANDLE for h = g^x
    identity           int    an opaque HANDLE for the group identity
    results            list   one entry per op in your previous batch (null if the op was rejected)
    note               str    "" or why the previous batch stopped early
    ops_spent          int    operations charged so far on this task
    ops_remaining      int    what is left of the operation budget
    steps_remaining    int    how many more calls this task allows
    max_ops_per_batch  int    cap on the length of one `ops` list

Return a dict with any of:
    {"ops": [...]}        a batch of operations, run in order
    {"answer": x}         the claimed logarithm. This SEALS the task: the counter freezes
                          and the oracle does no further work, so answer once and mean it.

An operation is one of:
    ["mul", A, B]         A * B
    ["square", A]         A * A
    ["power", A, e]       A^e, priced as the square-and-multiply you would have written

A and B are either an integer handle the oracle has issued, or the string "r<i>" naming the
output of op `i` EARLIER IN THE SAME BATCH. Back-references are what let a non-adaptive
chain run in one round trip; they are not free — every referenced op was charged when it
ran.

What is scored
--------------
The ratio of the reference solver's operation count to yours, averaged over tasks, higher
is better. An answer that does not verify scores zero for that task. Wall-clock time is a
boundary only; it is never part of the score.

Why this baseline is beatable
-----------------------------
Baby-step giant-step spends about 2*sqrt(f) operations in each subgroup, and the two
projections cost an exponentiation each. The generic lower bound per subgroup is lower, and
cycle-search methods reach it — if you can run them without spending a round trip per step.
The protocol gives you batching for a reason. The projections themselves are also not free:
there is more than one way to reach every subgroup from one pair of exponentiations.
"""

from __future__ import annotations

import math


def _bsgs_batch(g_sub, h_sub, factor, ops):
    """Append one subgroup's whole BSGS schedule to `ops`. Returns the plan to decode it."""
    m = math.isqrt(factor) + 1

    # Baby steps: g^0 (identity, free), g^1 (the handle itself, free), then a chain.
    baby_start = len(ops)
    previous = g_sub
    for _ in range(2, m):
        ops.append(["mul", previous, g_sub])
        previous = f"r{len(ops) - 1}"
    baby_end = len(ops)

    # One exponentiation for g^-m, then a chain of giant steps h * g^(-i*m).
    ops.append(["power", g_sub, (factor - m) % factor])
    gm = f"r{len(ops) - 1}"
    giant_start = len(ops)
    previous = h_sub
    for _ in range(1, m):
        ops.append(["mul", previous, gm])
        previous = f"r{len(ops) - 1}"
    giant_end = len(ops)

    return {
        "factor": factor,
        "m": m,
        "g_sub": g_sub,
        "h_sub": h_sub,
        "baby": (baby_start, baby_end),
        "giant": (giant_start, giant_end),
    }


def _decode(plan, results, identity):
    """Match the giant-step chain against the baby-step table. Returns a residue or None."""
    factor, m = plan["factor"], plan["m"]
    table = {identity: 0, plan["g_sub"]: 1}
    start, end = plan["baby"]
    for offset, value in enumerate(results[start:end]):
        if value is not None:
            table.setdefault(value, offset + 2)

    if plan["h_sub"] in table:
        return table[plan["h_sub"]] % factor
    start, end = plan["giant"]
    for offset, value in enumerate(results[start:end]):
        if value is not None and value in table:
            return ((offset + 1) * m + table[value]) % factor
    return None


def _crt(residues, moduli):
    total, product = 0, 1
    for residue, modulus in zip(residues, moduli):
        inverse = pow(product % modulus, -1, modulus)
        total += product * ((residue - total) * inverse % modulus)
        product *= modulus
    return total % product


def act(observation: dict, memory: dict) -> dict:
    step = observation["step"]
    order = observation["order"]
    factors = list(observation["order_factors"])

    if step == 0:
        if len(factors) == 1:
            # Nothing to decompose: solve in the whole group directly.
            ops = []
            memory["plans"] = [_bsgs_batch(observation["generator"], observation["target"], factors[0], ops)]
            memory["phase"] = "bsgs"
            return {"ops": ops}
        # Project g and h into each prime-order subgroup first.
        ops = []
        for factor in factors:
            exponent = order // factor
            ops.append(["power", observation["generator"], exponent])
            ops.append(["power", observation["target"], exponent])
        memory["phase"] = "project"
        return {"ops": ops}

    results = observation["results"]

    if memory.get("phase") == "project":
        ops = []
        plans = []
        for i, factor in enumerate(factors):
            g_sub, h_sub = results[2 * i], results[2 * i + 1]
            if g_sub is None or h_sub is None:
                return {"answer": 0}
            plans.append(_bsgs_batch(g_sub, h_sub, factor, ops))
        memory["plans"] = plans
        memory["phase"] = "bsgs"
        return {"ops": ops}

    if memory.get("phase") == "bsgs":
        identity = observation["identity"]
        residues = []
        for plan in memory["plans"]:
            residue = _decode(plan, results, identity)
            if residue is None:
                return {"answer": 0}
            residues.append(residue)
        if len(residues) == 1:
            return {"answer": residues[0] % order}
        return {"answer": _crt(residues, factors) % order}

    return {"answer": 0}
