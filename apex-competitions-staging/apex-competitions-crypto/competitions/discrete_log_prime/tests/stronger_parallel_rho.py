"""Headroom probe: parallel Pollard rho with pooled collision detection. Not shipped.

This is the competition's evidence that the baseline leaves algorithmic room, and that the
room is ALGORITHMIC rather than budgetary — it spends strictly fewer group operations than
baby-step giant-step on the same groups, not more of them.

Why it fits the protocol. A rho walk is adaptive: the next multiplier depends on the handle
you just got back, so one walk costs one round trip per step and is unusable here. W walks
run in lockstep cost one round trip per step for ALL of them, and the birthday bound is over
the pooled point set, so the operation count is the single-walk count while the round-trip
count falls by a factor of W. The player keeps every point it has seen in a dict, so no
distinguished-point machinery is needed.

Cost per prime-order subgroup of size f:
    ~1.25*sqrt(f) walk steps (1 operation each)
    + W-1 operations to lay out the starting points
    + 3R operations to build R independent walk multipliers
versus baby-step giant-step's 2*sqrt(f). The multiplier and start overhead is the obvious
next thing to shave.
"""

from __future__ import annotations

import math
import random

#: Walk multipliers. Each is g^u * h^v with u, v drawn independently — NOT powers of a
#: single element, which would make every collision yield the same degenerate relation.
R = 8


def _width(factor: int) -> int:
    """How many walks to run in lockstep. Trades round trips against overshoot."""
    root = math.isqrt(factor)
    return max(32, min(512, root // 8))


def _setup_ops(g_sub, h_sub, factor, rng):
    ops = []
    exponents = []
    for _ in range(R):
        u = rng.randrange(1, factor)
        v = rng.randrange(1, factor)
        exponents.append((u, v))
        ops.append(["power", g_sub, u])
        ops.append(["power", h_sub, v])
        ops.append(["mul", f"r{len(ops) - 2}", f"r{len(ops) - 1}"])
    multiplier_slots = [3 * i + 2 for i in range(R)]

    width = _width(factor)
    start_slots = []
    previous = g_sub
    for _ in range(1, width):
        ops.append(["mul", previous, g_sub])
        previous = f"r{len(ops) - 1}"
        start_slots.append(len(ops) - 1)
    return ops, exponents, multiplier_slots, start_slots, width


def _begin_subgroup(state, observation, memory):
    rng = random.Random(0xA9E7 + state["index"])
    ops, exponents, mslots, sslots, width = _setup_ops(state["g_sub"], state["h_sub"], state["factor"], rng)
    state.update(
        exponents=exponents,
        multiplier_slots=mslots,
        start_slots=sslots,
        width=width,
        phase="setup",
        seen={},
        points=[],
        spent=0,
        cap=8 * math.isqrt(state["factor"]) + 1024,
    )
    return {"ops": ops}


def _after_setup(state, results):
    multipliers = [results[i] for i in state["multiplier_slots"]]
    if any(m is None for m in multipliers):
        return None
    state["multipliers"] = multipliers
    # Walk j starts at g^(j+1): exponent pair (j+1, 0).
    points = [(state["g_sub"], 1, 0)]
    for offset, slot in enumerate(state["start_slots"]):
        if results[slot] is None:
            break
        points.append((results[slot], offset + 2, 0))
    state["points"] = points
    for handle, a, b in points:
        state["seen"].setdefault(handle, (a, b))
    state["phase"] = "walk"
    return _walk_ops(state)


def _walk_ops(state):
    ops = []
    plan = []
    for handle, a, b in state["points"]:
        branch = handle % R
        u, v = state["exponents"][branch]
        ops.append(["mul", handle, state["multipliers"][branch]])
        plan.append(((a + u) % state["factor"], (b + v) % state["factor"]))
    state["plan"] = plan
    state["spent"] += len(ops)
    return {"ops": ops}


def _absorb(state, results):
    """Fold one batch of walk results in, looking for a usable collision."""
    factor = state["factor"]
    points = []
    for (a, b), handle in zip(state["plan"], results):
        if handle is None:
            continue
        previous = state["seen"].get(handle)
        if previous is not None:
            a2, b2 = previous
            denominator = (b2 - b) % factor
            if denominator:
                try:
                    inverse = pow(denominator, -1, factor)
                except ValueError:  # pragma: no cover - factor is prime
                    inverse = None
                if inverse is not None:
                    return (a - a2) * inverse % factor, []
        else:
            state["seen"][handle] = (a, b)
        points.append((handle, a, b))
    return None, points


def act(observation: dict, memory: dict) -> dict:
    order = observation["order"]
    factors = list(observation["order_factors"])

    if observation["step"] == 0:
        memory["residues"] = []
        memory["index"] = 0
        if len(factors) == 1:
            memory["state"] = {"index": 0, "factor": factors[0],
                               "g_sub": observation["generator"], "h_sub": observation["target"]}
            return _begin_subgroup(memory["state"], observation, memory)
        ops = []
        for factor in factors:
            exponent = order // factor
            ops.append(["power", observation["generator"], exponent])
            ops.append(["power", observation["target"], exponent])
        memory["phase"] = "project"
        return {"ops": ops}

    results = observation["results"]

    if memory.get("phase") == "project":
        projections = []
        for i in range(len(factors)):
            g_sub, h_sub = results[2 * i], results[2 * i + 1]
            if g_sub is None or h_sub is None:
                return {"answer": 0}
            projections.append((g_sub, h_sub))
        memory["projections"] = projections
        memory.pop("phase")
        g_sub, h_sub = projections[0]
        memory["state"] = {"index": 0, "factor": factors[0], "g_sub": g_sub, "h_sub": h_sub}
        return _begin_subgroup(memory["state"], observation, memory)

    state = memory.get("state")
    if state is None:
        return {"answer": 0}

    if state["phase"] == "setup":
        action = _after_setup(state, results)
        if action is None:
            return {"answer": 0}
        return action

    residue, points = _absorb(state, results)
    if residue is None:
        state["points"] = points
        if points and state["spent"] < state["cap"] and observation["steps_remaining"] > 2:
            if state["spent"] + len(points) <= observation["ops_remaining"]:
                return _walk_ops(state)
        return {"answer": 0}

    memory["residues"].append(residue)
    memory["index"] += 1
    if memory["index"] >= len(factors):
        if len(factors) == 1:
            return {"answer": memory["residues"][0] % order}
        total, product = 0, 1
        for value, modulus in zip(memory["residues"], factors):
            inverse = pow(product % modulus, -1, modulus)
            total += product * ((value - total) * inverse % modulus)
            product *= modulus
        return {"answer": total % order}

    index = memory["index"]
    g_sub, h_sub = memory["projections"][index]
    memory["state"] = {"index": index, "factor": factors[index], "g_sub": g_sub, "h_sub": h_sub}
    return _begin_subgroup(memory["state"], observation, memory)
