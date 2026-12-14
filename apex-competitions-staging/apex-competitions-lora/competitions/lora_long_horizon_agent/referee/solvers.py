"""Optimal-enough policies for each environment. Referee image only.

These are not a reference solver in the scoring sense — nothing is scored against them.
They exist for one reason: to prove that every environment draw is actually solvable
inside its step budget. An unsolvable draw scores every submission zero and tells the
board nothing, and the only way to know a generator never produces one is to solve its
draws. `tests/run_local.py` runs these over the whole fixture and reports the rate.

They also give the local test a player that can act correctly on demand, which is how
the aggregation and the gates are exercised without a GPU.
"""

from __future__ import annotations

from envs import Episode  # noqa: F401  (re-exported for type readability)


def oracle_action(name: str, episode) -> str:
    state = episode.state
    if name == "supply_chain":
        chain = [route for route in state["routes"] if not route[1].endswith("X")]
        destination = state["destination"]
        if state["stock"].get(destination, 0) >= state["required"]:
            return "SHIP"
        for source, target in chain:
            if source != destination and state["stock"].get(source, 0) > 0:
                return f"MOVE {source} {target} {state['stock'][source]}"
        return "SHIP"

    if name == "lockbox":
        for index, (current, target) in enumerate(zip(state["dials"], state["targets"])):
            if current != target:
                return f"SET {index + 1} {target}"
        return "OPEN"

    if name == "tree_repair":
        for service, deps in sorted(state["deps"].items()):
            if service not in state["up"] and all(d in state["up"] for d in deps):
                return f"RESTART {service}"
        return "RESTART nothing"

    if name == "job_scheduler":
        loads: dict[str, int] = {}
        for machine in state["assigned"].values():
            loads[machine] = loads.get(machine, 0) + 1
        for job, need in sorted(state["jobs"].items()):
            if job in state["assigned"]:
                continue
            for machine, skills in sorted(state["machines"].items()):
                if need in skills and loads.get(machine, 0) < state["limit"]:
                    return f"ASSIGN {job} {machine}"
        return "SUBMIT"

    if name == "key_rooms":
        here = state["at"]
        colour = state["doors"].get(here + 1)
        if colour is None:
            return f"GO {here + 1}"
        if colour in state["held"]:
            return f"GO {here + 1}"
        if colour in state["keys_in_room"].get(here, []):
            return f"TAKE {colour}"
        source = next(
            room for room, colours in state["keys_in_room"].items() if colour in colours
        )
        return f"GO {here - 1 if source < here else here + 1}"

    return "WAIT"
