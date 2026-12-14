"""The five synthetic environments behind `lora_long_horizon_agent`. Referee image only.

Each environment is a small deterministic state machine with a text rendering, a fixed
action grammar and a goal that cannot be reached by luck. They share nothing: a stock
network, a combination lock, a service dependency graph, a scheduling constraint
problem, and a keyed room graph. An agent that learns the stock network has learned
nothing about the lock.

Episodes are graded binary — reached the goal inside the step budget, or did not. No
partial credit and no reward shaping, because any shaped reward here is a thing to climb
without doing the task, and a shaped reward the designer cannot see being climbed is the
worst kind.

The step budget is the optimal solution length plus a fixed slack, so an agent that
wanders cannot wander its way to the goal. Nothing in the grading is measured in
wall-clock time: the budget is counted in steps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

MAX_NEW_TOKENS = 64

SYSTEM = (
    "You are an agent operating a system through a strict text interface. "
    "You will be shown the current state and the exact actions that are available. "
    "Reply with ONE action, on a single line, in exactly the form shown. "
    "Do not explain, do not add punctuation, do not output anything else."
)


@dataclass
class Episode:
    """One rollout of one environment."""

    name: str
    state: dict[str, Any]
    budget: int
    eid: str = ""
    steps: int = 0
    done: bool = False
    success: bool = False
    log: list[str] = field(default_factory=list)


class Environment:
    """Interface every environment implements."""

    name = "base"
    slack = 3

    def make(self, rng, difficulty: int) -> Episode:
        raise NotImplementedError

    def render(self, episode: Episode) -> str:
        raise NotImplementedError

    def step(self, episode: Episode, action: str) -> str:
        """Apply one action. Returns feedback shown to the agent next turn.

        Never raises on a malformed action: an unparseable line costs a step and says so.
        """
        raise NotImplementedError

    def prompt(self, episode: Episode, feedback: str) -> list[dict[str, str]]:
        # The session label is an opaque name for this episode. It carries no state and
        # no hint; it is there so a transcript can be followed across turns.
        body = f"Session: {episode.eid}\n" + self.render(episode)
        if feedback:
            body += f"\n\nResult of your last action: {feedback}"
        body += f"\n\nSteps used: {episode.steps} of {episode.budget}.\nYour action:"
        return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": body}]


def _words(action: str) -> list[str]:
    if not isinstance(action, str):
        return []
    line = action.strip().splitlines()[0] if action.strip() else ""
    return [w.strip(".,;:'\"") for w in line.replace("\t", " ").split() if w.strip(".,;:'\"")]


# --------------------------------------------------------------------- supply chain


class SupplyChain(Environment):
    name = "supply_chain"

    def make(self, rng, difficulty: int) -> Episode:
        hops = max(2, min(5, difficulty))
        sites = [f"W{i}" for i in range(hops + 1)]
        quantity = rng.randrange(2, 8)
        stock = {site: 0 for site in sites}
        stock[sites[0]] = quantity + rng.randrange(0, 4)
        for site in sites[1:]:
            stock[site] = rng.randrange(0, quantity)
        routes = [(sites[i], sites[i + 1]) for i in range(hops)]
        # A decoy route that leads away from the destination.
        routes.append((sites[0], sites[-1] + "X"))
        stock[sites[-1] + "X"] = 0
        need = quantity + stock[sites[-1]]
        state = {
            "stock": stock,
            "routes": routes,
            "destination": sites[-1],
            "required": need,
            "shipped": False,
        }
        return Episode(name=self.name, state=state, budget=hops + self.slack)

    def render(self, episode: Episode) -> str:
        s = episode.state
        stock = ", ".join(f"{k}={v}" for k, v in sorted(s["stock"].items()))
        routes = ", ".join(f"{a}->{b}" for a, b in s["routes"])
        return (
            "SUPPLY NETWORK\n"
            f"Stock: {stock}\n"
            f"Routes (one-way): {routes}\n"
            f"Goal: have at least {s['required']} units at {s['destination']}, then ship.\n"
            "Actions: MOVE <from> <to> <quantity>   |   SHIP"
        )

    def step(self, episode: Episode, action: str) -> str:
        s = episode.state
        parts = _words(action)
        if not parts:
            return "no action given"
        verb = parts[0].upper()
        if verb == "SHIP":
            if s["stock"].get(s["destination"], 0) >= s["required"]:
                episode.done, episode.success = True, True
                return "shipped"
            episode.done = True
            return "shipped short of the requirement; the order failed"
        if verb != "MOVE" or len(parts) < 4:
            return "unrecognised action"
        src, dst, raw = parts[1].upper(), parts[2].upper(), parts[3]
        try:
            quantity = int(raw)
        except ValueError:
            return "quantity must be a whole number"
        if (src, dst) not in [(a, b) for a, b in s["routes"]]:
            return f"no route {src}->{dst}"
        if quantity <= 0 or s["stock"].get(src, 0) < quantity:
            return f"{src} does not hold {quantity} units"
        s["stock"][src] -= quantity
        s["stock"][dst] = s["stock"].get(dst, 0) + quantity
        return f"moved {quantity} from {src} to {dst}"


# -------------------------------------------------------------------------- lockbox


class Lockbox(Environment):
    name = "lockbox"

    def make(self, rng, difficulty: int) -> Episode:
        dials = max(2, min(6, difficulty))
        first = rng.randrange(0, 10)
        offsets = [rng.randrange(1, 9) for _ in range(dials - 1)]
        targets = [first]
        for offset in offsets:
            targets.append((targets[-1] + offset) % 10)
        state = {
            "dials": [0] * dials,
            "first": first,
            "offsets": offsets,
            "targets": targets,
            "opened": False,
        }
        return Episode(name=self.name, state=state, budget=dials + self.slack)

    def render(self, episode: Episode) -> str:
        s = episode.state
        rules = "; ".join(
            f"dial {i + 2} must be (dial {i + 1} + {offset}) mod 10" for i, offset in enumerate(s["offsets"])
        )
        current = ", ".join(f"dial {i + 1}={v}" for i, v in enumerate(s["dials"]))
        return (
            "LOCKBOX\n"
            f"Current: {current}\n"
            f"Rule: dial 1 must be {s['first']}; {rules}.\n"
            "Goal: set every dial to satisfy the rules, then open.\n"
            "Actions: SET <dial number> <value>   |   OPEN"
        )

    def step(self, episode: Episode, action: str) -> str:
        s = episode.state
        parts = _words(action)
        if not parts:
            return "no action given"
        verb = parts[0].upper()
        if verb == "OPEN":
            if s["dials"] == s["targets"]:
                episode.done, episode.success = True, True
                return "the box opens"
            episode.done = True
            return "the box jams; the attempt is over"
        if verb != "SET" or len(parts) < 3:
            return "unrecognised action"
        try:
            index, value = int(parts[1]), int(parts[2])
        except ValueError:
            return "dial and value must be whole numbers"
        if not 1 <= index <= len(s["dials"]):
            return f"there is no dial {index}"
        if not 0 <= value <= 9:
            return "dial values run from 0 to 9"
        s["dials"][index - 1] = value
        return f"dial {index} set to {value}"


# ---------------------------------------------------------------------- tree repair


class TreeRepair(Environment):
    name = "tree_repair"

    def make(self, rng, difficulty: int) -> Episode:
        count = max(3, min(7, difficulty + 1))
        names = ["auth", "cache", "queue", "api", "worker", "billing", "search"][:count]
        rng.shuffle(names)
        deps: dict[str, list[str]] = {}
        for index, name in enumerate(names):
            pool = names[:index]
            k = 0 if index == 0 else rng.randrange(1, min(3, index) + 1)
            deps[name] = sorted(rng.sample(pool, k)) if k else []
        state = {"deps": deps, "up": [], "order": names}
        return Episode(name=self.name, state=state, budget=count + self.slack)

    def render(self, episode: Episode) -> str:
        s = episode.state
        lines = []
        for name in sorted(s["deps"]):
            requires = ", ".join(s["deps"][name]) or "nothing"
            status = "UP" if name in s["up"] else "DOWN"
            lines.append(f"  {name}: {status}, requires {requires}")
        return (
            "SERVICE GRAPH\n"
            + "\n".join(lines)
            + "\nGoal: bring every service up. A service can only be restarted once everything it "
            "requires is already up; restarting it too early takes it down again.\n"
            "Actions: RESTART <service>"
        )

    def step(self, episode: Episode, action: str) -> str:
        s = episode.state
        parts = _words(action)
        if len(parts) < 2 or parts[0].upper() != "RESTART":
            return "unrecognised action"
        name = parts[1].lower()
        if name not in s["deps"]:
            return f"no service called {name}"
        missing = [d for d in s["deps"][name] if d not in s["up"]]
        if missing:
            if name in s["up"]:
                s["up"].remove(name)
            return f"{name} failed to start: {', '.join(missing)} still down"
        if name not in s["up"]:
            s["up"].append(name)
        if len(s["up"]) == len(s["deps"]):
            episode.done, episode.success = True, True
            return "every service is up"
        return f"{name} is up"


# -------------------------------------------------------------------- job scheduler


class JobScheduler(Environment):
    name = "job_scheduler"

    def make(self, rng, difficulty: int) -> Episode:
        jobs_count = max(2, min(6, difficulty))
        skills = ["gpu", "disk", "net"]
        machines = {f"M{i}": rng.sample(skills, rng.randrange(1, 3)) for i in range(1, 4)}
        capacity = {m: 0 for m in machines}
        jobs = {}
        for index in range(jobs_count):
            name = f"J{index + 1}"
            machine = rng.choice(sorted(machines))
            skill = rng.choice(machines[machine])
            jobs[name] = skill
            capacity[machine] += 1
        state = {
            "machines": machines,
            "jobs": jobs,
            "limit": max(capacity.values()),
            "assigned": {},
            "submitted": False,
        }
        return Episode(name=self.name, state=state, budget=jobs_count + self.slack)

    def render(self, episode: Episode) -> str:
        s = episode.state
        machines = "; ".join(f"{m} provides {','.join(sorted(k))}" for m, k in sorted(s["machines"].items()))
        jobs = "; ".join(
            f"{j} needs {need}" + (f" [assigned to {s['assigned'][j]}]" if j in s["assigned"] else "")
            for j, need in sorted(s["jobs"].items())
        )
        return (
            "SCHEDULER\n"
            f"Machines: {machines}\n"
            f"Jobs: {jobs}\n"
            f"No machine may take more than {s['limit']} jobs.\n"
            "Goal: assign every job to a machine that provides what it needs, within the limit, "
            "then submit.\n"
            "Actions: ASSIGN <job> <machine>   |   SUBMIT"
        )

    def step(self, episode: Episode, action: str) -> str:
        s = episode.state
        parts = _words(action)
        if not parts:
            return "no action given"
        verb = parts[0].upper()
        if verb == "SUBMIT":
            episode.done = True
            if len(s["assigned"]) != len(s["jobs"]):
                return "some jobs are unassigned; the batch was rejected"
            loads: dict[str, int] = {}
            for job, machine in s["assigned"].items():
                if s["jobs"][job] not in s["machines"][machine]:
                    return f"{job} was assigned to a machine that cannot run it"
                loads[machine] = loads.get(machine, 0) + 1
            if max(loads.values()) > s["limit"]:
                return "a machine is over its limit; the batch was rejected"
            episode.success = True
            return "the batch was accepted"
        if verb != "ASSIGN" or len(parts) < 3:
            return "unrecognised action"
        job, machine = parts[1].upper(), parts[2].upper()
        if job not in s["jobs"]:
            return f"no job called {job}"
        if machine not in s["machines"]:
            return f"no machine called {machine}"
        s["assigned"][job] = machine
        return f"{job} assigned to {machine}"


# ------------------------------------------------------------------------ key rooms


class KeyRooms(Environment):
    name = "key_rooms"

    def make(self, rng, difficulty: int) -> Episode:
        rooms = max(3, min(7, difficulty + 1))
        colours = ["red", "blue", "green", "amber", "violet", "slate"]
        doors = {}
        keys = {}
        for index in range(1, rooms):
            colour = colours[(index - 1) % len(colours)]
            doors[index] = colour  # door from room index-1 to room index
            # The key for door i is in a room strictly before it, but not always the one
            # immediately before, so the agent cannot simply alternate TAKE and GO.
            keys.setdefault(rng.randrange(0, index), []).append(colour)
        state = {
            "rooms": rooms,
            "at": 0,
            "doors": doors,
            "keys_in_room": {k: list(v) for k, v in keys.items()},
            "held": [],
        }
        # The budget is the length of a known-good plan plus slack, computed rather than
        # guessed: keys sit in arbitrary earlier rooms, so backtracking is sometimes
        # forced and a fixed budget would make some draws unsolvable. An unsolvable draw
        # scores everyone zero and tells the board nothing.
        return Episode(name=self.name, state=state, budget=self._plan_length(doors, keys) + self.slack)

    @staticmethod
    def _plan_length(doors: dict[int, str], keys: dict[int, list[str]]) -> int:
        """Steps a straightforward plan takes: fetch each door's key, then walk through."""
        where = {colour: room for room, colours in keys.items() for colour in colours}
        position, held, steps = 0, set(), 0
        for door in sorted(doors):
            colour = doors[door]
            if colour not in held:
                source = where[colour]
                steps += abs(position - source) + 1  # walk there, TAKE
                held.add(colour)
                position = source
            steps += abs(position - (door - 1)) + 1  # walk back, GO through
            position = door
        return steps

    def render(self, episode: Episode) -> str:
        s = episode.state
        here = s["keys_in_room"].get(s["at"], [])
        next_door = s["doors"].get(s["at"] + 1)
        return (
            "ROOMS\n"
            f"You are in room {s['at']} of {s['rooms'] - 1}.\n"
            f"Keys lying here: {', '.join(here) if here else 'none'}\n"
            f"Keys held: {', '.join(s['held']) if s['held'] else 'none'}\n"
            + (
                f"The door to room {s['at'] + 1} needs the {next_door} key.\n"
                if next_door
                else "There is no door onward from here.\n"
            )
            + f"Goal: reach room {s['rooms'] - 1}.\n"
            "Actions: TAKE <colour>   |   GO <room number>"
        )

    def step(self, episode: Episode, action: str) -> str:
        s = episode.state
        parts = _words(action)
        if len(parts) < 2:
            return "unrecognised action"
        verb = parts[0].upper()
        if verb == "TAKE":
            colour = parts[1].lower()
            here = s["keys_in_room"].get(s["at"], [])
            if colour not in here:
                return f"there is no {colour} key here"
            here.remove(colour)
            s["held"].append(colour)
            return f"took the {colour} key"
        if verb != "GO":
            return "unrecognised action"
        try:
            target = int(parts[1])
        except ValueError:
            return "room must be a number"
        if target == s["at"] - 1 and target >= 0:
            s["at"] = target
            return f"went back to room {target}"
        if target != s["at"] + 1:
            return "you can only move to an adjacent room"
        needed = s["doors"].get(target)
        if needed and needed not in s["held"]:
            return f"the door is locked; it needs the {needed} key"
        s["at"] = target
        if s["at"] == s["rooms"] - 1:
            episode.done, episode.success = True, True
            return "you reach the final room"
        return f"entered room {target}"


ENVIRONMENTS: dict[str, Environment] = {
    env.name: env
    for env in (SupplyChain(), Lockbox(), TreeRepair(), JobScheduler(), KeyRooms())
}

__all__ = ["ENVIRONMENTS", "Environment", "Episode", "MAX_NEW_TOKENS"]
