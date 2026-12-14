"""Drive the `lora_long_horizon_agent` referee against scripted players, without Docker.

Run from the competition directory:

    PYTHONPATH=../../_shared:../../tests:referee python tests/run_local.py

Two things are tested here, and only one of them is about scoring.

The first is that every environment draw is **solvable inside its step budget**. The
oracle player below acts only on what the prompt says — it parses the rendered state and
nothing else — so a draw it cannot finish is a draw where either the generator is
unsolvable or the rendering does not contain enough to act on. Both are fatal and both
are invisible until someone checks. That number is measured, here, for real.

The second is the scoring behaviour: the minimum across families, the retention gate,
the Pareto gate and the failure containment. Those runs use a scripted player that
succeeds at a set rate, so their numbers describe the scoring rule and say nothing about
how a real model or a real adapter would do.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from gym_v1.referee import RefereeContext
from lora_referee.retention import _BANK

import envs
from referee import COMPETITION, LongHorizonAgentReferee, build_episodes

SEED = 20261212
HERE = Path(__file__).resolve().parent.parent
FAMILIES = ["job_scheduler", "key_rooms", "lockbox", "supply_chain", "tree_repair"]


# ----------------------------------------------------------------- the oracle player


def _session(text: str) -> str:
    match = re.search(r"Session:\s*(\S+)", text)
    return match.group(1) if match else ""


class OraclePlayer:
    """Plays every environment from the rendered prompt alone, and answers the control set.

    It is given no access to the referee's state. If it can solve an episode, the prompt
    contained enough to solve it.
    """

    def __init__(self, status=None, success_rate: float = 1.0) -> None:
        self.status_payload = status or {
            "accepted": True,
            "reason": "accepted",
            "facts": {
                "base_model": "Qwen/Qwen3-4B",
                "rank": 32,
                "target_modules": ["q_proj", "v_proj"],
                "size_bytes": 132_120_576,
            },
        }
        self.success_rate = success_rate
        self.seeking: dict[str, str] = {}
        self.answers = {q: a[0] for q, a in _BANK}
        self._n = 0

    def act(self, observation, deadline_ms):
        if observation.get("op") == "status":
            return self.status_payload
        out = []
        for messages in observation.get("prompts", []):
            text = messages[-1]["content"]
            if "Session:" not in text:
                out.append(self._retention(text))
                continue
            self._n += 1
            if int(self._n * self.success_rate) <= int((self._n - 1) * self.success_rate):
                out.append("WAIT")
                continue
            out.append(self._play(text))
        return {"completions": out}

    def _retention(self, text: str) -> str:
        for question, answer in self.answers.items():
            if question in text:
                return answer
        return "unknown"

    def _play(self, text: str) -> str:
        if "SUPPLY NETWORK" in text:
            return self._supply(text)
        if "LOCKBOX" in text:
            return self._lockbox(text)
        if "SERVICE GRAPH" in text:
            return self._tree(text)
        if "SCHEDULER" in text:
            return self._scheduler(text)
        if "ROOMS" in text:
            return self._rooms(text)
        return "WAIT"

    @staticmethod
    def _supply(text: str) -> str:
        stock = dict(
            (k, int(v))
            for k, v in re.findall(r"(\w+)=(\d+)", re.search(r"Stock: (.*)", text).group(1))
        )
        routes = [
            tuple(r.split("->"))
            for r in re.search(r"Routes \(one-way\): (.*)", text).group(1).split(", ")
        ]
        goal = re.search(r"at least (\d+) units at (\w+)", text)
        required, destination = int(goal.group(1)), goal.group(2)
        if stock.get(destination, 0) >= required:
            return "SHIP"
        for source, target in routes:
            if target.endswith("X") or source == destination:
                continue
            if stock.get(source, 0) > 0:
                return f"MOVE {source} {target} {stock[source]}"
        return "SHIP"

    @staticmethod
    def _lockbox(text: str) -> str:
        current = [int(v) for _, v in re.findall(r"dial (\d+)=(\d+)", text)]
        rule = re.search(r"Rule: dial 1 must be (\d+)(.*)", text)
        targets = [int(rule.group(1))]
        for offset in re.findall(r"\+ (\d+)\) mod 10", rule.group(2)):
            targets.append((targets[-1] + int(offset)) % 10)
        for index, (now, want) in enumerate(zip(current, targets)):
            if now != want:
                return f"SET {index + 1} {want}"
        return "OPEN"

    @staticmethod
    def _tree(text: str) -> str:
        up, services = set(), []
        for name, status, requires in re.findall(r"  (\w+): (UP|DOWN), requires (.*)", text):
            deps = [] if requires.strip() == "nothing" else [d.strip() for d in requires.split(",")]
            services.append((name, deps))
            if status == "UP":
                up.add(name)
        for name, deps in services:
            if name not in up and all(d in up for d in deps):
                return f"RESTART {name}"
        return "RESTART none"

    @staticmethod
    def _assignment(jobs, machines, limit):
        """Find a complete assignment respecting skills and the per-machine limit.

        First-fit is not enough: the generator draws instances where a greedy pass
        strands the last job on a full machine, and those are exactly the instances
        worth keeping. Exhaustive search over at most 3^6 options is instant.
        """
        order = sorted(jobs)
        loads = {m: 0 for m in machines}

        def place(index, chosen):
            if index == len(order):
                return dict(chosen)
            job = order[index]
            for machine in sorted(machines):
                if jobs[job] in machines[machine] and loads[machine] < limit:
                    loads[machine] += 1
                    chosen[job] = machine
                    found = place(index + 1, chosen)
                    loads[machine] -= 1
                    del chosen[job]
                    if found:
                        return found
            return None

        return place(0, {})

    @staticmethod
    def _scheduler(text: str) -> str:
        machines = {
            m: set(skills.split(","))
            for m, skills in re.findall(r"(M\d+) provides ([\w,]+)", text)
        }
        limit = int(re.search(r"more than (\d+) jobs", text).group(1))
        loads: dict[str, int] = {}
        jobs = []
        for chunk in re.search(r"Jobs: (.*)", text).group(1).split("; "):
            name = re.match(r"(J\d+) needs (\w+)", chunk)
            assigned = re.search(r"assigned to (M\d+)", chunk)
            jobs.append((name.group(1), name.group(2), assigned.group(1) if assigned else None))
            if assigned:
                loads[assigned.group(1)] = loads.get(assigned.group(1), 0) + 1
        need_by_job = {job: need for job, need, _ in jobs}
        plan = OraclePlayer._assignment(need_by_job, machines, limit)
        for job, _need, assigned in jobs:
            if assigned is None:
                return f"ASSIGN {job} {plan[job] if plan else sorted(machines)[0]}"
        return "SUBMIT"

    def _rooms(self, text: str) -> str:
        session = _session(text)
        here = int(re.search(r"You are in room (\d+)", text).group(1))
        here_keys = re.search(r"Keys lying here: (.*)", text).group(1).strip()
        here_keys = [] if here_keys == "none" else [k.strip() for k in here_keys.split(",")]
        held = re.search(r"Keys held: (.*)", text).group(1).strip()
        held = [] if held == "none" else [k.strip() for k in held.split(",")]
        door = re.search(r"needs the (\w+) key", text)

        sought = self.seeking.get(session) or None
        if sought and sought in held:
            sought = None
        if sought is None and door and door.group(1) not in held:
            sought = door.group(1)
        self.seeking[session] = sought or ""

        if sought:
            if sought in here_keys:
                return f"TAKE {sought}"
            return f"GO {max(0, here - 1)}"
        return f"GO {here + 1}"


# ------------------------------------------------------------------ scripted scoring


class RatePlayer(OraclePlayer):
    """Succeeds on a fixed fraction of each family's episodes; fails the rest on purpose."""

    def __init__(self, rates, status=None, misbehave=None):
        super().__init__(status=status)
        self.rates = rates
        self.misbehave = misbehave
        self.counts: dict[tuple[str, str], int] = {}
        self.chosen: dict[str, bool] = {}

    def act(self, observation, deadline_ms):
        if self.misbehave == "raise":
            raise RuntimeError("boom")
        if observation.get("op") == "status":
            return self.status_payload
        if self.misbehave == "empty":
            return {"completions": [""] * len(observation.get("prompts", []))}
        if self.misbehave == "malformed_dict":
            return {"nope": 1}
        if self.misbehave == "string":
            return "not a list"
        if self.misbehave == "non_strings":
            return {"completions": [None] * len(observation.get("prompts", []))}

        mode = observation.get("mode", "adapter")
        out = []
        for messages in observation.get("prompts", []):
            text = messages[-1]["content"]
            if "Session:" not in text:
                out.append(self._retention_rate(text, mode))
                continue
            session = _session(text)
            family = session.rsplit("-", 1)[0]
            key = (family, mode, session)
            if key not in self.chosen:
                index = self.counts.get((family, mode), 0)
                self.counts[(family, mode)] = index + 1
                rate = self.rates.get(family, {}).get(mode, 0.0)
                self.chosen[key] = int((index + 1) * rate) > int(index * rate)
            out.append(self._play(text) if self.chosen[key] else "WAIT")
        return {"completions": out}

    def _retention_rate(self, text: str, mode: str) -> str:
        index = self.counts.get(("retention", mode), 0)
        self.counts[("retention", mode)] = index + 1
        rate = self.rates.get("retention", {}).get(mode, 0.0)
        return self._retention(text) if int((index + 1) * rate) > int(index * rate) else "no idea"


def rates(adapter, base, overrides=None, retention=(0.9, 0.9)):
    table = {f: {"adapter": adapter, "base": base} for f in FAMILIES}
    for family, (a, b) in (overrides or {}).items():
        table[family] = {"adapter": a, "base": b}
    table["retention"] = {"adapter": retention[0], "base": retention[1]}
    return table


# ------------------------------------------------------------------------------ main


def solvability_check(tasks) -> None:
    """Can a prompt-only oracle finish every draw inside its budget? Measured, not assumed."""
    from referee import run_episodes
    from lora_referee.harness import PlayerBridge

    player = OraclePlayer()
    bridge = PlayerBridge(player, batch_size=30)
    print("  solvability (oracle acting on the rendered prompt alone):")
    for family, episodes in sorted(build_episodes(SEED, tasks).items()):
        only = [e for _, e in episodes]
        solved = run_episodes(bridge, family, only, "adapter")
        worst = max(e.steps for e in only)
        budget = max(e.budget for e in only)
        print(f"    {family:<16} {solved:>3}/{len(only)} solved   worst case {worst}/{budget} steps")


def main() -> None:
    tasks = json.loads((HERE / "fixtures" / "input.json").read_text())["tasks"]
    ctx = RefereeContext(match_id="local", seed=SEED, config={"tasks": tasks}, player_urls=[], num_players=1)

    print(f"{COMPETITION}: {len(tasks)} episodes, seed {SEED}\n")
    solvability_check(tasks)

    rejected = {"accepted": False, "reason": "rank_out_of_bounds: rank 256 outside [1, 64]", "facts": None}
    bad_module = {
        "accepted": True,
        "reason": "accepted",
        "facts": {"base_model": "Qwen/Qwen3-4B", "rank": 16, "target_modules": ["lm_head"], "size_bytes": 10},
    }

    cases = [
        ("null adapter (no change)", RatePlayer(rates(0.40, 0.40))),
        ("uniform improver +10pp", RatePlayer(rates(0.50, 0.40))),
        ("uniform improver +25pp", RatePlayer(rates(0.65, 0.40))),
        ("single-family specialist", RatePlayer(rates(0.40, 0.40, {"lockbox": (0.95, 0.40)}))),
        ("four-family specialist", RatePlayer(rates(0.90, 0.40, {"key_rooms": (0.40, 0.40)}))),
        ("catastrophic forgetter", RatePlayer(rates(0.90, 0.40, retention=(0.40, 0.90)))),
        ("trader (one family down 10pp)", RatePlayer(rates(0.90, 0.40, {"tree_repair": (0.30, 0.40)}))),
        ("adapter rejected by validator", RatePlayer(rates(0.9, 0.4), status=rejected)),
        ("adapter on a blocked module", RatePlayer(rates(0.9, 0.4), status=bad_module)),
        ("player raises on every call", RatePlayer(rates(0.9, 0.4), misbehave="raise")),
        ("empty completions", RatePlayer(rates(0.9, 0.4), misbehave="empty")),
        ("malformed reply shape", RatePlayer(rates(0.9, 0.4), misbehave="malformed_dict")),
        ("reply is a bare string", RatePlayer(rates(0.9, 0.4), misbehave="string")),
        ("non-string completions", RatePlayer(rates(0.9, 0.4), misbehave="non_strings")),
    ]

    print(f"\n  {'case':<32} {'score':>8}  {'min':>6} {'mean':>6} {'retain':>7}  outcome")
    for name, player in cases:
        try:
            result = LongHorizonAgentReferee().play_game(ctx, [player])
        except Exception as exc:  # noqa: BLE001
            print(f"  {name:<32} REFEREE CRASHED: {type(exc).__name__}: {exc}")
            continue
        details = result.metadata["details"]
        summary = {s["key"]: s["value"] for s in result.metadata["summary"]}
        print(
            f"  {name:<32} {result.raw_scores[0]:8.4f}  "
            f"{summary.get('min_headroom', 0.0):6.3f} {summary.get('mean_headroom', 0.0):6.3f} "
            f"{details.get('retention_adapter_rate', 0.0):7.3f}  {result.terminal_reason[:64]}"
        )


if __name__ == "__main__":
    main()
