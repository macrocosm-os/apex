"""`lora_long_horizon_agent` gym_v1 REFEREE — the scorer sandbox (/app/referee.py).

Holds everything the submission must not see: the five environments, their state
machines, their goals, the general-capability control set and the scoring rule. Drives
the player sandbox over the per-job network and writes /data/result.json plus one record
per family.

The task: a frozen 4B base model drives a small deterministic system through a strict
text interface, one action per turn, with a step budget. An episode scores one if the
goal is reached inside the budget and zero otherwise — binary, unshaped. The miner
submits a LoRA adapter; the referee runs every episode twice, once with the adapter
applied and once with it disabled, from the same starting state, and scores the
improvement.

Episodes within a family are stepped in lockstep so a whole family's turn is one batched
generation. That is a cost decision, not a scoring one: the episodes are independent and
nothing passes between them.
"""

from __future__ import annotations

import sys

sys.path.insert(0, "/app")

from gym_v1.client import PlayerClient
from gym_v1.referee import GameResult, Referee, RefereeContext
from lora_referee.assemble import build_result, policy_violation
from lora_referee.harness import Clock, FamilyOutcome, PlayerBridge, run_retention
from lora_referee.rng import task_rng

import envs

COMPETITION = "lora_long_horizon_agent"


def build_episodes(seed: int, tasks: list[dict]) -> dict[str, list[tuple[str, envs.Episode]]]:
    """Draw every episode from the round's conditions. Fresh objects, so a rerun is clean."""
    out: dict[str, list[tuple[str, envs.Episode]]] = {}
    for task in tasks:
        family = str(task.get("family", ""))
        if family not in envs.ENVIRONMENTS:
            continue
        difficulty = int(task.get("difficulty", 1))
        bucket = out.setdefault(family, [])
        index = len(bucket)
        rng = task_rng(seed, f"{COMPETITION}:{family}:{difficulty}", index)
        episode = envs.ENVIRONMENTS[family].make(rng, difficulty)
        episode.eid = str(task.get("task_name") or f"{family}-{index:03d}")
        bucket.append((episode.eid, episode))
    return out


def run_episodes(bridge: PlayerBridge, family: str, episodes: list[envs.Episode], mode: str) -> int:
    """Step a family's episodes in lockstep until all are finished or out of budget."""
    environment = envs.ENVIRONMENTS[family]
    feedback = ["" for _ in episodes]
    horizon = max((episode.budget for episode in episodes), default=0)

    for turn in range(horizon):
        active = [i for i, episode in enumerate(episodes) if not episode.done and episode.steps < episode.budget]
        if not active:
            break
        prompts = [environment.prompt(episodes[i], feedback[i]) for i in active]
        texts = bridge.complete_prompts(
            prompts, mode=mode, max_new_tokens=envs.MAX_NEW_TOKENS, label=f"{family}@{turn}"
        )
        for position, i in enumerate(active):
            episode = episodes[i]
            episode.steps += 1
            try:
                feedback[i] = environment.step(episode, texts[position] if position < len(texts) else "")
            except Exception as exc:  # noqa: BLE001 - an environment bug must not become a referee crash
                feedback[i] = "the system reported an internal error"
                episode.log.append(f"env error: {type(exc).__name__}: {exc}")
            if episode.steps >= episode.budget and not episode.done:
                episode.done = True
    return sum(1 for episode in episodes if episode.success)


class LongHorizonAgentReferee(Referee):
    # The player loads an 8 GB base model before it can answer anything.
    readiness_timeout_s = 900.0

    def play_game(self, ctx: RefereeContext, players: list[PlayerClient]) -> GameResult:
        clock = Clock()
        tasks = (ctx.config or {}).get("tasks", [])
        bridge = PlayerBridge(players[0])
        status = bridge.status()

        if policy_violation(status) is not None:
            return build_result(
                competition=COMPETITION,
                outcomes=[],
                retention_adapter=0.0,
                retention_base=0.0,
                retention_items=0,
                status=status,
                records=[],
                clock=clock,
                seed_free_notes={"skipped": "adapter rejected before any generation"},
            )

        outcomes: list[FamilyOutcome] = []
        records: list[dict] = []
        for family in sorted(build_episodes(ctx.seed, tasks)):
            # Rebuilt per mode: an episode is mutated as it is played, so the adapter run
            # and the base run must each start from their own copy of the same draw.
            adapter_episodes = build_episodes(ctx.seed, tasks)[family]
            base_episodes = build_episodes(ctx.seed, tasks)[family]
            faults_before = len(bridge.faults)
            adapter_success = run_episodes(bridge, family, [e for _, e in adapter_episodes], "adapter")
            base_success = run_episodes(bridge, family, [e for _, e in base_episodes], "base")
            total = len(adapter_episodes)
            outcomes.append(
                FamilyOutcome(
                    name=family,
                    adapter_correct=adapter_success,
                    base_correct=base_success,
                    total=total,
                    faults=len(bridge.faults) - faults_before,
                )
            )
            for (name, adapter_episode), (_, base_episode) in zip(adapter_episodes, base_episodes):
                records.append(
                    {
                        "item": name,
                        "family": family,
                        "conditions": {"family": family, "budget": adapter_episode.budget},
                        "adapter_correct": bool(adapter_episode.success),
                        "base_correct": bool(base_episode.success),
                        "adapter_steps": adapter_episode.steps,
                        "base_steps": base_episode.steps,
                    }
                )

        retention_adapter, retention_base, retention_items = run_retention(bridge, ctx.seed)

        return build_result(
            competition=COMPETITION,
            outcomes=outcomes,
            retention_adapter=retention_adapter,
            retention_base=retention_base,
            retention_items=retention_items,
            status=status,
            records=records,
            clock=clock,
            seed_free_notes={"player_faults": bridge.faults},
        )


if __name__ == "__main__":
    LongHorizonAgentReferee().run()
