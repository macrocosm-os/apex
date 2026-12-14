"""`lora_math_reasoning` gym_v1 REFEREE — the scorer sandbox (/app/referee.py).

Holds everything the submission must not see: the five problem generators, every
correct answer, the general-capability control set and the scoring rule. Drives the
player sandbox over the per-job network and writes /data/result.json plus one record per
family.

The task: a frozen 4B base model is given a composed, multi-step problem and must end
its reply with the final value. The miner submits a LoRA adapter; the referee measures
the model with the adapter applied and with it disabled, in the same process, on the
same problems, under greedy decoding, and scores the improvement.

Every answer is computed by running the problem forward in the generator, so there is no
reference solver to be wrong and no answer key to go stale.
"""

from __future__ import annotations

import sys

sys.path.insert(0, "/app")

from gym_v1.client import PlayerClient
from gym_v1.referee import GameResult, Referee, RefereeContext
from lora_referee.assemble import build_result, policy_violation
from lora_referee.harness import Clock, Item, PlayerBridge, evaluate_families, run_retention
from lora_referee.rng import task_rng

import families

COMPETITION = "lora_math_reasoning"


def build_items(seed: int, tasks: list[dict]) -> dict[str, list[Item]]:
    """Turn the round's conditions into concrete items, grouped by family.

    One task in the round input is one gradable item. The task states conditions only —
    which generator family and how many composition steps — and the actual coefficients,
    moduli and starting values are drawn here from the platform-injected SEED.
    """
    out: dict[str, list[Item]] = {}
    for task in tasks:
        family = str(task.get("family", ""))
        if family not in families.FAMILIES:
            # An unknown family in the round input is a round-authoring mistake, not a
            # submission's doing. Skipping it keeps the referee alive; it is visible in
            # the result because the family's item count will not match the input.
            continue
        depth = int(task.get("composition_depth", 1))
        bucket = out.setdefault(family, [])
        index = len(bucket)
        rng = task_rng(seed, f"{COMPETITION}:{family}:{depth}", index)
        messages, check = families.build(family, rng, depth)
        bucket.append(
            Item(
                item_id=str(task.get("task_name") or f"{family}-{index:03d}"),
                family=family,
                messages=messages,
                max_new_tokens=families.MAX_NEW_TOKENS,
                check=check,
                conditions={"family": family, "composition_depth": depth},
            )
        )
    return out


class MathReasoningReferee(Referee):
    # The player loads an 8 GB base model before it can answer anything.
    readiness_timeout_s = 900.0

    def play_game(self, ctx: RefereeContext, players: list[PlayerClient]) -> GameResult:
        clock = Clock()
        tasks = (ctx.config or {}).get("tasks", [])
        bridge = PlayerBridge(players[0])

        status = bridge.status()
        families_items = build_items(ctx.seed, tasks)

        if policy_violation(status) is not None:
            # The adapter is not usable, so there is nothing to measure. Returning here
            # rather than generating anyway is the difference between a wasted GPU hour
            # and a cheap, correct zero.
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

        outcomes, records = evaluate_families(bridge, families_items)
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
    MathReasoningReferee().run()
