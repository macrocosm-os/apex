"""Turn family outcomes into the one number the platform stores.

Separated from `harness.py` so the shape of the final result is readable on its own:
policy re-check, then environments, then retention, then the two gates, then the score.
"""

from __future__ import annotations

from typing import Any

from gym_v1.referee import GameResult
from lora_eval.policy import ROUND_SPEC

from .harness import Clock, FamilyOutcome
from .scoring import AdapterResult, EnvironmentScore, RetentionScore, score_adapter, to_eval_metadata

#: The ceiling every family is normalised against: every item correct.
CEILING = 1.0


def policy_violation(status: dict[str, Any]) -> str | None:
    """Re-check the player's reported adapter facts against the round policy.

    The structural inspection of the submitted file necessarily happens in the player
    sandbox, because that is the only sandbox the file is written into. The player image
    is competition-built and a miner cannot change it, so this is not a trust boundary in
    the way a submission is — but the facts it reports are re-checked here anyway, so
    that the rank ceiling, the module allowlist and the base-model pin are enforced by
    the image that owns the score and not only by the image that owns the weights.
    """
    if not status.get("accepted"):
        return str(status.get("reason") or "adapter was not accepted")

    facts = status.get("facts")
    if not isinstance(facts, dict):
        return "player accepted an adapter but reported no facts about it"

    declared = facts.get("base_model")
    if declared != ROUND_SPEC.base_model:
        return f"wrong_base_model: {declared!r} is not {ROUND_SPEC.base_model!r}"

    rank = facts.get("rank")
    if not isinstance(rank, int) or isinstance(rank, bool):
        return f"rank_out_of_bounds: rank {rank!r} is not an integer"
    if not ROUND_SPEC.min_rank <= rank <= ROUND_SPEC.max_rank:
        return f"rank_out_of_bounds: rank {rank} outside [{ROUND_SPEC.min_rank}, {ROUND_SPEC.max_rank}]"

    size = facts.get("size_bytes")
    if isinstance(size, (int, float)) and size > ROUND_SPEC.max_bytes:
        return f"adapter_too_large: {size} bytes exceeds {ROUND_SPEC.max_bytes}"

    modules = facts.get("target_modules")
    if not isinstance(modules, list) or not modules:
        return "unknown_target_module: no target modules reported"
    import re

    for module in modules:
        if not any(re.search(pattern, str(module)) for pattern in ROUND_SPEC.allowed_modules):
            return f"unknown_target_module: {module!r} is not in this round's allowlist"

    return None


def build_result(
    competition: str,
    outcomes: list[FamilyOutcome],
    retention_adapter: float,
    retention_base: float,
    retention_items: int,
    status: dict[str, Any],
    records: list[dict[str, Any]],
    clock: Clock,
    seed_free_notes: dict[str, Any] | None = None,
) -> GameResult:
    """Assemble the final GameResult, gates included.

    A rejected adapter produces a scored zero with the rejection reason attached, not an
    error: the submission was evaluated and found to be unusable, which is a result.
    """
    violation = policy_violation(status)

    environments = [
        EnvironmentScore(
            name=outcome.name,
            raw=outcome.adapter_rate,
            baseline=outcome.base_rate,
            ceiling=CEILING,
            held_out=True,
        )
        for outcome in outcomes
    ]
    retention = RetentionScore(raw=retention_adapter, baseline=retention_base)

    if violation is not None:
        result = AdapterResult(
            score=0.0,
            min_headroom=0.0,
            mean_headroom=0.0,
            environments=environments,
            retention=retention,
            gated=True,
            gate_reason=f"adapter rejected: {violation}",
        )
    else:
        result = score_adapter(environments, retention)

    metadata = to_eval_metadata(result, competition=competition, provenance="apex-competitions-lora")
    metadata["details"].update(
        {
            "families": [
                {
                    "name": o.name,
                    "items": o.total,
                    "adapter_rate": o.adapter_rate,
                    "base_rate": o.base_rate,
                    "faults": o.faults,
                }
                for o in outcomes
            ],
            "retention_items": retention_items,
            "retention_adapter_rate": retention_adapter,
            "retention_base_rate": retention_base,
            "adapter_status": status,
            "per_item": records,
            # Reported, never scored. Wall clock is a boundary in this competition and
            # nothing else.
            "eval_time_in_seconds": clock.elapsed(),
            **(seed_free_notes or {}),
        }
    )

    return GameResult(
        raw_scores=[result.score],
        winner=0 if result.score > 0 else -1,
        terminal_reason=result.gate_reason or "scored",
        steps=sum(o.total for o in outcomes),
        metadata=metadata,
    )
