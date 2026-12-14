"""Referee-only half of the LoRA adapter evaluator.

Nothing in this package is copied into a player image. It holds the task generators'
driver, the retention control set, the grading aggregation and the two gates — every
part of the evaluation a miner must not be able to read or train on.

`scoring.py` is ported from
`apex/shared/competition/src/competition/lora_adapter/scoring.py` with one change
(minimum rather than mean across environments); the retention floor and the Pareto
tolerance are unchanged.
"""

from .assemble import build_result, policy_violation
from .harness import Clock, Item, PlayerBridge, evaluate_families, run_retention, write_record
from .rng import task_rng
from .scoring import AdapterResult, EnvironmentScore, RetentionScore, score_adapter, to_eval_metadata

__all__ = [
    "AdapterResult",
    "Clock",
    "EnvironmentScore",
    "Item",
    "PlayerBridge",
    "RetentionScore",
    "build_result",
    "evaluate_families",
    "policy_violation",
    "run_retention",
    "score_adapter",
    "task_rng",
    "to_eval_metadata",
    "write_record",
]
