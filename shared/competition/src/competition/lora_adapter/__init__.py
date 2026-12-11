"""lora_adapter — a reusable base-model-plus-adapter evaluator for Apex.

Generalises the pattern `aurelius_steering` proved: a frozen, pinned base model, a small
artifact submitted as safetensors, structural validation before any GPU is provisioned,
and a headroom-normalised score gated on a second check that closes the degenerate
strategy.

`validation.py` and `scoring.py` run on CPU and are fully testable here. The GPU scorer
that applies an adapter and runs rollouts is not in this package: it binds to the RL
product's rollout service, and stubbing it would create a second, diverging
implementation of something that already exists.
"""

from .scoring import AdapterResult, EnvironmentScore, RetentionScore, score_adapter, to_eval_metadata
from .validation import AdapterFacts, AdapterSpec, Rejection, ValidationResult, validate_adapter

__all__ = [
    "AdapterFacts",
    "AdapterResult",
    "AdapterSpec",
    "EnvironmentScore",
    "Rejection",
    "RetentionScore",
    "ValidationResult",
    "score_adapter",
    "to_eval_metadata",
    "validate_adapter",
]
