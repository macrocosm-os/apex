"""Player-safe half of the LoRA adapter evaluator.

Everything in this package is copied into the PLAYER image, so everything in it is
readable by a miner. Nothing to do with how a round is generated or scored belongs here;
all of that lives in `_shared/lora_referee/`, which only the referee image copies.

`validation.py` is a port of
`apex/shared/competition/src/competition/lora_adapter/validation.py`, with one fix to its
loader (see the module docstring). It was not re-derived: it was already written and
already tested, and the rules it enforces are published in each competition's README.
The only repo-local addition is `policy.py`, which pins the one `AdapterSpec` all three
competitions share.
"""

from .policy import ROUND_SPEC, BASE_MODEL, MAX_RANK, MAX_ADAPTER_BYTES
from .validation import (
    AdapterFacts,
    AdapterSpec,
    Rejection,
    ValidationResult,
    describe_rejection,
    validate_adapter,
)

__all__ = [
    "AdapterFacts",
    "AdapterSpec",
    "BASE_MODEL",
    "MAX_ADAPTER_BYTES",
    "MAX_RANK",
    "ROUND_SPEC",
    "Rejection",
    "ValidationResult",
    "describe_rejection",
    "validate_adapter",
]
