"""Structural validation of a submitted LoRA adapter.

This runs **before** any GPU is provisioned, and that ordering is the whole point. A
batch adapter evaluation costs real GPU minutes per submission; a malformed adapter that
reaches the scorer wastes that, and a miner who finds out at end-of-round that their
file had the wrong rank has lost a round and a submission fee for a typo.

So every rule here is checkable from the file alone, on CPU, in milliseconds, and
returns a *typed rejection* naming the exact rule broken — the same contract
`aurelius_steering` uses for steering vectors, for the same reason.

What this module deliberately does not do is judge quality. It answers one question:
can this file be applied to the declared base model at all.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class Rejection(str, Enum):
    """Why an adapter was refused. Stable strings — miners and dashboards read these."""

    UNREADABLE = "unreadable_file"
    MISSING_METADATA = "missing_metadata"
    WRONG_BASE_MODEL = "wrong_base_model"
    NO_ADAPTER_TENSORS = "no_adapter_tensors"
    UNPAIRED_TENSOR = "unpaired_lora_tensor"
    RANK_MISMATCH = "rank_mismatch"
    RANK_OUT_OF_BOUNDS = "rank_out_of_bounds"
    BAD_DTYPE = "bad_dtype"
    NON_FINITE = "non_finite_values"
    SHAPE_MISMATCH = "shape_mismatch"
    UNKNOWN_TARGET_MODULE = "unknown_target_module"
    TOO_LARGE = "adapter_too_large"


@dataclass
class AdapterSpec:
    """What a competition round will accept.

    `allowed_modules` are regexes matched against the module path inside each tensor
    name. Pinning them matters: an adapter that targets modules the competition did not
    declare cannot be compared like-for-like against one that did, and silently applying
    it would make the leaderboard meaningless.
    """

    base_model: str
    max_rank: int
    min_rank: int = 1
    max_bytes: int = 600 * 1024 * 1024
    allowed_dtypes: tuple[str, ...] = ("F16", "BF16", "F32")
    allowed_modules: tuple[str, ...] = (
        r"q_proj", r"k_proj", r"v_proj", r"o_proj",
        r"gate_proj", r"up_proj", r"down_proj",
    )


@dataclass
class AdapterFacts:
    """What the file turned out to contain, once accepted."""

    base_model: str
    rank: int
    num_layers_touched: int
    target_modules: list[str]
    total_parameters: int
    size_bytes: int
    declared: dict[str, str] = field(default_factory=dict)


@dataclass
class ValidationResult:
    accepted: bool
    rejection: Rejection | None = None
    reason: str = ""
    facts: AdapterFacts | None = None

    @staticmethod
    def reject(kind: Rejection, reason: str) -> "ValidationResult":
        return ValidationResult(accepted=False, rejection=kind, reason=reason)


#: `base_model.model.layers.11.self_attn.q_proj.lora_A.weight` and friends.
_LORA_NAME = re.compile(r"^(?P<prefix>.+?)\.lora_(?P<side>A|B)(?:\.weight)?$")


def validate_adapter(path: str, spec: AdapterSpec) -> ValidationResult:
    """Check a `.safetensors` LoRA adapter against a round's spec.

    Reads the header only where it can, so an oversized or malformed file is refused
    without loading hundreds of megabytes of weights into memory.
    """
    from safetensors import safe_open  # imported lazily: not needed to import this module

    try:
        import os

        size = os.path.getsize(path)
    except OSError as exc:
        return ValidationResult.reject(Rejection.UNREADABLE, f"cannot stat file: {exc}")

    if size > spec.max_bytes:
        return ValidationResult.reject(
            Rejection.TOO_LARGE,
            f"adapter is {size / 1e6:.1f} MB, limit is {spec.max_bytes / 1e6:.0f} MB",
        )

    try:
        with safe_open(path, framework="numpy") as handle:
            metadata = handle.metadata() or {}
            keys = list(handle.keys())
            tensors = {k: handle.get_tensor(k) for k in keys}
    except Exception as exc:  # noqa: BLE001 - the file is attacker-controlled
        return ValidationResult.reject(Rejection.UNREADABLE, f"not a readable safetensors file: {exc}")

    declared_base = metadata.get("base_model")
    if not declared_base:
        return ValidationResult.reject(
            Rejection.MISSING_METADATA,
            "metadata must declare `base_model`; add it when saving the adapter",
        )
    if declared_base != spec.base_model:
        return ValidationResult.reject(
            Rejection.WRONG_BASE_MODEL,
            f"adapter declares base_model {declared_base!r}, round requires {spec.base_model!r}",
        )

    pairs: dict[str, dict[str, Any]] = {}
    for name, tensor in tensors.items():
        match = _LORA_NAME.match(name)
        if not match:
            continue
        pairs.setdefault(match.group("prefix"), {})[match.group("side")] = (name, tensor)

    if not pairs:
        return ValidationResult.reject(
            Rejection.NO_ADAPTER_TENSORS,
            "no `lora_A`/`lora_B` tensor pairs found; is this a LoRA adapter?",
        )

    ranks: set[int] = set()
    modules: set[str] = set()
    layers: set[str] = set()
    total_params = 0

    for prefix, sides in sorted(pairs.items()):
        if "A" not in sides or "B" not in sides:
            missing = "lora_B" if "A" in sides else "lora_A"
            return ValidationResult.reject(
                Rejection.UNPAIRED_TENSOR, f"{prefix} is missing its {missing} tensor"
            )

        (a_name, a), (b_name, b) = sides["A"], sides["B"]

        for name, tensor in ((a_name, a), (b_name, b)):
            dtype = _dtype_name(tensor)
            if dtype not in spec.allowed_dtypes:
                return ValidationResult.reject(
                    Rejection.BAD_DTYPE,
                    f"{name} has dtype {dtype}, allowed: {', '.join(spec.allowed_dtypes)}",
                )
            if tensor.ndim != 2:
                return ValidationResult.reject(
                    Rejection.SHAPE_MISMATCH, f"{name} must be 2-D, got shape {tensor.shape}"
                )
            if not _all_finite(tensor):
                return ValidationResult.reject(
                    Rejection.NON_FINITE, f"{name} contains NaN or infinity"
                )
            total_params += int(tensor.size)

        # Convention: lora_A is (r, in_features), lora_B is (out_features, r).
        if a.shape[0] != b.shape[1]:
            return ValidationResult.reject(
                Rejection.RANK_MISMATCH,
                f"{prefix}: lora_A rank {a.shape[0]} does not match lora_B rank {b.shape[1]}",
            )
        ranks.add(int(a.shape[0]))

        module = prefix.rsplit(".", 1)[-1]
        if not any(re.search(pattern, module) for pattern in spec.allowed_modules):
            return ValidationResult.reject(
                Rejection.UNKNOWN_TARGET_MODULE,
                f"{prefix} targets {module!r}, which this round does not allow "
                f"(allowed: {', '.join(spec.allowed_modules)})",
            )
        modules.add(module)
        layers.add(prefix.rsplit(".", 2)[0] if "." in prefix else prefix)

    if len(ranks) != 1:
        return ValidationResult.reject(
            Rejection.RANK_MISMATCH,
            f"adapter mixes ranks {sorted(ranks)}; every pair must share one rank",
        )

    rank = ranks.pop()
    if not spec.min_rank <= rank <= spec.max_rank:
        return ValidationResult.reject(
            Rejection.RANK_OUT_OF_BOUNDS,
            f"rank {rank} is outside this round's range [{spec.min_rank}, {spec.max_rank}]",
        )

    return ValidationResult(
        accepted=True,
        facts=AdapterFacts(
            base_model=declared_base,
            rank=rank,
            num_layers_touched=len(layers),
            target_modules=sorted(modules),
            total_parameters=total_params,
            size_bytes=size,
            declared={k: v for k, v in metadata.items() if k != "base_model"},
        ),
    )


def _dtype_name(tensor: np.ndarray) -> str:
    return {
        "float16": "F16",
        "bfloat16": "BF16",
        "float32": "F32",
        "float64": "F64",
    }.get(str(tensor.dtype), str(tensor.dtype).upper())


def _all_finite(tensor: np.ndarray) -> bool:
    """Finiteness check that copes with bfloat16, which numpy cannot inspect directly."""
    try:
        return bool(np.all(np.isfinite(tensor)))
    except TypeError:
        viewed = tensor.view(np.uint16).astype(np.uint32) << 16
        return bool(np.all(np.isfinite(viewed.view(np.float32))))


def describe_rejection(result: ValidationResult) -> str:
    """One line a miner can act on."""
    if result.accepted:
        return "accepted"
    return f"{result.rejection.value}: {result.reason}"


def adapter_parameter_count(hidden_sizes: dict[str, tuple[int, int]], rank: int) -> int:
    """Parameters a rank-`rank` adapter would have over the given module shapes.

    Useful for sizing a round before announcing it: on a 4B model with all seven
    projection modules adapted across every layer, parameter count is roughly
    `rank * 2.06M`, so rank 32 is about 132 MB in fp16 and rank 128 about 528 MB.
    Those numbers decide whether a round's rank ceiling fits the submission size limit.
    """
    return sum(rank * (fan_in + fan_out) for fan_in, fan_out in hidden_sizes.values())
