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

PORTED VERBATIM from `apex/shared/competition/src/competition/lora_adapter/validation.py`
with ONE fix, in the loader only. The original read the file through
`safe_open(framework="numpy")`, which raises `data type 'bfloat16' not understood` on any
BF16 tensor — so every bfloat16 adapter was refused as `unreadable_file`, even though
BF16 is in the allowed dtype list and is what most LoRA trainers emit. The original's own
bfloat16 finiteness path (the uint16 view in `_all_finite`) could never be reached. The
upstream tests only ever wrote `np.float16`, which is why it stood.

The fix reads the safetensors header directly — the format is a u64 length, a JSON
header and a flat data blob — and presents each tensor as its declared dtype name plus
a raw numpy view. Every rule, every rejection code and every message is unchanged.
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


#: Byte width and numpy view type of each dtype safetensors can declare that we care
#: about. BF16 has no numpy dtype, so it is viewed as uint16 and reassembled when a
#: finiteness check needs real floats.
_DTYPE_VIEW: dict[str, tuple[int, Any]] = {
    "F64": (8, np.float64),
    "F32": (4, np.float32),
    "F16": (2, np.float16),
    "BF16": (2, np.uint16),
    "I64": (8, np.int64),
    "I32": (4, np.int32),
    "I16": (2, np.int16),
    "I8": (1, np.int8),
    "U8": (1, np.uint8),
    "BOOL": (1, np.bool_),
}


@dataclass
class _Tensor:
    """One tensor as the file declares it: a dtype name and a raw numpy view."""

    dtype_name: str
    shape: tuple[int, ...]
    data: np.ndarray

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        count = 1
        for dim in self.shape:
            count *= dim
        return count

    def finite(self) -> bool:
        """Finiteness check that copes with bfloat16, which numpy cannot inspect directly."""
        if self.dtype_name == "BF16":
            widened = self.data.astype(np.uint32) << np.uint32(16)
            return bool(np.all(np.isfinite(widened.view(np.float32))))
        if self.data.dtype.kind != "f":
            return True
        return bool(np.all(np.isfinite(self.data)))


def _read_safetensors(path: str) -> tuple[dict[str, str], dict[str, _Tensor]]:
    """Read a safetensors file's header and tensors without a framework binding.

    The file is attacker-controlled, so every field is treated as a claim: the header
    length must fit the file, every offset pair must be inside the blob and must match
    the shape and dtype it claims, and anything that does not is a read failure rather
    than an exception.
    """
    import struct

    with open(path, "rb") as handle:
        raw = handle.read()
    if len(raw) < 8:
        raise ValueError("file is too short to be safetensors")
    (header_len,) = struct.unpack("<Q", raw[:8])
    if header_len <= 0 or 8 + header_len > len(raw):
        raise ValueError("header length does not fit the file")
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("header is not an object")
    blob = memoryview(raw)[8 + header_len :]

    metadata = header.pop("__metadata__", {}) or {}
    if not isinstance(metadata, dict):
        raise ValueError("__metadata__ is not an object")

    tensors: dict[str, _Tensor] = {}
    for name, entry in header.items():
        if not isinstance(entry, dict):
            raise ValueError(f"{name}: entry is not an object")
        dtype = str(entry.get("dtype"))
        shape = tuple(int(d) for d in entry.get("shape", []))
        start, end = (int(x) for x in entry.get("data_offsets", (0, 0)))
        if dtype not in _DTYPE_VIEW:
            raise ValueError(f"{name}: unsupported dtype {dtype}")
        width, view = _DTYPE_VIEW[dtype]
        if start < 0 or end < start or end > len(blob):
            raise ValueError(f"{name}: data offsets lie outside the file")
        count = 1
        for dim in shape:
            count *= dim
        if end - start != count * width:
            raise ValueError(f"{name}: data length does not match its declared shape")
        array = np.frombuffer(blob[start:end], dtype=view).reshape(shape) if count else np.zeros(shape, view)
        tensors[name] = _Tensor(dtype_name=dtype, shape=shape, data=array)
    return {str(k): str(v) for k, v in metadata.items()}, tensors


def validate_adapter(path: str, spec: AdapterSpec) -> ValidationResult:
    """Check a `.safetensors` LoRA adapter against a round's spec.

    Reads the header first, so an oversized or malformed file is refused without
    trusting anything the rest of the file claims.
    """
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
        metadata, tensors = _read_safetensors(path)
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
            dtype = tensor.dtype_name
            if dtype not in spec.allowed_dtypes:
                return ValidationResult.reject(
                    Rejection.BAD_DTYPE,
                    f"{name} has dtype {dtype}, allowed: {', '.join(spec.allowed_dtypes)}",
                )
            if tensor.ndim != 2:
                return ValidationResult.reject(
                    Rejection.SHAPE_MISMATCH, f"{name} must be 2-D, got shape {tensor.shape}"
                )
            if not tensor.finite():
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
