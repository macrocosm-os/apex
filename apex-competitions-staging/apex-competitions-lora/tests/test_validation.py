"""Real tests for the adapter validator and the gates. No GPU, no model, no mocking.

Every case here writes an actual safetensors file and runs the real `validate_adapter`
against the real round policy, or runs the real `score_adapter` over hand-built
environment scores. Nothing in this file is simulated: if it passes, the validator and
the gates behave as described.

Run it:

    PYTHONPATH=_shared:tools python tests/test_validation.py
"""

from __future__ import annotations

import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

from lora_eval import ROUND_SPEC, Rejection, validate_adapter
from lora_referee.scoring import EnvironmentScore, RetentionScore, score_adapter
from make_adapter import BASE_MODEL, SHAPES, build, to_bytes, write_safetensors

TMP = Path(tempfile.mkdtemp(prefix="lora-validation-"))
RESULTS: list[tuple[bool, str]] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    RESULTS.append((bool(condition), f"{name}{(' — ' + detail) if detail and not condition else ''}"))


def adapter(filename: str, metadata=None, **kwargs) -> str:
    """Write a small but structurally complete adapter (2 layers keeps the files quick)."""
    path = str(TMP / filename)
    kwargs.setdefault("layers", 2)
    write_safetensors(path, build(**kwargs), metadata or {"base_model": BASE_MODEL})
    return path


def verdict(path: str):
    return validate_adapter(path, ROUND_SPEC)


# --------------------------------------------------------------------- acceptance


def test_accepts_fp16_and_bf16() -> None:
    for dtype in ("F16", "BF16"):
        result = verdict(adapter(f"ok-{dtype}.safetensors", rank=8, dtype=dtype))
        check(f"accepts a well-formed {dtype} adapter", result.accepted, result.reason)
        if result.accepted:
            check(f"{dtype}: reports the rank", result.facts.rank == 8, str(result.facts.rank))
            check(
                f"{dtype}: reports all seven target modules",
                len(result.facts.target_modules) == 7,
                str(result.facts.target_modules),
            )
            check(
                f"{dtype}: parameter count matches 2*r*(fan_in+fan_out) per module",
                result.facts.total_parameters == 8 * 2 * (sum(a + b for a, b in SHAPES.values())),
            )


def test_accepts_at_the_rank_ceiling() -> None:
    result = verdict(adapter("ceiling.safetensors", rank=ROUND_SPEC.max_rank, layers=1))
    check("accepts an adapter at exactly the rank ceiling", result.accepted, result.reason)


def test_accepts_a_subset_of_modules() -> None:
    result = verdict(adapter("subset.safetensors", rank=4, modules=("self_attn.q_proj", "self_attn.v_proj")))
    check("accepts an adapter that targets only some allowed modules", result.accepted, result.reason)


# ---------------------------------------------------------------------- rejection


def test_rejects_missing_metadata() -> None:
    path = str(TMP / "no-meta.safetensors")
    write_safetensors(path, build(rank=4, layers=1), {})
    check("refuses a file with no base_model metadata", verdict(path).rejection is Rejection.MISSING_METADATA)


def test_rejects_wrong_base_model() -> None:
    path = adapter("wrong-base.safetensors", metadata={"base_model": "meta-llama/Llama-3.2-3B"}, rank=4, layers=1)
    check("refuses an adapter for another base model", verdict(path).rejection is Rejection.WRONG_BASE_MODEL)


def test_rejects_a_file_with_no_adapter_tensors() -> None:
    path = str(TMP / "not-an-adapter.safetensors")
    data = to_bytes(np.zeros((4, 4)), "F16")
    write_safetensors(path, {"weight": ("F16", (4, 4), data)}, {"base_model": BASE_MODEL})
    check("refuses a file that is not a LoRA adapter", verdict(path).rejection is Rejection.NO_ADAPTER_TENSORS)


def test_rejects_an_unpaired_tensor() -> None:
    tensors = build(rank=4, layers=1)
    dropped = next(k for k in tensors if k.endswith("lora_B.weight"))
    del tensors[dropped]
    path = str(TMP / "unpaired.safetensors")
    write_safetensors(path, tensors, {"base_model": BASE_MODEL})
    check("refuses lora_A without its lora_B", verdict(path).rejection is Rejection.UNPAIRED_TENSOR)


def test_rejects_mixed_ranks() -> None:
    tensors = build(rank=4, layers=1, modules=("self_attn.q_proj",))
    tensors.update(build(rank=8, layers=1, modules=("self_attn.v_proj",)))
    path = str(TMP / "mixed-rank.safetensors")
    write_safetensors(path, tensors, {"base_model": BASE_MODEL})
    check("refuses an adapter that mixes ranks", verdict(path).rejection is Rejection.RANK_MISMATCH)


def test_rejects_a_mismatched_pair() -> None:
    out_features, in_features = SHAPES["self_attn.q_proj"]
    prefix = "base_model.model.model.layers.0.self_attn.q_proj"
    tensors = {
        f"{prefix}.lora_A.weight": ("F16", (4, in_features), to_bytes(np.zeros((4, in_features)), "F16")),
        f"{prefix}.lora_B.weight": ("F16", (out_features, 9), to_bytes(np.zeros((out_features, 9)), "F16")),
    }
    path = str(TMP / "pair-mismatch.safetensors")
    write_safetensors(path, tensors, {"base_model": BASE_MODEL})
    check("refuses a pair whose inner dimensions disagree", verdict(path).rejection is Rejection.RANK_MISMATCH)


def test_rejects_rank_out_of_bounds() -> None:
    path = adapter("over-rank.safetensors", rank=ROUND_SPEC.max_rank + 1, layers=1, modules=("self_attn.k_proj",))
    check("refuses a rank above the ceiling", verdict(path).rejection is Rejection.RANK_OUT_OF_BOUNDS)


def test_rejects_fp32() -> None:
    path = str(TMP / "fp32.safetensors")
    write_safetensors(path, build(rank=4, layers=1, dtype="F32"), {"base_model": BASE_MODEL})
    check("refuses fp32 tensors", verdict(path).rejection is Rejection.BAD_DTYPE)


def test_rejects_non_finite_fp16() -> None:
    out_features, in_features = SHAPES["self_attn.q_proj"]
    a = np.zeros((4, in_features))
    a[0, 0] = np.nan
    prefix = "base_model.model.model.layers.0.self_attn.q_proj"
    tensors = {
        f"{prefix}.lora_A.weight": ("F16", (4, in_features), to_bytes(a, "F16")),
        f"{prefix}.lora_B.weight": ("F16", (out_features, 4), to_bytes(np.zeros((out_features, 4)), "F16")),
    }
    path = str(TMP / "nan16.safetensors")
    write_safetensors(path, tensors, {"base_model": BASE_MODEL})
    check("refuses NaN in fp16", verdict(path).rejection is Rejection.NON_FINITE)


def test_rejects_non_finite_bf16() -> None:
    """The case the upstream loader could never reach: bfloat16 NaN and infinity."""
    out_features, in_features = SHAPES["self_attn.q_proj"]
    for label, poison in (("NaN", np.nan), ("infinity", np.inf)):
        a = np.zeros((4, in_features))
        a[1, 2] = poison
        prefix = "base_model.model.model.layers.0.self_attn.q_proj"
        tensors = {
            f"{prefix}.lora_A.weight": ("BF16", (4, in_features), to_bytes(a, "BF16")),
            f"{prefix}.lora_B.weight": ("BF16", (out_features, 4), to_bytes(np.zeros((out_features, 4)), "BF16")),
        }
        path = str(TMP / f"bad-bf16-{label}.safetensors")
        write_safetensors(path, tensors, {"base_model": BASE_MODEL})
        result = verdict(path)
        check(f"refuses {label} in bfloat16", result.rejection is Rejection.NON_FINITE, result.reason)


def test_rejects_a_one_dimensional_tensor() -> None:
    prefix = "base_model.model.model.layers.0.self_attn.q_proj"
    tensors = {
        f"{prefix}.lora_A.weight": ("F16", (8,), to_bytes(np.zeros(8), "F16")),
        f"{prefix}.lora_B.weight": ("F16", (8,), to_bytes(np.zeros(8), "F16")),
    }
    path = str(TMP / "one-d.safetensors")
    write_safetensors(path, tensors, {"base_model": BASE_MODEL})
    check("refuses a tensor that is not 2-D", verdict(path).rejection is Rejection.SHAPE_MISMATCH)


def test_rejects_a_module_outside_the_allowlist() -> None:
    prefix = "base_model.model.model.lm_head"
    tensors = {
        f"{prefix}.lora_A.weight": ("F16", (4, 2560), to_bytes(np.zeros((4, 2560)), "F16")),
        f"{prefix}.lora_B.weight": ("F16", (2560, 4), to_bytes(np.zeros((2560, 4)), "F16")),
    }
    path = str(TMP / "lm-head.safetensors")
    write_safetensors(path, tensors, {"base_model": BASE_MODEL})
    check("refuses a module outside the allowlist", verdict(path).rejection is Rejection.UNKNOWN_TARGET_MODULE)


def test_rejects_an_oversized_file() -> None:
    path = str(TMP / "huge.bin")
    with open(path, "wb") as handle:
        handle.truncate(ROUND_SPEC.max_bytes + 1)
    check("refuses a file over the size cap", verdict(path).rejection is Rejection.TOO_LARGE)


def test_rejects_unreadable_files() -> None:
    cases = {
        "garbage.bin": b"not safetensors at all, just bytes",
        "empty.bin": b"",
        "truncated.bin": struct.pack("<Q", 1 << 40) + b"{}",
        "torch-pickle.pt": b"PK\x03\x04" + b"\x00" * 64,
    }
    for filename, payload in cases.items():
        path = str(TMP / filename)
        Path(path).write_bytes(payload)
        result = verdict(path)
        check(f"refuses {filename} as unreadable", result.rejection is Rejection.UNREADABLE, result.reason)


def test_rejects_offsets_outside_the_file() -> None:
    """A header that claims more data than the file holds must not read past the end."""
    import json

    header = {
        "__metadata__": {"base_model": BASE_MODEL},
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": {
            "dtype": "F16",
            "shape": [4, 2560],
            "data_offsets": [0, 10_000_000],
        },
    }
    encoded = json.dumps(header).encode()
    path = str(TMP / "bad-offsets.safetensors")
    Path(path).write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"\x00" * 16)
    result = verdict(path)
    check("refuses offsets that run past the end of the file", result.rejection is Rejection.UNREADABLE, result.reason)


# -------------------------------------------------------------------------- gates


def envs(values: dict[str, tuple[float, float]]) -> list[EnvironmentScore]:
    return [EnvironmentScore(name=k, raw=raw, baseline=base) for k, (raw, base) in values.items()]


def test_minimum_not_mean() -> None:
    specialist = envs({"a": (0.95, 0.40), "b": (0.40, 0.40), "c": (0.40, 0.40)})
    result = score_adapter(specialist, RetentionScore(raw=0.9, baseline=0.9))
    check("a single-family specialist scores zero", result.score == 0.0, str(result.score))
    check("its mean would have rewarded it", result.mean_headroom > 0.25, str(result.mean_headroom))
    check("the score is the minimum, not the mean", result.score == result.min_headroom)


def test_uniform_improvement_scores() -> None:
    uniform = envs({"a": (0.55, 0.40), "b": (0.55, 0.40), "c": (0.55, 0.40)})
    result = score_adapter(uniform, RetentionScore(raw=0.9, baseline=0.9))
    check("a uniform improver scores above zero", result.score > 0.2, str(result.score))
    check("a uniform improver is not gated", not result.gated, result.gate_reason)


def test_retention_gate() -> None:
    strong = envs({"a": (0.90, 0.40), "b": (0.90, 0.40)})
    result = score_adapter(strong, RetentionScore(raw=0.50, baseline=0.90))
    check("the retention gate zeroes a forgetter", result.score == 0.0)
    check("the retention gate says why", "retention gate" in result.gate_reason)
    check("the headroom it bought is still reported", result.min_headroom > 0.8, str(result.min_headroom))


def test_retention_floor_is_exact() -> None:
    strong = envs({"a": (0.90, 0.40)})
    at_floor = score_adapter(strong, RetentionScore(raw=0.90, baseline=1.00))
    below = score_adapter(strong, RetentionScore(raw=0.8999, baseline=1.00))
    check("retention of exactly 90% passes", not at_floor.gated, at_floor.gate_reason)
    check("retention just under 90% fails", below.gated)


def test_pareto_gate() -> None:
    trader = envs({"a": (0.90, 0.40), "b": (0.30, 0.40)})
    result = score_adapter(trader, RetentionScore(raw=0.9, baseline=0.9))
    check("the Pareto gate zeroes a trade", result.score == 0.0)
    check("the Pareto gate names the environment", "b regressed" in result.gate_reason, result.gate_reason)


def test_pareto_tolerance() -> None:
    noisy = envs({"a": (0.90, 0.40), "b": (0.36, 0.40)})
    result = score_adapter(noisy, RetentionScore(raw=0.9, baseline=0.9))
    check("a 4-point regression is tolerated as noise", not result.gated, result.gate_reason)
    check("but it still scores zero, through the minimum", result.score == 0.0, str(result.score))


def test_saturated_environment() -> None:
    saturated = envs({"a": (1.0, 1.0), "b": (0.9, 0.4)})
    result = score_adapter(saturated, RetentionScore(raw=0.9, baseline=0.9))
    check("an environment at its ceiling does not divide by zero", result.score == 0.0)


def test_every_environment_counts() -> None:
    with_failure = envs({"a": (0.9, 0.4), "b": (0.0, 0.0)})
    result = score_adapter(with_failure, RetentionScore(raw=0.9, baseline=0.9))
    check(
        "an environment that produced nothing still counts in the aggregate",
        len(result.environments) == 2 and result.score == 0.0,
    )


def main() -> None:
    for name, function in sorted(globals().items()):
        if name.startswith("test_") and callable(function):
            try:
                function()
            except Exception as exc:  # noqa: BLE001
                RESULTS.append((False, f"{name} raised {type(exc).__name__}: {exc}"))

    failures = [message for ok, message in RESULTS if not ok]
    for ok, message in RESULTS:
        print(f"  {'PASS' if ok else 'FAIL'}  {message}")
    print(f"\n{len(RESULTS) - len(failures)}/{len(RESULTS)} checks passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
