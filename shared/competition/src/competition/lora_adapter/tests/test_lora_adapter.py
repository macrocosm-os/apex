"""Tests for the adapter validator and the gated scorer.

The validator tests build real safetensors files rather than mocking, because the
failure modes that matter (unpaired tensors, mixed ranks, non-finite weights) are
properties of the file format.
"""

import numpy as np
import pytest
from safetensors.numpy import save_file

from competition.lora_adapter import (
    AdapterSpec,
    EnvironmentScore,
    Rejection,
    RetentionScore,
    score_adapter,
    validate_adapter,
)

BASE = "Qwen/Qwen3-4B"


def write_adapter(tmp_path, rank=8, layers=2, dtype=np.float16, base=BASE, **overrides):
    tensors = {}
    for layer in range(layers):
        for module, (fan_in, fan_out) in {
            "q_proj": (2560, 4096),
            "down_proj": (9728, 2560),
        }.items():
            prefix = f"base_model.model.layers.{layer}.self_attn.{module}"
            tensors[f"{prefix}.lora_A.weight"] = np.random.randn(rank, fan_in).astype(dtype) * 0.01
            tensors[f"{prefix}.lora_B.weight"] = np.zeros((fan_out, rank), dtype=dtype)
    tensors.update(overrides.pop("extra_tensors", {}))
    for name in overrides.pop("drop_tensors", []):
        tensors.pop(name, None)
    path = tmp_path / "adapter.safetensors"
    save_file(tensors, str(path), metadata={"base_model": base, **overrides.pop("metadata", {})})
    return str(path)


def spec(**kw):
    return AdapterSpec(base_model=BASE, max_rank=kw.pop("max_rank", 64), **kw)


def test_accepts_a_well_formed_adapter(tmp_path):
    result = validate_adapter(write_adapter(tmp_path, rank=8), spec())
    assert result.accepted, result.reason
    assert result.facts.rank == 8
    assert set(result.facts.target_modules) == {"q_proj", "down_proj"}


def test_rejects_wrong_base_model(tmp_path):
    result = validate_adapter(write_adapter(tmp_path, base="meta-llama/Llama-3-8B"), spec())
    assert result.rejection is Rejection.WRONG_BASE_MODEL


def test_rejects_rank_above_ceiling(tmp_path):
    result = validate_adapter(write_adapter(tmp_path, rank=128), spec(max_rank=32))
    assert result.rejection is Rejection.RANK_OUT_OF_BOUNDS


def test_rejects_unpaired_tensor(tmp_path):
    path = write_adapter(
        tmp_path,
        layers=1,
        drop_tensors=["base_model.model.layers.0.self_attn.q_proj.lora_B.weight"],
    )
    assert validate_adapter(path, spec()).rejection is Rejection.UNPAIRED_TENSOR


def test_rejects_non_finite_weights(tmp_path):
    path = write_adapter(tmp_path, layers=1)
    from safetensors.numpy import load_file
    tensors = load_file(path)
    key = next(k for k in tensors if k.endswith("lora_A.weight"))
    tensors[key][0, 0] = np.nan
    save_file(tensors, path, metadata={"base_model": BASE})
    assert validate_adapter(path, spec()).rejection is Rejection.NON_FINITE


def test_rejects_disallowed_target_module(tmp_path):
    path = write_adapter(
        tmp_path,
        layers=1,
        extra_tensors={
            "base_model.model.layers.0.mlp.secret_proj.lora_A.weight": np.zeros((8, 16), np.float16),
            "base_model.model.layers.0.mlp.secret_proj.lora_B.weight": np.zeros((16, 8), np.float16),
        },
    )
    assert validate_adapter(path, spec()).rejection is Rejection.UNKNOWN_TARGET_MODULE


def test_rejects_file_that_is_not_an_adapter(tmp_path):
    path = tmp_path / "junk.safetensors"
    save_file({"weight": np.zeros((4, 4), np.float16)}, str(path), metadata={"base_model": BASE})
    assert validate_adapter(str(path), spec()).rejection is Rejection.NO_ADAPTER_TENSORS


def test_rejects_unreadable_file(tmp_path):
    path = tmp_path / "not_safetensors.bin"
    path.write_bytes(b"definitely not a safetensors file")
    assert validate_adapter(str(path), spec()).rejection is Rejection.UNREADABLE


# --- scoring -------------------------------------------------------------------

def envs(*values, baseline=0.3):
    return [EnvironmentScore(f"env{i}", raw=v, baseline=baseline) for i, v in enumerate(values)]


def test_scores_mean_headroom_when_both_gates_pass():
    result = score_adapter(envs(0.65, 0.65, 0.65), RetentionScore(raw=0.98, baseline=1.0))
    assert not result.gated
    assert result.score == pytest.approx(0.5, abs=1e-6)


def test_retention_gate_zeroes_a_catastrophic_forgetter():
    """The headline exploit: enormous task gains bought by destroying the model."""
    result = score_adapter(envs(0.95, 0.95, 0.95), RetentionScore(raw=0.55, baseline=1.0))
    assert result.gated and result.score == 0.0
    assert "retention gate" in result.gate_reason
    # Mean headroom is still reported, so the damage is visible rather than hidden.
    assert result.mean_headroom > 0.9


def test_pareto_gate_blocks_trading_one_environment_for_others():
    result = score_adapter(
        [
            EnvironmentScore("spiked", raw=0.95, baseline=0.3),
            EnvironmentScore("spiked2", raw=0.95, baseline=0.3),
            EnvironmentScore("sacrificed", raw=0.10, baseline=0.3),
        ],
        RetentionScore(raw=0.99, baseline=1.0),
    )
    assert result.gated and result.score == 0.0
    assert "sacrificed" in result.gate_reason


def test_small_regression_is_tolerated_as_sampling_noise():
    result = score_adapter(
        [
            EnvironmentScore("a", raw=0.60, baseline=0.3),
            EnvironmentScore("b", raw=0.28, baseline=0.3),
        ],
        RetentionScore(raw=0.99, baseline=1.0),
    )
    assert not result.gated


def test_headroom_is_comparable_across_easy_and_hard_environments():
    """Half the remaining headroom scores 0.5 whether the baseline was 0.1 or 0.8."""
    easy = EnvironmentScore("easy", raw=0.55, baseline=0.1)
    hard = EnvironmentScore("hard", raw=0.90, baseline=0.8)
    assert easy.headroom_captured == pytest.approx(0.5, abs=1e-6)
    assert hard.headroom_captured == pytest.approx(0.5, abs=1e-6)


def test_saturated_environment_cannot_divide_by_zero():
    assert EnvironmentScore("done", raw=1.0, baseline=1.0, ceiling=1.0).headroom_captured == 0.0
