"""The adapter policy every round in this repo enforces.

One policy across all three competitions on purpose: the base model is fixed, so an
adapter that is legal for one is legal for all, and a miner can carry tooling between
them. The numbers below are arithmetic, not taste.

Base model shapes (Qwen3-4B: 36 layers, hidden 2560, q 4096, kv 1024, mlp 9728), with
all seven projection modules adapted on every layer:

    per layer = r * (2560+4096)  q_proj
              + r * (2560+1024)  k_proj
              + r * (2560+1024)  v_proj
              + r * (4096+2560)  o_proj
              + r * (2560+9728)  gate_proj
              + r * (2560+9728)  up_proj
              + r * (9728+2560)  down_proj
              = 57_344 * r
    whole model = 36 * 57_344 * r = 2_064_384 * r  (~2.06M parameters per unit of rank)

In fp16 that is 4.13 MB per unit of rank, so rank 32 is ~132 MB and rank 64 is ~264 MB.
`MAX_RANK = 64` therefore caps a legal adapter at ~264 MB and `MAX_ADAPTER_BYTES` sits
just above it. The byte cap alone is a weak defence — it would also admit, say, a dense
delta on a handful of layers — so the structural checks (`lora_A`/`lora_B` pairing, a
single consistent rank, a module allowlist) are what actually keep a full fine-tune from
arriving dressed as an adapter. The byte cap is only there to refuse the obviously
oversized file before anything is parsed.

fp32 is not accepted: it doubles the bytes for no representational benefit at these
ranks, and allowing it would force the byte cap to 530 MB for the same rank ceiling.
Cast to bf16 or fp16 when saving.
"""

from __future__ import annotations

from .validation import AdapterSpec

#: Frozen for every round of every competition in this repo. Pinned by name because the
#: player image bakes these exact weights in; an adapter that declares anything else is
#: refused rather than silently applied to a model it was not trained against.
BASE_MODEL = "Qwen/Qwen3-4B"

PARAMS_PER_RANK = 2_064_384
MAX_RANK = 64
MIN_RANK = 1
MAX_ADAPTER_BYTES = 288 * 1024 * 1024

ROUND_SPEC = AdapterSpec(
    base_model=BASE_MODEL,
    max_rank=MAX_RANK,
    min_rank=MIN_RANK,
    max_bytes=MAX_ADAPTER_BYTES,
    allowed_dtypes=("F16", "BF16"),
    allowed_modules=(
        r"q_proj", r"k_proj", r"v_proj", r"o_proj",
        r"gate_proj", r"up_proj", r"down_proj",
    ),
)
