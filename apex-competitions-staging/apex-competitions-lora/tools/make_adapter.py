"""Write a well-formed LoRA adapter file — a starting point and a test fixture.

With `lora_B` left at zero the adapter is an exact identity: applying it changes no
output at all, so it scores precisely the baseline. That makes it the honest floor of
the board and the right thing to submit first, before anything has been trained, to
check the whole path end to end: the file is accepted, the round runs, a score comes
back and it is zero because nothing was learned yet.

It writes the `safetensors` container directly, with no torch dependency, so the exact
bytes are visible:

    8 bytes   little-endian u64: length of the JSON header
    N bytes   JSON header: tensor name -> {dtype, shape, data_offsets}, plus __metadata__
    rest      the tensor data, concatenated in offset order

Usage:
    python tools/make_adapter.py out.safetensors --rank 16 --dtype BF16
    python tools/make_adapter.py out.safetensors --rank 16 --random    # not identity

The file must declare `base_model` in its metadata or it is refused: a LoRA adapter
without the model it was trained against is not a thing that can be applied.
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

BASE_MODEL = "Qwen/Qwen3-4B"

#: Qwen3-4B projection shapes as (out_features, in_features).
SHAPES = {
    "self_attn.q_proj": (4096, 2560),
    "self_attn.k_proj": (1024, 2560),
    "self_attn.v_proj": (1024, 2560),
    "self_attn.o_proj": (2560, 4096),
    "mlp.gate_proj": (9728, 2560),
    "mlp.up_proj": (9728, 2560),
    "mlp.down_proj": (2560, 9728),
}
LAYERS = 36


def to_bytes(array: np.ndarray, dtype: str) -> bytes:
    """Serialise a float array to F16 or BF16 bytes."""
    if dtype == "F16":
        return array.astype(np.float16).tobytes()
    if dtype == "BF16":
        # bfloat16 is the top 16 bits of a float32, round-to-nearest-even.
        as32 = array.astype(np.float32).view(np.uint32)
        rounded = ((as32 >> 16) & 1).astype(np.uint32) + np.uint32(0x7FFF)
        return (((as32 + rounded) >> 16).astype(np.uint16)).tobytes()
    if dtype == "F32":
        return array.astype(np.float32).tobytes()
    raise ValueError(f"unsupported dtype {dtype}")


def write_safetensors(path: str | Path, tensors: dict, metadata: dict[str, str]) -> None:
    """`tensors` maps name -> (dtype string, shape tuple, raw bytes)."""
    header: dict = {"__metadata__": {k: str(v) for k, v in metadata.items()}}
    blob = bytearray()
    for name, (dtype, shape, data) in tensors.items():
        start = len(blob)
        blob.extend(data)
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [start, len(blob)]}
    encoded = json.dumps(header).encode("utf-8")
    padding = (-len(encoded)) % 8
    encoded += b" " * padding
    Path(path).write_bytes(struct.pack("<Q", len(encoded)) + encoded + bytes(blob))


def build(
    rank: int,
    dtype: str = "BF16",
    layers: int = LAYERS,
    modules: tuple[str, ...] = tuple(SHAPES),
    random: bool = False,
    scale: float = 0.002,
) -> dict:
    tensors: dict = {}
    rng = np.random.default_rng(0)
    for layer in range(layers):
        for module in modules:
            out_features, in_features = SHAPES[module]
            prefix = f"base_model.model.model.layers.{layer}.{module}"
            # Convention: lora_A is (r, in_features), lora_B is (out_features, r).
            a = rng.standard_normal((rank, in_features)) * (1.0 / max(1, in_features)) ** 0.5
            b = rng.standard_normal((out_features, rank)) * scale if random else np.zeros((out_features, rank))
            tensors[f"{prefix}.lora_A.weight"] = (dtype, (rank, in_features), to_bytes(a, dtype))
            tensors[f"{prefix}.lora_B.weight"] = (dtype, (out_features, rank), to_bytes(b, dtype))
    return tensors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--dtype", default="BF16", choices=["F16", "BF16"])
    parser.add_argument("--layers", type=int, default=LAYERS)
    parser.add_argument("--random", action="store_true", help="non-zero lora_B (not an identity)")
    args = parser.parse_args()

    tensors = build(rank=args.rank, dtype=args.dtype, layers=args.layers, random=args.random)
    write_safetensors(args.out, tensors, {"base_model": BASE_MODEL, "rank": str(args.rank)})
    size = Path(args.out).stat().st_size
    print(f"wrote {args.out}: rank {args.rank}, {args.dtype}, {len(tensors)} tensors, {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
