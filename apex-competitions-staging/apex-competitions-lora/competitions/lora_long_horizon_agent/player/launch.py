"""lora_long_horizon_agent gym_v1 PLAYER server (the image's `entrypoints.evaluate.command`).

The miner's adapter is written by the platform to /app/adapter.pt and applied to the
frozen base model baked into this image. The server exposes /health, /reset and /act;
the referee sandbox drives it and does all the scoring. Nothing in this image knows what
the tasks are or how they are graded.

The adapter bytes are parsed as safetensors and never executed. See
`gym_v1`-adjacent `lora_eval/runtime.py` in this image for the details.
"""

from __future__ import annotations

import argparse

from lora_eval.server import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    run(port=args.port, max_new_tokens_cap=256)
