"""Deterministic per-task randomness derived from the platform-injected SEED.

Tasks carry conditions, never seeds. The round input states what *kind* of problem each
family draws (family name, difficulty tier, how many items); the actual draw is made
here, inside the referee, from `SEED`. A miner who could read or predict the seed could
precompute every answer, so the seed never leaves this image and nothing derived from it
is written into an observation or a per-task record.

Separate labels keep one part of a generator stable when another changes: re-rolling the
distractor tools in a tool-use family does not move the target arguments.
"""

from __future__ import annotations

import hashlib
import random


def task_rng(seed: int, label: str, index: int = 0) -> random.Random:
    """A `random.Random` seeded from (SEED, label, index) via BLAKE2b.

    `random.Random` rather than numpy: the generators here draw from small discrete sets
    and shuffle lists, which is what the stdlib is good at, and it keeps the referee
    image free of a numpy pin it would otherwise only use for `choice`.
    """
    payload = f"apex-lora-v1|{seed}|{label}|{index}".encode()
    digest = hashlib.blake2b(payload, digest_size=32).digest()
    return random.Random(int.from_bytes(digest, "little"))
