"""Deterministic seeding for open-problem competitions.

Every instance in every round must be reproducible from (master_seed, track, nonce)
alone. Validators regenerate instances independently of the miner, and the incumbent
is re-scored each round, so a generator that drifts across numpy versions or platform
word sizes silently changes the leaderboard.

The rules this module enforces:

* All randomness derives from a BLAKE2b digest of the tuple, never from global state.
* Instance seeds are 32 raw bytes, matching the `[u8; 32]` seed the Rust eval path in
  `energy_arbitrage` already uses, so a competition can ship Python and Rust referees
  that agree instance-for-instance.
* `numpy.random.Generator(PCG64)` is the only sampler. `numpy.random.seed` and the
  legacy `RandomState` global are forbidden: they are process-global and a submission
  that touches them would perturb later instances.
"""

from __future__ import annotations

import hashlib

import numpy as np

SEED_BYTES = 32


def instance_seed(master_seed: int, track: str, nonce: int) -> bytes:
    """Return the 32-byte seed for one instance.

    `master_seed` is drawn per round by the orchestrator and withheld from miners until
    the round closes. `track` namespaces difficulty tiers so that two tracks of the same
    competition never collide on an instance, and `nonce` indexes instances in a round.
    """
    if nonce < 0:
        raise ValueError(f"nonce must be non-negative, got {nonce}")
    payload = b"|".join(
        (
            b"apex-openkit-v1",
            str(int(master_seed)).encode(),
            track.encode(),
            str(int(nonce)).encode(),
        )
    )
    return hashlib.blake2b(payload, digest_size=SEED_BYTES).digest()


def generator(seed: bytes) -> np.random.Generator:
    """Build a PCG64 generator from raw seed bytes.

    Bytes are folded through `SeedSequence` rather than `int.from_bytes` directly so the
    full 256 bits of entropy reach the state. Two generators built from the same bytes
    produce identical streams on every platform numpy supports.
    """
    if len(seed) != SEED_BYTES:
        raise ValueError(f"seed must be {SEED_BYTES} bytes, got {len(seed)}")
    entropy = int.from_bytes(seed, "little")
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy)))


def derive(seed: bytes, label: str) -> bytes:
    """Derive an independent sub-seed from an instance seed.

    Used when one instance needs several uncorrelated random structures — a graph and
    then a demand vector over it, say. Deriving beats drawing both from one generator
    because it keeps each structure stable when the other's sampling code changes.
    """
    return hashlib.blake2b(seed + b"/" + label.encode(), digest_size=SEED_BYTES).digest()
