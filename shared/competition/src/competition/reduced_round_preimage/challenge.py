"""Reduced-round preimage search on a toy ARX hash.

The hash is `MiniARX`, a small BLAKE/ChaCha-family construction written for this
competition: a 128-bit state of four 32-bit words, mixed by the standard ARX
quarter-round (add, rotate, xor) for a configurable number of rounds, producing a
64-bit digest. The round count is the difficulty knob. At full strength the best known
attack on a construction of this shape is brute force; reduced to a handful of rounds
the mixing is incomplete and structure is exploitable, which is the whole point of a
reduced-round cryptanalysis target.

A miner is given a set of 64-bit digests and must produce, for each, a 64-bit message
whose digest agrees with the target on as many leading bits as possible. Scoring is the
mean number of matching leading bits across the targets, so partial progress counts —
nobody is expected to land a full 64-bit preimage, and a competition that only paid out
on an exact hit would show a board of zeros forever.

Provenance: inspired by Yukon's HashSmash (Eigen Labs, with Zcash/Shielded Labs),
standard reduced-round preimage formulation, not a faithful reproduction of their
scoring. Their exact scoring function is not public; what is implemented here is the
textbook formulation of the same problem (reduced-round ARX hash, partial preimage
measured in matching leading bits) on a hash of our own, so the instances are ours while
the problem family is theirs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..openkit import Challenge, Track, Verdict
from ..openkit.rng import derive, generator

#: Digest width in bits. Also the ceiling on a single target's score.
DIGEST_BITS = 64
#: Message width in bits. The search space a miner ranges over.
MESSAGE_BITS = 64

_U32 = np.uint32
_IV = (_U32(0x6A09E667), _U32(0xBB67AE85), _U32(0x3C6EF372), _U32(0xA54FF53A))
#: Round constants, the fractional bits of sqrt(2..) as used by SHA-2. Any fixed
#: irrational-derived sequence does; what matters is that rounds are not identical,
#: so the permutation does not degenerate into a cheap self-similar map.
_RC = tuple(
    _U32(c)
    for c in (
        0x428A2F98, 0x71374491, 0xB5C0FBCF, 0xE9B5DBA5, 0x3956C25B, 0x59F111F1,
        0x923F82A4, 0xAB1C5ED5, 0xD807AA98, 0x12835B01, 0x243185BE, 0x550C7DC3,
        0x72BE5D74, 0x80DEB1FE, 0x9BDC06A7, 0xC19BF174, 0xE49B69C1, 0xEFBE4786,
        0x0FC19DC6, 0x240CA1CC, 0x2DE92C6F, 0x4A7484AA, 0x5CB0A9DC, 0x76F988DA,
        0x983E5152, 0xA831C66D, 0xB00327C8, 0xBF597FC7, 0xC6E00BF3, 0xD5A79147,
        0x06CA6351, 0x14292967,
    )
)
MAX_ROUNDS = len(_RC)


def _rotr(x: np.ndarray, n: int) -> np.ndarray:
    """Rotate a uint32 array right by `n`. Shifts on uint32 wrap for free."""
    return (x >> _U32(n)) | (x << _U32(32 - n))


def mini_arx(messages: np.ndarray, rounds: int, salt: tuple[int, int]) -> np.ndarray:
    """Hash a uint64 array of messages to a uint64 array of digests.

    Vectorised over the whole batch: a miner's search is a numpy loop over candidate
    blocks, not a Python loop over one message at a time, and the baseline has to be
    written the way a competent miner would write it.

    `salt` is per-instance, so a table precomputed against one round's instances is
    worthless against the next. It is part of the public instance, not a secret.
    """
    m = np.asarray(messages, dtype=np.uint64)
    hi = (m >> np.uint64(32)).astype(np.uint32)
    lo = (m & np.uint64(0xFFFFFFFF)).astype(np.uint32)

    v0 = np.full(m.shape, _IV[0] ^ _U32(salt[0] & 0xFFFFFFFF), dtype=np.uint32)
    v1 = np.full(m.shape, _IV[1] ^ _U32(salt[1] & 0xFFFFFFFF), dtype=np.uint32)
    v2 = np.full(m.shape, _IV[2], dtype=np.uint32)
    v3 = np.full(m.shape, _IV[3], dtype=np.uint32)

    v0 = v0 ^ hi
    v2 = v2 ^ lo

    for r in range(rounds):
        c = _RC[r % MAX_ROUNDS]
        # ChaCha/BLAKE2 quarter-round, twice per round with different rotations.
        v0 = v0 + v1 + c
        v3 = _rotr(v3 ^ v0, 16)
        v2 = v2 + v3
        v1 = _rotr(v1 ^ v2, 12)
        v0 = v0 + v1 + _RC[(r * 7 + 3) % MAX_ROUNDS]
        v3 = _rotr(v3 ^ v0, 8)
        v2 = v2 + v3
        v1 = _rotr(v1 ^ v2, 7)
        # Rotate the word order so the message words do not sit in fixed roles.
        v0, v1, v2, v3 = v1, v2, v3, v0

    top = (v0 ^ v2).astype(np.uint64)
    bot = (v1 ^ v3).astype(np.uint64)
    return (top << np.uint64(32)) | bot


def matching_leading_bits(a: int, b: int) -> int:
    """How many leading bits two 64-bit values agree on."""
    x = (int(a) ^ int(b)) & ((1 << DIGEST_BITS) - 1)
    if x == 0:
        return DIGEST_BITS
    return DIGEST_BITS - x.bit_length()


@dataclass(frozen=True)
class PreimageInstance:
    targets: np.ndarray  # (k,) uint64 digests to find preimages for
    rounds: int
    salt_a: int
    salt_b: int
    work_budget: int

    @property
    def k(self) -> int:
        return int(self.targets.shape[0])

    @property
    def salt(self) -> tuple[int, int]:
        return (self.salt_a, self.salt_b)


class ReducedRoundPreimage(Challenge):
    name = "reduced_round_preimage"
    summary = "Reduced-round hash preimage"
    provenance = (
        "Inspired by Yukon's HashSmash (Eigen Labs, with Zcash/Shielded Labs); standard "
        "reduced-round preimage formulation, not a faithful reproduction of their "
        "scoring. The hash (MiniARX, a BLAKE/ChaCha-family quarter-round permutation) "
        "and the instance scheme are ours; the problem family is theirs."
    )
    higher_is_better = True

    @property
    def tracks(self) -> list[Track]:
        return [
            Track(
                name="r6-k8",
                params={"rounds": 6, "targets": 8, "work_budget": 1 << 23},
                description=(
                    "6 rounds, 8 targets, 2^23 reference hash budget. Mixing is shallow "
                    "enough that differential structure is visible. The warm-up tier."
                ),
            ),
            Track(
                name="r10-k6",
                params={"rounds": 10, "targets": 6, "work_budget": 1 << 22},
                description=(
                    "10 rounds, 6 targets, 2^22 reference budget. Full diffusion across "
                    "the state, so cheap structure is gone and search quality decides."
                ),
            ),
            Track(
                name="r16-k4",
                params={"rounds": 16, "targets": 4, "work_budget": 1 << 21},
                description=(
                    "16 rounds, 4 targets, 2^21 reference budget. Effectively a random "
                    "oracle at this width; only search efficiency pays. The hard tier."
                ),
            ),
        ]

    def generate_instance(self, seed: bytes, track: Track) -> PreimageInstance:
        rounds = int(track.params["rounds"])
        k = int(track.params["targets"])
        work_budget = int(track.params["work_budget"])

        salt_rng = generator(derive(seed, "salt"))
        tgt_rng = generator(derive(seed, "targets"))

        salt_a = int(salt_rng.integers(0, 1 << 32, dtype=np.uint64))
        salt_b = int(salt_rng.integers(0, 1 << 32, dtype=np.uint64))

        # Targets are digests of secret messages, so a full preimage exists for each.
        # Drawing targets uniformly instead would leave instances where no 64-bit
        # message reaches the top of the scale, and the ceiling would move per round.
        secret = tgt_rng.integers(0, 1 << 63, size=k, dtype=np.uint64) * np.uint64(2) + tgt_rng.integers(
            0, 2, size=k, dtype=np.uint64
        )
        targets = mini_arx(secret, rounds, (salt_a, salt_b))
        return PreimageInstance(
            targets=targets,
            rounds=rounds,
            salt_a=salt_a,
            salt_b=salt_b,
            work_budget=work_budget,
        )

    def verify(self, instance: PreimageInstance, solution) -> Verdict:
        try:
            self._as_messages(instance, solution)
        except ValueError as exc:
            return Verdict.reject(str(exc))
        except Exception as exc:  # noqa: BLE001 - never let a hostile payload escape
            return Verdict.reject(f"malformed solution: {type(exc).__name__}: {exc}")
        return Verdict.ok()

    def score(self, instance: PreimageInstance, solution) -> float:
        messages = self._as_messages(instance, solution)
        digests = mini_arx(messages, instance.rounds, instance.salt)
        bits = [
            matching_leading_bits(int(d), int(t))
            for d, t in zip(digests.tolist(), instance.targets.tolist())
        ]
        return float(sum(bits)) / float(instance.k)

    def baseline(self, instance: PreimageInstance) -> np.ndarray:
        """Vectorised random search, best-of-budget per target.

        This is what a competent first attempt looks like: draw `work_budget` candidate
        messages, hash the batch, keep the one whose digest is closest to the target in
        the leading-bit order. Because leading-bit agreement is monotone in the XOR
        value, `argmin` over the XOR picks the best candidate exactly, with no bit
        counting in the inner loop.

        Expected score is about log2(work_budget) bits per target. Beating it means
        exploiting the reduced round count, or searching the space better than uniformly
        — which is the research the competition is paying for.
        """
        rng = generator(derive(_instance_tag(instance), "baseline"))
        chunk = 1 << 16
        best = np.zeros(instance.k, dtype=np.uint64)
        best_xor = np.full(instance.k, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)

        remaining = instance.work_budget
        while remaining > 0:
            size = min(chunk, remaining)
            remaining -= size
            cand = _random_messages(rng, size)
            digests = mini_arx(cand, instance.rounds, instance.salt)
            for i in range(instance.k):
                xor = digests ^ instance.targets[i]
                j = int(np.argmin(xor))
                if xor[j] < best_xor[i]:
                    best_xor[i] = xor[j]
                    best[i] = cand[j]
        return best

    def describe_instance(self, instance: PreimageInstance) -> dict:
        return {
            "rounds": instance.rounds,
            "targets": instance.k,
            "work_budget": instance.work_budget,
        }

    @staticmethod
    def _as_messages(instance: PreimageInstance, solution) -> np.ndarray:
        """Normalise a submission into a uint64 array of exactly `k` messages."""
        if solution is None:
            raise ValueError("solution is None")
        if isinstance(solution, (str, bytes, bytearray, dict, int, float, bool)):
            raise ValueError(f"solution must be a sequence of {instance.k} integers")

        try:
            seq = list(solution)
        except TypeError:
            raise ValueError(f"solution must be a sequence, got {type(solution).__name__}") from None

        if len(seq) != instance.k:
            raise ValueError(f"expected {instance.k} messages, got {len(seq)}")

        out = np.zeros(instance.k, dtype=np.uint64)
        limit = 1 << MESSAGE_BITS
        for i, item in enumerate(seq):
            if isinstance(item, bool):
                raise ValueError(f"message {i} is a bool, expected an integer")
            if isinstance(item, (np.ndarray, list, tuple)):
                raise ValueError(f"message {i} is not a scalar")
            if isinstance(item, float) or isinstance(item, np.floating):
                if not np.isfinite(item):
                    raise ValueError(f"message {i} is not finite")
                if float(item) != float(int(item)):
                    raise ValueError(f"message {i} is not an integer")
            try:
                value = int(item)
            except (TypeError, ValueError):
                raise ValueError(f"message {i} is not an integer") from None
            if value < 0 or value >= limit:
                raise ValueError(f"message {i} out of range [0, 2^{MESSAGE_BITS})")
            out[i] = np.uint64(value)
        return out


def _instance_tag(instance: PreimageInstance) -> bytes:
    """A 32-byte tag derived from the instance's public parameters.

    The baseline needs randomness and must not take it from global state, and it is not
    handed the instance seed. Hashing the instance's own public fields gives a stream
    that is deterministic per instance and identical for the validator and the miner.
    """
    payload = (
        f"{instance.rounds}|{instance.salt_a}|{instance.salt_b}|{instance.work_budget}|"
        + ",".join(str(int(t)) for t in instance.targets.tolist())
    )
    import hashlib

    return hashlib.blake2b(payload.encode(), digest_size=32).digest()


def _random_messages(rng: np.random.Generator, size: int) -> np.ndarray:
    """Uniform 64-bit messages. `integers` tops out below 2^64, so build from halves."""
    hi = rng.integers(0, 1 << 32, size=size, dtype=np.uint64)
    lo = rng.integers(0, 1 << 32, size=size, dtype=np.uint64)
    return (hi << np.uint64(32)) | lo


def stronger_solver(instance: PreimageInstance) -> np.ndarray:
    """More budget, then a bit-flip hill climb — the competition's proof of headroom.

    Not shipped to miners. Two independent sources of improvement over the baseline:
    eight times the random-search budget, and a local search that flips bits of the best
    message found so far. The second is what a miner should be building on; the first
    only shows the objective still has room above the baseline's work level.
    """
    rng = generator(derive(_instance_tag(instance), "stronger"))

    best = np.zeros(instance.k, dtype=np.uint64)
    best_xor = np.full(instance.k, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)

    chunk = 1 << 16
    remaining = instance.work_budget * 8
    while remaining > 0:
        size = min(chunk, remaining)
        remaining -= size
        cand = _random_messages(rng, size)
        digests = mini_arx(cand, instance.rounds, instance.salt)
        for i in range(instance.k):
            xor = digests ^ instance.targets[i]
            j = int(np.argmin(xor))
            if xor[j] < best_xor[i]:
                best_xor[i] = xor[j]
                best[i] = cand[j]

    # Hill climb: perturb the incumbent by flipping one to three bits at a time.
    bit = np.uint64(1)
    for i in range(instance.k):
        for _ in range(24):
            incumbent = best[i]
            flips = rng.integers(0, MESSAGE_BITS, size=(2048, 3))
            masks = (bit << flips[:, 0].astype(np.uint64)) ^ (
                bit << flips[:, 1].astype(np.uint64)
            ) ^ (bit << flips[:, 2].astype(np.uint64))
            cand = incumbent ^ masks
            digests = mini_arx(cand, instance.rounds, instance.salt)
            xor = digests ^ instance.targets[i]
            j = int(np.argmin(xor))
            if xor[j] < best_xor[i]:
                best_xor[i] = xor[j]
                best[i] = cand[j]
    return best
