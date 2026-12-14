"""Baseline submission for preimage_high_round.

Uniform random search: draw `work_budget` candidate messages, hash the batch, keep the one
whose digest is closest to each target in the leading-bit order. It is a working, scoring
submission and a starting point — not a strong one. It extracts about log2(work_budget)
matching bits per target and knows nothing about the hash it is attacking.

Copy this file, beat it locally against the fixture, then submit. The two places to look
are the candidate stream and the use you make of each evaluation; the hash itself is fully
public, so nothing stops you studying it.
"""

from __future__ import annotations

import numpy as np

_U32 = np.uint32
_IV = (_U32(0x6A09E667), _U32(0xBB67AE85), _U32(0x3C6EF372), _U32(0xA54FF53A))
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


def _rotr(x, n):
    return (x >> _U32(n)) | (x << _U32(32 - n))


def mini_arx(messages, rounds, salt):
    """The competition's hash. Public: the referee runs exactly this permutation."""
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
        v0 = v0 + v1 + _RC[r % MAX_ROUNDS]
        v3 = _rotr(v3 ^ v0, 16)
        v2 = v2 + v3
        v1 = _rotr(v1 ^ v2, 12)
        v0 = v0 + v1 + _RC[(r * 7 + 3) % MAX_ROUNDS]
        v3 = _rotr(v3 ^ v0, 8)
        v2 = v2 + v3
        v1 = _rotr(v1 ^ v2, 7)
        v0, v1, v2, v3 = v1, v2, v3, v0

    top = (v0 ^ v2).astype(np.uint64)
    bot = (v1 ^ v3).astype(np.uint64)
    return (top << np.uint64(32)) | bot


def _random_messages(rng, size):
    hi = rng.integers(0, 1 << 32, size=size, dtype=np.uint64)
    lo = rng.integers(0, 1 << 32, size=size, dtype=np.uint64)
    return (hi << np.uint64(32)) | lo


def solve(observation: dict) -> list[int]:
    """Return one 64-bit message per target.

    observation:
        targets       list[int]   the 64-bit digests to find partial preimages for
        rounds        int         how many MiniARX rounds this task uses
        salt          [int, int]  the per-task salt mixed into the initial state
        work_budget   int         a suggested number of hash evaluations
        digest_bits   int         64
        message_bits  int         64

    Scoring is the mean number of leading bits on which your digest agrees with the target,
    expressed as a ratio to a reference search. Higher is better.
    """
    targets = np.array(observation["targets"], dtype=np.uint64)
    rounds = int(observation["rounds"])
    salt = (int(observation["salt"][0]), int(observation["salt"][1]))
    budget = int(observation["work_budget"])
    k = int(targets.shape[0])

    # Seeded from the task's own public fields, so the search is reproducible and does not
    # depend on process-global random state.
    rng = np.random.default_rng(abs(hash((rounds, salt, int(targets[0])))) % (1 << 63))

    best = np.zeros(k, dtype=np.uint64)
    best_xor = np.full(k, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)

    chunk = 1 << 16
    remaining = budget
    while remaining > 0:
        size = min(chunk, remaining)
        remaining -= size
        cand = _random_messages(rng, size)
        digests = mini_arx(cand, rounds, salt)
        for i in range(k):
            # Leading-bit agreement is monotone in the XOR value, so argmin over the XOR
            # picks the best candidate exactly, with no bit counting in the inner loop.
            xor = digests ^ targets[i]
            j = int(np.argmin(xor))
            if xor[j] < best_xor[i]:
                best_xor[i] = xor[j]
                best[i] = cand[j]

    return [int(v) for v in best.tolist()]
