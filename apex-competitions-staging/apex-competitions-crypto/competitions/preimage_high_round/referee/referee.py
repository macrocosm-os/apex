"""preimage_high_round gym_v1 REFEREE (the scorer sandbox, run by convention at /app/referee.py).

Holds everything the submission must not see: the per-task salt derivation, the secret
messages the targets were built from, the reference search and the scoring rule. Drives the
player over the per-job network and writes /data/result.json plus one record per task.

The task: MiniARX is a small BLAKE/ChaCha-family ARX hash — a 128-bit state of four 32-bit
words, mixed by the standard quarter-round for a fixed number of rounds, producing a 64-bit
digest. This competition fixes the round count at SIXTEEN, where the permutation behaves, at
this width, like a random function. (Measured caveat, recorded in HANDOFF.md section 4: so
does SIX, and so does FOUR — MiniARX reaches full avalanche by four rounds, so this is not a
harder regime than preimage_low_round, only a slower one per candidate.) Given a set of
64-bit digests, the player returns one 64-bit message per
digest, and is scored on how many LEADING BITS of its digest agree with the target. Partial
progress counts, because nobody lands a full 64-bit preimage and a board that only paid on
an exact hit would show zeros forever.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from gym_v1.client import PlayerClient, PlayerError
from gym_v1.referee import GameResult, Referee, RefereeContext

HISTORY_DIR = Path("/data/history")
RECORD_FORMAT = "preimage_high_round/1"

#: Digest width in bits. Also the ceiling on a single target's score.
DIGEST_BITS = 64
#: Message width in bits. The search space the player ranges over.
MESSAGE_BITS = 64

#: Per-task wall clock the player gets to answer. A boundary, not a quantity: it decides
#: whether a response counted at all, never how much it was worth. Nothing in raw_score is
#: measured in wall-clock time, so a throttled host changes nothing about the result.
DEADLINE_MS = 2500

_U32 = np.uint32
_IV = (_U32(0x6A09E667), _U32(0xBB67AE85), _U32(0x3C6EF372), _U32(0xA54FF53A))
#: Round constants: the fractional bits of the square roots used by SHA-2. Any fixed
#: irrational-derived sequence does; what matters is that rounds are not identical, so the
#: permutation does not degenerate into a cheap self-similar map.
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


def _task_rng(seed: int, index: int, label: str) -> np.random.Generator:
    """Deterministic per-task, per-structure randomness.

    Everything derives from the platform's injected SEED and the task index, so the same
    round regenerates identically in the referee no matter where it runs. Separate labels
    keep the salt stable when the target sampling changes.
    """
    payload = f"apex-preimage-hr-v1|{seed}|{index}|{label}".encode()
    digest = hashlib.blake2b(payload, digest_size=32).digest()
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(int.from_bytes(digest, "little"))))


def _rotr(x: np.ndarray, n: int) -> np.ndarray:
    """Rotate a uint32 array right by `n`. Shifts on uint32 wrap for free."""
    return (x >> _U32(n)) | (x << _U32(32 - n))


def mini_arx(messages: np.ndarray, rounds: int, salt: tuple[int, int]) -> np.ndarray:
    """Hash a uint64 array of messages to a uint64 array of digests.

    Vectorised over the whole batch, because a competent search is a numpy sweep over
    candidate blocks rather than a Python loop over one message at a time.

    `salt` is per-task, so a table precomputed against one round's tasks is worthless
    against the next. It is part of the public observation, not a secret.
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


def _random_messages(rng: np.random.Generator, size: int) -> np.ndarray:
    """Uniform 64-bit messages. `integers` tops out below 2^64, so build from halves."""
    hi = rng.integers(0, 1 << 32, size=size, dtype=np.uint64)
    lo = rng.integers(0, 1 << 32, size=size, dtype=np.uint64)
    return (hi << np.uint64(32)) | lo


def build_instance(seed: int, index: int, conditions: dict[str, Any]) -> dict[str, Any]:
    """Build one task's instance from the round seed and the task's conditions."""
    rounds = int(conditions["rounds"])
    k = int(conditions["targets"])
    work_budget = int(conditions["work_budget"])

    salt_rng = _task_rng(seed, index, "salt")
    tgt_rng = _task_rng(seed, index, "targets")

    salt_a = int(salt_rng.integers(0, 1 << 32, dtype=np.uint64))
    salt_b = int(salt_rng.integers(0, 1 << 32, dtype=np.uint64))

    # Targets are digests of secret messages, so a full 64-bit preimage exists for every
    # one of them. Drawing targets uniformly instead would leave tasks where no message
    # reaches the top of the scale, and the ceiling would wander between rounds.
    secret = _random_messages(tgt_rng, k)
    targets = mini_arx(secret, rounds, (salt_a, salt_b))

    return {
        "targets": targets,
        "rounds": rounds,
        "salt": (salt_a, salt_b),
        "work_budget": work_budget,
        "k": k,
    }


def normalise_messages(instance: dict[str, Any], action: Any) -> np.ndarray | str:
    """Turn a player response into exactly k uint64 messages, or return a rejection reason.

    Every response is attacker-controlled input. Anything malformed resolves to a reason
    string the caller turns into a deliberate zero — never an exception, never a default
    that carries credit.
    """
    k = instance["k"]
    limit = 1 << MESSAGE_BITS

    if action is None:
        return "no action returned"
    if isinstance(action, (str, bytes, bytearray, dict, int, float, bool)):
        return f"action must be a sequence of {k} integers, got {type(action).__name__}"

    # Python-first, because a legitimate message can reach 2^64-1 and numpy's int64 path
    # cannot hold it. Only non-list inputs fall through to the numpy branch.
    if isinstance(action, (list, tuple)):
        if len(action) != k:
            return f"expected {k} messages, got {len(action)}"
        out = np.zeros(k, dtype=np.uint64)
        for i, item in enumerate(action):
            if isinstance(item, bool):
                return f"message {i} is a bool, expected an integer"
            if isinstance(item, (list, tuple, dict, str, bytes, bytearray)):
                return f"message {i} is not a scalar integer"
            if isinstance(item, (float, np.floating)):
                if not np.isfinite(item):
                    return f"message {i} is NaN or infinity"
                if float(item) != float(int(item)):
                    return f"message {i} is not a whole number"
            try:
                value = int(item)
            except (TypeError, ValueError, OverflowError):
                return f"message {i} is not an integer"
            # Range-checked before the uint64 cast: a value at or beyond 2^64 wraps
            # silently into a valid-looking message.
            if value < 0 or value >= limit:
                return f"message {i} outside [0, 2^{MESSAGE_BITS})"
            out[i] = np.uint64(value)
        return out

    try:
        array = np.asarray(action)
    except Exception:  # noqa: BLE001 - attacker-controlled input
        return "action could not be read as an array"
    # dtype.kind, not issubdtype(..., np.number): timedelta64 subclasses signedinteger,
    # passes that test, then raises on the comparisons below.
    if array.dtype.kind not in "biuf":
        return f"action must be numeric, got dtype {array.dtype}"
    if array.ndim != 1:
        return f"action must be 1-D, got shape {array.shape}"
    if array.size != k:
        return f"expected {k} messages, got {array.size}"
    if array.dtype.kind == "f" and not np.all(np.isfinite(array)):
        return "action contains NaN or infinity"
    if not np.all(array == np.floor(array)):
        return "messages must be whole numbers"
    if array.min() < 0 or array.max() >= limit:
        return f"message outside [0, 2^{MESSAGE_BITS})"
    return array.astype(np.uint64)


def objective(instance: dict[str, Any], messages: np.ndarray) -> float:
    """Mean matching leading bits across the task's targets."""
    digests = mini_arx(messages, instance["rounds"], instance["salt"])
    bits = [
        matching_leading_bits(int(d), int(t))
        for d, t in zip(digests.tolist(), instance["targets"].tolist())
    ]
    return float(sum(bits)) / float(instance["k"])


def reference_messages(seed: int, index: int, instance: dict[str, Any]) -> np.ndarray:
    """Best-of-budget uniform random search — the yardstick every task is scored against.

    A real algorithm rather than a straw man: it is exactly what a competent first attempt
    looks like, and it extracts about log2(work_budget) matching bits per target. Because
    leading-bit agreement is monotone in the XOR value, `argmin` over the XOR picks the best
    candidate exactly, with no bit counting in the inner loop.

    Beating it means exploiting the reduced round count or searching the space better than
    uniformly — which is the research this competition is paying for.
    """
    rng = _task_rng(seed, index, "reference")
    k = instance["k"]
    best = np.zeros(k, dtype=np.uint64)
    best_xor = np.full(k, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)

    chunk = 1 << 16
    remaining = instance["work_budget"]
    while remaining > 0:
        size = min(chunk, remaining)
        remaining -= size
        cand = _random_messages(rng, size)
        digests = mini_arx(cand, instance["rounds"], instance["salt"])
        for i in range(k):
            xor = digests ^ instance["targets"][i]
            j = int(np.argmin(xor))
            if xor[j] < best_xor[i]:
                best_xor[i] = xor[j]
                best[i] = cand[j]
    return best


def observation_for(instance: dict[str, Any]) -> dict[str, Any]:
    """What the player is given. The public instance, and nothing else about the round.

    Built field by field from primitives. The instance dict is never handed over, so the
    secret messages behind the targets cannot ride along in a field nobody looked at.
    """
    return {
        "targets": [int(t) for t in instance["targets"].tolist()],
        "rounds": int(instance["rounds"]),
        "salt": [int(instance["salt"][0]), int(instance["salt"][1])],
        "work_budget": int(instance["work_budget"]),
        "digest_bits": DIGEST_BITS,
        "message_bits": MESSAGE_BITS,
    }


def write_record(index: int, record: dict[str, Any]) -> None:
    """Persist one task's record. Best-effort: a failed write never changes a score."""
    try:
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        (HISTORY_DIR / f"task-{index:04d}.json").write_text(json.dumps(record, indent=2))
    except Exception as exc:  # noqa: BLE001
        print(f"record write failed for task {index}: {exc}", file=sys.stderr)


class PreimageReferee(Referee):
    def play_game(self, ctx: RefereeContext, players: list[PlayerClient]) -> GameResult:
        started = time.monotonic()
        config = ctx.config or {}
        tasks = config.get("tasks", [])
        player = players[0]

        ratios: list[float] = []
        summary: list[dict[str, Any]] = []
        scored = 0

        for index, task in enumerate(tasks):
            conditions = {k: task[k] for k in ("rounds", "targets", "work_budget")}
            instance = build_instance(ctx.seed, index, conditions)
            reference = objective(instance, reference_messages(ctx.seed, index, instance))

            try:
                action = player.act(observation=observation_for(instance), deadline_ms=DEADLINE_MS)
                fault = ""
            except PlayerError as exc:
                action, fault = None, f"player fault: {exc}"
            except Exception as exc:  # noqa: BLE001
                # Anything the transport can raise — a malformed body, a reset connection,
                # a decode failure — resolves to a scored zero for this task. An exception
                # escaping here would be a referee failure charged to the competition
                # rather than to the submission, which would make crashing the scorer pay
                # better than answering badly.
                action, fault = None, f"player fault: {type(exc).__name__}"

            outcome = normalise_messages(instance, action) if not fault else fault
            if isinstance(outcome, str):
                reason, value, ratio = (fault or outcome), 0.0, 0.0
            else:
                reason = "scored"
                value = objective(instance, outcome)
                # Ratio to the reference. Bounded above so one task cannot carry the mean,
                # and every task is required: a rejected task contributes 0.0 rather than
                # dropping out of the denominator.
                ratio = min(5.0, value / reference) if reference > 0 else 0.0
                scored += 1

            ratios.append(ratio)
            row = {
                "format": RECORD_FORMAT,
                "task": task.get("task_name", f"task-{index}"),
                "conditions": conditions,
                "terminal_reason": reason,
                "reference_bits": reference,
                "submitted_bits": value,
                "ratio": ratio,
            }
            summary.append(row)
            write_record(index, row)

        raw = sum(ratios) / len(ratios) if ratios else 0.0
        return GameResult(
            raw_scores=[raw],
            winner=0 if scored else -1,
            terminal_reason="scored",
            steps=len(tasks),
            metadata={
                "format": RECORD_FORMAT,
                "tasks": len(tasks),
                "scored": scored,
                "mean_ratio_to_reference": raw,
                "per_task": summary,
                "eval_time_in_seconds": time.monotonic() - started,
            },
        )


if __name__ == "__main__":
    PreimageReferee().run()
