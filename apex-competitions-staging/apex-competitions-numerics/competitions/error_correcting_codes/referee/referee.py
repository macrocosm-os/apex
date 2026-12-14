"""error_correcting_codes gym_v1 REFEREE (the scorer sandbox, at /app/referee.py).

Holds everything the submission must not see: the known-good parent codes the fixed
subcode is drawn from, the reference solver and the scoring rule. Drives the player over
the per-job network and writes /data/result.json plus one record per task.

The task: given a length `n`, a dimension `k` and a small subcode your code must contain,
submit a generator matrix and the minimum distance you claim for it. The score is that
distance -- the smallest number of bit positions in which two distinct codewords differ,
which is exactly how many errors the code can detect and, halved, correct. Higher is
better.

The fixed subcode is what makes this an instance rather than a lookup. Without it every
instance of a given (n, k) would be the same question with the same published answer, and
the competition would be a race to transcribe a table. With it, each instance asks for the
best code *through a given starting point*, which is a search.

The fixed rows are drawn as codewords of a code known to be good for the parameters (see
`goodcodes.py`), not at random. That is load-bearing and it is the fix to a real defect in
an earlier design: with random rows the per-instance ceiling was unknown and the measured
headroom turned out to be the hill climber's luck rather than structure, collapsing when
the reference solver was given 2.5x its budget. Drawing the rows from the good code makes
a completion at that code's distance provably exist.

Minimum distance is computed exactly, by enumerating all 2^k - 1 non-zero codewords. That
is exponential in k, which is why k <= 12 on every task.

Provenance: classical coding theory -- minimum distance of a binary linear code, and the
Singleton / Hamming / Plotkin / Griesmer bounds on it. Best-known parameters for reference
are Grassl, *Code Tables: Bounds on the parameters of various types of codes*. The
fixed-subcode instance family, the generator and the scoring are ours; no third party's
competition or scoring is reproduced.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from goodcodes import good_code, has_good_code, known_distance
from gym_v1.client import PlayerClient, PlayerError
from gym_v1.referee import GameResult, Referee, RefereeContext

HISTORY_DIR = Path("/data/history")
RECORD_FORMAT = "error_correcting_codes/1"

#: Per-task wall clock the player gets to answer. A boundary, not a quantity: it decides
#: whether a response counted at all, never how much it was worth. Nothing in raw_score is
#: measured in wall-clock time, so a throttled host changes nothing about the result.
DEADLINE_MS = 4000

#: Ratio ceiling, so no single task can carry the mean.
MAX_RATIO = 5.0

#: The reference solver's search budget, counted in candidate codes evaluated rather than
#: in wall-clock so it means the same thing on every machine. Stated here because it is
#: also stated to miners: it is what they have to beat.
REFERENCE_RESTARTS = 3
REFERENCE_MOVES = 600


def _task_rng(seed: int, index: int, label: str) -> np.random.Generator:
    """Deterministic per-task, per-structure randomness.

    Everything derives from the platform's injected SEED and the task index, so the same
    round regenerates identically in the referee no matter where it runs, and nothing a
    miner can observe narrows a future round's draw.
    """
    payload = f"apex-ecc-v1|{seed}|{index}|{label}".encode()
    digest = hashlib.blake2b(payload, digest_size=32).digest()
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(int.from_bytes(digest, "little"))))


# --------------------------------------------------------------------- bit utilities


def rows_to_masks(matrix: np.ndarray) -> list[int]:
    """Pack each row of a 0/1 matrix into an integer bitmask, bit j = column j."""
    masks = []
    for row in np.asarray(matrix).astype(np.int64):
        mask = 0
        for position, bit in enumerate(row.tolist()):
            if bit:
                mask |= 1 << position
        masks.append(mask)
    return masks


def masks_to_rows(masks: list[int], n: int) -> np.ndarray:
    matrix = np.zeros((len(masks), n), dtype=np.int64)
    for index, mask in enumerate(masks):
        for position in range(n):
            if (mask >> position) & 1:
                matrix[index, position] = 1
    return matrix


def _echelon(masks: list[int]) -> list[int]:
    """Row-reduce a set of bitmasks over GF(2); returns the independent pivots."""
    basis: list[int] = []
    for mask in masks:
        current = mask
        for pivot in basis:
            current = min(current, current ^ pivot)
        if current:
            basis.append(current)
            basis.sort(reverse=True)
    return basis


def _rank(masks: list[int]) -> int:
    return len(_echelon(masks))


def _in_span(basis: list[int], mask: int) -> bool:
    current = mask
    for pivot in basis:
        current = min(current, current ^ pivot)
    return current == 0


def _popcount(words: np.ndarray) -> np.ndarray:
    """Bit count of every entry of a uint64 array."""
    return np.unpackbits(words.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1).astype(np.int64)


def weight_profile(masks: list[int]) -> tuple[int, int, int, int]:
    """Exact minimum weight of a linear code, how many codewords achieve it, and one.

    Returns `(distance, count, coefficients, codeword)`. `coefficients` is the bitmask of
    generator rows that XOR to the witness codeword, which is what a search needs in order
    to attack the constraint that is actually binding.

    All 2^k codewords are formed at once -- entry i of the table is the XOR of the rows
    selected by the bits of i -- which is the vectorised form of the usual Gray-code walk
    and gives the identical answer. The referee runs this once per candidate code and
    several hundred times per task, so the difference between this and a Python loop is
    the difference between a referee that finishes inside its timeout and one that does
    not.

    A distance of 0 means the rows are linearly dependent -- some non-zero coefficient
    vector produces the zero codeword -- which the verifier rejects on rank.
    """
    k = len(masks)
    if k == 0:
        return 0, 0, 0, 0
    size = 1 << k
    indices = np.arange(size, dtype=np.uint64)
    words = np.zeros(size, dtype=np.uint64)
    for position, mask in enumerate(masks):
        words[((indices >> np.uint64(position)) & np.uint64(1)).astype(bool)] ^= np.uint64(mask)
    weights = _popcount(words)
    # The all-zero coefficient vector is not a codeword of the code's non-zero set.
    weights[0] = 1 << 32
    best_index = int(np.argmin(weights))
    best = int(weights[best_index])
    count = int(np.count_nonzero(weights == best))
    return best, count, best_index, int(words[best_index])


def min_distance(masks: list[int]) -> int:
    """Exact minimum distance of the code generated by `masks`."""
    return weight_profile(masks)[0]


# ------------------------------------------------------------------------- instances


def build_instance(seed: int, index: int, conditions: dict[str, Any]) -> dict[str, Any]:
    """Build one instance from the round seed and the task's conditions."""
    n = int(conditions["n"])
    k = int(conditions["k"])
    rows = int(conditions["fixed_rows"])
    floor = int(conditions["fixed_min_weight"])

    masks = _draw_fixed(_task_rng(seed, index, "fixed"), n, k, rows, floor)
    return {
        "n": n,
        "k": k,
        "fixed": masks,
        "ceiling": known_distance(n, k),
        "rng": _task_rng(seed, index, "reference-search"),
    }


def _draw_fixed(rng: np.random.Generator, n: int, k: int, rows: int, floor: int) -> list[int]:
    """Draw `rows` independent codewords of the known-good [n, k] code.

    Drawn from the good code rather than from all of F_2^n, which is the whole point --
    see the module docstring. Because every row is a codeword of a code with dimension
    exactly `k`, that code is itself a legal completion of this instance, so a submission
    scoring `known_distance(n, k)` provably exists.

    The floor is kept as a second filter. A fixed subcode containing a light codeword
    would cap every submission at that weight and the task would be decided by the draw
    rather than by the search; the good code makes that rare rather than impossible, and
    rejection sampling is cheap.
    """
    parent = good_code(n, k)
    codewords = []
    for combination in range(1, 1 << len(parent)):
        word = 0
        for position in range(len(parent)):
            if (combination >> position) & 1:
                word ^= parent[position]
        codewords.append(word)

    for _ in range(10_000):
        picked = rng.choice(len(codewords), size=rows, replace=False)
        candidate = [int(codewords[int(i)]) for i in picked.tolist()]
        if _rank(candidate) != rows:
            continue
        if min_distance(candidate) >= floor:
            return candidate
    # Unreachable for the calibrated conditions this competition ships, and a crash here
    # would be a referee failure. Fall back to the first `rows` generator rows of the good
    # code, which are independent by construction and lie in a code of distance
    # known_distance(n, k).
    return [int(word) for word in parent[:rows]]


# ---------------------------------------------------------------------------- search


def _random_start(rng: np.random.Generator, fixed: list[int], free_count: int, n: int) -> list[int]:
    """Fixed rows verbatim, then random free rows, redrawn until the matrix is full rank."""
    masks = list(fixed)
    for _ in range(free_count):
        for _ in range(64):
            positions = rng.choice(n, size=max(1, n // 2), replace=False)
            mask = 0
            for position in positions.tolist():
                mask |= 1 << int(position)
            if mask and _rank(masks + [mask]) == len(masks) + 1:
                masks.append(mask)
                break
        else:  # pragma: no cover - a full-rank extension always exists for k <= n
            masks.append(1 << len(masks))
    return masks


def _propose(rng, n, k, fixed_count, free_count, targeted, coefficients, codeword):
    """Pick the (row, bit) to flip."""
    if targeted:
        rows = [i for i in range(fixed_count, k) if (coefficients >> i) & 1]
        if rows:
            row = rows[int(rng.integers(0, len(rows)))]
            zeros = [j for j in range(n) if not ((codeword >> j) & 1)]
            if zeros:
                return row, zeros[int(rng.integers(0, len(zeros)))]
            return row, int(rng.integers(0, n))
    return fixed_count + int(rng.integers(0, free_count)), int(rng.integers(0, n))


def search(instance: dict[str, Any], rng, restarts: int, moves: int, targeted: bool) -> dict:
    """Shared engine: random restarts, plateau-accepting climb, two move sets.

    With `targeted=False` a move flips a uniformly random bit of a uniformly random free
    row. With `targeted=True` it flips a bit of a row that participates in a current
    minimum-weight codeword, at a position where that codeword is zero -- the flip that
    directly lengthens the word holding the distance down. Same budget, better aim.

    The budget is counted in candidate codes evaluated, never in wall-clock, so the
    reference the field is scored against means the same thing on a fast host and a slow
    one.
    """
    n, k = instance["n"], instance["k"]
    fixed = instance["fixed"]
    fixed_count = len(fixed)
    free_count = k - fixed_count
    full_mask = (1 << n) - 1
    per_restart = max(1, moves // max(1, restarts))

    best_masks: list[int] = list(fixed)
    best_distance = -1

    for _ in range(restarts):
        masks = _random_start(rng, fixed, free_count, n)
        distance, count, coefficients, codeword = weight_profile(masks)

        for _ in range(per_restart):
            if not free_count:
                break
            candidate = list(masks)
            row, bit = _propose(rng, n, k, fixed_count, free_count, targeted, coefficients, codeword)
            candidate[row] ^= 1 << bit
            if candidate[row] == 0 or candidate[row] > full_mask:
                continue
            if _rank(candidate) != k:
                continue
            new_distance, new_count, new_coefficients, new_codeword = weight_profile(candidate)
            if (new_distance, -new_count) >= (distance, -count):
                masks = candidate
                distance, count = new_distance, new_count
                coefficients, codeword = new_coefficients, new_codeword

        if distance > best_distance:
            best_masks, best_distance = list(masks), distance

    return {"generator": masks_to_rows(best_masks, n), "distance": int(best_distance)}


def reference_solution(instance: dict[str, Any]) -> dict:
    """Random restarts with plateau-accepting hill climbing on single bit flips.

    This is the yardstick every task is scored against, not a bar to clear. It is a real
    algorithm rather than a straw man -- the one a competent implementer reaches for
    before opening a textbook. The fixed rows go in verbatim as the first rows of the
    generator, which is the cheapest way to satisfy the containment constraint; the
    remaining rows start random, and then one bit of one free row is flipped at a time.

    Two details that make it competent. It ranks a candidate by
    `(distance, -number of codewords at that distance)` rather than by distance alone: the
    distance landscape is nearly flat and a climber that cannot tell two equal-distance
    codes apart has nothing to follow. And it accepts equal moves, so it walks plateaus
    instead of stalling on the first one.
    """
    return search(
        instance,
        instance["rng"],
        restarts=REFERENCE_RESTARTS,
        moves=REFERENCE_MOVES,
        targeted=False,
    )


# --------------------------------------------------------------------------- scoring


def normalise_solution(instance: dict[str, Any], action: Any) -> tuple[list[int], int] | str:
    """Turn a player response into (row bitmasks, claimed distance), or a reason string.

    Every response is attacker-controlled input. Anything malformed resolves to a reason
    the caller turns into a deliberate zero -- never an exception, never a default that
    carries credit.
    """
    n, k = instance["n"], instance["k"]
    if action is None:
        return "no action returned"

    if isinstance(action, dict):
        missing = {"generator", "distance"} - set(action)
        if missing:
            return f"action is missing {sorted(missing)}"
        raw_generator, raw_distance = action["generator"], action["distance"]
    elif isinstance(action, (str, bytes, int, float, bool)):
        return f"action must be a mapping or a (generator, distance) pair, got {type(action).__name__}"
    else:
        try:
            parts = list(action)
        except TypeError:
            return "action is not iterable"
        if len(parts) != 2:
            return f"action must be a (generator, distance) pair, got {len(parts)} elements"
        raw_generator, raw_distance = parts[0], parts[1]

    try:
        matrix = np.asarray(raw_generator)
    except Exception:  # noqa: BLE001
        return "generator could not be read as an array"
    # dtype.kind, not issubdtype(..., np.number): timedelta64 subclasses signedinteger,
    # passes that test, then raises on the integrality check below.
    if matrix.dtype.kind not in "biuf":
        return f"generator must be numeric, got dtype {matrix.dtype}"
    if matrix.ndim != 2 or matrix.shape != (k, n):
        return f"generator must have shape ({k}, {n}), got {matrix.shape}"
    if matrix.dtype.kind == "f" and not np.all(np.isfinite(matrix)):
        return "generator contains NaN or infinity"
    if not np.all(np.isin(matrix, (0, 1))):
        return "generator must be binary (entries 0 or 1)"

    distance = _as_distance(raw_distance, n)
    if isinstance(distance, str):
        return distance
    return rows_to_masks(matrix.astype(np.int64)), distance


def _as_distance(raw: Any, n: int) -> int | str:
    if isinstance(raw, bool):
        return "claimed distance must be an integer, got bool"
    if isinstance(raw, np.ndarray):
        if raw.ndim != 0:
            return f"claimed distance must be a scalar, got shape {raw.shape}"
        raw = raw.item()
    if isinstance(raw, (float, np.floating)):
        value = float(raw)
        if not np.isfinite(value):
            return "claimed distance is NaN or infinity"
        if value != int(value):
            return "claimed distance must be an integer"
        raw = int(value)
    if not isinstance(raw, (int, np.integer)):
        return f"claimed distance must be an integer, got {type(raw).__name__}"
    claimed = int(raw)
    if claimed < 1 or claimed > n:
        return f"claimed distance out of range [1, {n}]"
    return claimed


def evaluate_solution(instance: dict[str, Any], parsed: tuple[list[int], int]) -> tuple[int, str]:
    """Check rank, containment and the claimed distance. Returns (distance, reason).

    The claimed distance is checked against an exact recomputation and must match exactly:
    a submission that overstates its distance is rejected, and so is one that understates
    it, because a claim nobody checks is not a claim.
    """
    masks, claimed = parsed
    rank = _rank(masks)
    if rank != instance["k"]:
        return 0, f"generator matrix is rank deficient: rank {rank} < k={instance['k']}"
    basis = _echelon(masks)
    for position, fixed in enumerate(instance["fixed"]):
        if not _in_span(basis, fixed):
            return 0, f"fixed row {position} is not in the code's row space"
    actual = min_distance(masks)
    if claimed != actual:
        return 0, f"claimed distance {claimed} is not the code's distance ({actual})"
    return actual, "scored"


def observation_for(instance: dict[str, Any]) -> dict[str, Any]:
    """What the player is given: the parameters and the fixed rows. Nothing else.

    Built field by field rather than by handing over the instance, so neither the parent
    good code, nor the ceiling it guarantees, nor the reference solver's randomness
    reaches the player sandbox.
    """
    return {
        "n": instance["n"],
        "k": instance["k"],
        "fixed_rows": masks_to_rows(instance["fixed"], instance["n"]).tolist(),
    }


def write_record(index: int, record: dict[str, Any]) -> None:
    """Persist one task's record. Best-effort: a failed write never changes a score."""
    try:
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        (HISTORY_DIR / f"task-{index:04d}.json").write_text(json.dumps(record, indent=2))
    except Exception as exc:  # noqa: BLE001
        print(f"record write failed for task {index}: {exc}", file=sys.stderr)


CONDITION_KEYS = ("n", "k", "fixed_rows", "fixed_min_weight")


class ErrorCorrectingCodesReferee(Referee):
    def play_game(self, ctx: RefereeContext, players: list[PlayerClient]) -> GameResult:
        started = time.monotonic()
        config = ctx.config or {}
        tasks = config.get("tasks", [])
        player = players[0]

        ratios: list[float] = []
        summary: list[dict[str, Any]] = []
        solved = 0

        for index, task in enumerate(tasks):
            conditions = {key: task[key] for key in CONDITION_KEYS}
            if not has_good_code(int(conditions["n"]), int(conditions["k"])):
                # The input schema restricts (n, k) to the pairs with a recorded good
                # code, so this cannot be reached by a valid round input. Scoring the
                # task 0 rather than raising keeps a malformed round from being charged
                # to the field as a referee failure.
                ratios.append(0.0)
                summary.append({
                    "format": RECORD_FORMAT,
                    "task": task.get("task_name", f"task-{index}"),
                    "conditions": conditions,
                    "terminal_reason": "no known-good code for these parameters",
                    "reference_distance": 0,
                    "submitted_distance": 0,
                    "ceiling": 0,
                    "ratio": 0.0,
                })
                continue

            instance = build_instance(ctx.seed, index, conditions)
            reference_distance = int(reference_solution(instance)["distance"])

            try:
                action = player.act(observation=observation_for(instance), deadline_ms=DEADLINE_MS)
                fault = ""
            except PlayerError as exc:
                action, fault = None, f"player fault: {exc}"
            except Exception as exc:  # noqa: BLE001
                # Anything the transport can raise resolves to a scored zero for this
                # task. An exception escaping here would be a referee failure charged to
                # the competition rather than to the submission, which would make crashing
                # the scorer pay better than answering badly.
                action, fault = None, f"player fault: {type(exc).__name__}"

            parsed = normalise_solution(instance, action) if not fault else fault
            if isinstance(parsed, str):
                reason, distance, ratio = (fault or parsed), 0, 0.0
            else:
                try:
                    distance, reason = evaluate_solution(instance, parsed)
                except Exception as exc:  # noqa: BLE001
                    distance, reason = 0, f"solution could not be evaluated: {type(exc).__name__}"
                if reason == "scored":
                    # Higher distance is better. Bounded above so one task cannot carry
                    # the mean, and every task is required: a rejected task contributes
                    # 0.0 rather than dropping out of the denominator.
                    ratio = min(MAX_RATIO, distance / reference_distance) if reference_distance > 0 else 0.0
                    solved += 1
                else:
                    ratio = 0.0

            ratios.append(ratio)
            row = {
                "format": RECORD_FORMAT,
                "task": task.get("task_name", f"task-{index}"),
                "conditions": conditions,
                "terminal_reason": reason,
                "reference_distance": reference_distance,
                "submitted_distance": distance,
                "ceiling": instance["ceiling"],
                "ratio": ratio,
            }
            summary.append(row)
            write_record(index, row)

        raw = sum(ratios) / len(ratios) if ratios else 0.0
        return GameResult(
            raw_scores=[raw],
            winner=0 if solved else -1,
            terminal_reason="scored",
            steps=len(tasks),
            metadata={
                "format": RECORD_FORMAT,
                "tasks": len(tasks),
                "scored": solved,
                "mean_ratio_to_reference": raw,
                "per_task": summary,
                "eval_time_in_seconds": time.monotonic() - started,
            },
        )


if __name__ == "__main__":
    ErrorCorrectingCodesReferee().run()
