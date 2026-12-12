"""Error-correcting codes — build a binary linear code with the largest minimum distance.

Given a length `n`, a dimension `k`, and a small subcode that your code must contain,
submit a generator matrix. The score is the code's minimum distance: the smallest number
of bit positions in which two distinct codewords differ, which is exactly how many
errors the code can detect and (halved) correct.

**Higher is better.**

The fixed subcode is what makes this an instance rather than a lookup. Without it every
instance of a given `(n, k)` would be the same question with the same published answer,
and the competition would be a race to transcribe a table. With it, each instance asks
for the best code *through a given starting point*, which is a search.

**The fixed rows are drawn from a code known to be good for the track's parameters**
(`goodcodes.py`), not at random. This is the difference between a competition and a
guess. Random rows of weight n/2 almost never lie inside a good code, so the best
completion of a random subcode sits below the record and nobody knows where — the
ceiling was neither reachable nor known, and the measured headroom turned out to be the
hill climber's luck rather than structure, collapsing to zero when the baseline was
given 2.5x its budget. Drawing the rows as codewords of the good code makes a completion
at the record's distance provably exist, so each track can state the number a submission
is chasing and the gap to it is a gap in method.

Minimum distance is computed exactly, by enumerating all `2^k - 1` non-zero codewords.
That is exponential in `k`, which is why `k <= 12` on every track: at k = 12 an exact
evaluation is about four thousand word-sized operations and lands in under a millisecond,
so the referee, the verifier and a miner's inner loop can all afford the truth rather
than a bound.

Provenance: classical coding theory — minimum distance of a binary linear code, and the
bounds (Singleton, Hamming, Plotkin, Griesmer) that say how large it can be. The
reference values a solver is implicitly chasing are the tables of best known binary
linear codes maintained by Grassl, *Code Tables: Bounds on the parameters of various
types of codes*. No third party's competition or scoring is reproduced here; the
objective is the minimum distance itself, which is the standard figure of merit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..openkit import Challenge, Track, Verdict
from ..openkit.rng import derive, generator
from .goodcodes import good_code, known_distance


# ---------------------------------------------------------------- bit utilities


def _rows_to_masks(matrix: np.ndarray) -> list[int]:
    """Pack each row of a 0/1 matrix into an integer bitmask, bit j = column j."""
    masks = []
    for row in matrix:
        mask = 0
        for position, bit in enumerate(row.tolist()):
            if bit:
                mask |= 1 << position
        masks.append(mask)
    return masks


def _masks_to_rows(masks: list[int], n: int) -> np.ndarray:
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


def weight_profile(masks: list[int]) -> tuple[int, int, int, int]:
    """Exact minimum weight of a linear code, how many codewords achieve it, and one of
    them.

    Returns `(distance, count, coefficients, codeword)`. Gray-code enumeration: each step
    flips one generator row into the running codeword, so all `2^k - 1` non-zero
    codewords cost one XOR and one popcount each. `coefficients` is the bitmask of rows
    that XOR to the witness codeword, which is what a search needs in order to attack the
    constraint that is actually binding.

    A distance of 0 means the rows are linearly dependent — some non-zero coefficient
    vector produces the zero codeword — which the verifier rejects on rank.
    """
    k = len(masks)
    if k == 0:
        return 0, 0, 0, 0
    best = 1 << 62
    count = 0
    witness_coefficients = 0
    witness_codeword = 0
    codeword = 0
    coefficients = 0
    for index in range(1, 1 << k):
        row = (index & -index).bit_length() - 1
        codeword ^= masks[row]
        coefficients ^= 1 << row
        weight = codeword.bit_count()
        if weight == 0:
            return 0, 1, coefficients, 0
        if weight < best:
            best, count = weight, 1
            witness_coefficients, witness_codeword = coefficients, codeword
        elif weight == best:
            count += 1
    return best, count, witness_coefficients, witness_codeword


def min_distance(masks: list[int]) -> int:
    """Exact minimum distance of the code generated by `masks`."""
    return weight_profile(masks)[0]


@dataclass
class CodeInstance:
    """One code-construction instance.

    `fixed_rows` is an `(r, n)` binary matrix of full rank `r`. Any generator matrix you
    submit must have all of these in its row space — the easiest way to comply is to use
    them as your first `r` rows, which is what the baseline does.
    """

    n: int
    k: int
    fixed_rows: np.ndarray  # (r, n) int64, 0/1
    seed: bytes = b""

    @property
    def r(self) -> int:
        return int(self.fixed_rows.shape[0])


class ErrorCorrectingCodes(Challenge):
    name = "error_correcting_codes"
    summary = "Binary linear codes with maximum minimum distance"
    provenance = (
        "Classical coding theory: minimum distance of a binary linear code, and the "
        "Singleton/Hamming/Plotkin/Griesmer bounds on it. Best-known parameters for "
        "reference are Grassl, 'Code Tables: Bounds on the parameters of various types "
        "of codes'. The fixed-subcode instance family, the generator and the scoring are "
        "ours; no third party's competition or scoring is reproduced."
    )
    higher_is_better = True

    @property
    def tracks(self) -> list[Track]:
        return [
            Track(
                name="n24-k10",
                params={"n": 24, "k": 10, "fixed_rows": 4, "fixed_min_weight": 8},
                description=(
                    "Length 24, dimension 10, and four imposed rows — the most "
                    "constrained subcode of the three, leaving only six rows free. "
                    "1023 codewords an evaluation, so the search is cheap and the "
                    "constraint is what bites. The warm-up tier."
                ),
            ),
            Track(
                name="n24-k12",
                params={"n": 24, "k": 12, "fixed_rows": 3, "fixed_min_weight": 8},
                description=(
                    "Rate one-half at the dimension where exact evaluation starts to "
                    "bite: 4095 codewords every time you touch a bit. The unconstrained "
                    "record for [24, 12] is the extended Golay code at distance 8, which "
                    "is a long way above what local search finds."
                ),
            ),
            Track(
                name="n32-k11",
                params={"n": 32, "k": 11, "fixed_rows": 3, "fixed_min_weight": 12},
                description=(
                    "Longer block at a lower rate: 32 bits per row and eight free rows. "
                    "The ceiling is 12, the distance of the extended BCH code of length "
                    "32 and dimension 11, which is the best known for these parameters "
                    "and is reachable on every instance by construction. The search "
                    "space is a factor of 2^88 larger than the warm-up's. The hard tier."
                ),
            ),
        ]

    # ------------------------------------------------------------------ instances

    def generate_instance(self, seed: bytes, track: Track) -> CodeInstance:
        n = int(track.params["n"])
        k = int(track.params["k"])
        rows = int(track.params["fixed_rows"])
        floor = int(track.params["fixed_min_weight"])

        rng = generator(derive(seed, "fixed"))
        masks = self._draw_fixed(rng, n, k, rows, floor)
        return CodeInstance(
            n=n,
            k=k,
            fixed_rows=_masks_to_rows(masks, n),
            seed=seed,
        )

    @staticmethod
    def _draw_fixed(
        rng: np.random.Generator, n: int, k: int, rows: int, floor: int
    ) -> list[int]:
        """Draw `rows` independent codewords of the known-good [n, k] code.

        Drawn from the good code rather than from all of F_2^n, which is the whole point
        — see the module docstring. Because every row is a codeword of a code with
        dimension exactly `k`, that code is itself a legal completion of this instance,
        so a submission scoring `known_distance(n, k)` provably exists.

        The floor is kept as a second filter. A fixed subcode containing a light codeword
        would cap every submission at that weight and the track would be decided by the
        draw rather than by the search; the good code makes that rare rather than
        impossible, and rejection sampling is cheap.
        """
        parent = good_code(n, k)
        codewords = []
        for combination in range(1, 1 << len(parent)):
            word = 0
            for index in range(len(parent)):
                if (combination >> index) & 1:
                    word ^= parent[index]
            codewords.append(word)

        for _ in range(10_000):
            picked = rng.choice(len(codewords), size=rows, replace=False)
            candidate = [int(codewords[int(index)]) for index in picked.tolist()]
            if _rank(candidate) != rows:
                continue
            if min_distance(candidate) >= floor:
                return candidate
        raise RuntimeError(  # pragma: no cover - floor is calibrated well inside reach
            f"could not draw {rows} fixed rows of span weight >= {floor} from the "
            f"known-good [{n}, {k}] code"
        )

    # ------------------------------------------------------------------ contract

    def verify(self, instance: CodeInstance, solution) -> Verdict:
        """Full rank, contains the fixed subcode, and the claimed distance is real.

        Never raises. The claimed distance is checked against an exact recomputation and
        must match exactly: a submission that overstates its distance is rejected, and so
        is one that understates it, because a claim nobody checks is not a claim.
        """
        try:
            parsed = self._parse(instance, solution)
        except ValueError as exc:
            return Verdict.reject(str(exc))
        except Exception as exc:  # noqa: BLE001 - submissions are hostile
            return Verdict.reject(f"unreadable solution: {type(exc).__name__}: {exc}")

        masks, claimed = parsed
        if _rank(masks) != instance.k:
            return Verdict.reject(
                f"generator matrix is rank deficient: rank {_rank(masks)} < k={instance.k}"
            )

        basis = _echelon(masks)
        for index, fixed in enumerate(_rows_to_masks(instance.fixed_rows)):
            if not _in_span(basis, fixed):
                return Verdict.reject(f"fixed row {index} is not in the code's row space")

        actual = min_distance(masks)
        if claimed != actual:
            return Verdict.reject(
                f"claimed distance {claimed} is not the code's distance ({actual})"
            )
        return Verdict.ok()

    def score(self, instance: CodeInstance, solution) -> float:
        """The code's exact minimum distance."""
        masks, _ = self._parse(instance, solution)
        return float(min_distance(masks))

    def baseline(self, instance: CodeInstance) -> dict:
        """Random restarts with plateau-accepting hill climbing on single bit flips.

        A real algorithm, and the one a competent implementer reaches for before opening
        a textbook. The fixed rows go in verbatim as the first rows of the generator —
        the cheapest way to satisfy the containment constraint — the remaining rows start
        random, and then one bit of one free row is flipped at a time.

        Two details that make it competent rather than a straw man. It ranks a candidate
        by `(distance, -number of codewords at that distance)` rather than by distance
        alone: the distance landscape is nearly flat and a climber that cannot tell two
        equal-distance codes apart has nothing to follow. And it accepts equal moves, so
        it walks plateaus instead of stalling on the first one.

        Its budget is stated, not hidden: `BASELINE_RESTARTS` restarts of
        `BASELINE_MOVES // BASELINE_RESTARTS` moves each. That is a fraction of the
        per-instance time limit, and deliberately so — the gap between what this finds
        and what is known to exist for these parameters is large, and it is the
        competition.
        """
        return _search(instance, restarts=BASELINE_RESTARTS, moves=BASELINE_MOVES, targeted=False)

    def describe_instance(self, instance: CodeInstance) -> dict:
        return {
            "n": instance.n,
            "k": instance.k,
            "fixed_rows": instance.r,
            "codewords_per_evaluation": (1 << instance.k) - 1,
        }

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _parse(instance: CodeInstance, solution) -> tuple[list[int], int]:
        """Normalise a submission into (row bitmasks, claimed distance)."""
        if solution is None:
            raise ValueError("solution is None")

        if isinstance(solution, dict):
            missing = {"generator", "distance"} - set(solution)
            if missing:
                raise ValueError(f"solution is missing {sorted(missing)}")
            raw_generator, raw_distance = solution["generator"], solution["distance"]
        elif isinstance(solution, (str, bytes, bytearray, int, float, bool, set)):
            raise ValueError(
                f"solution must be a mapping or a (generator, distance) pair, "
                f"got {type(solution).__name__}"
            )
        else:
            try:
                length = len(solution)
            except TypeError:
                raise ValueError(
                    f"solution must be a mapping or a (generator, distance) pair, "
                    f"got {type(solution).__name__}"
                ) from None
            if length != 2:
                raise ValueError(
                    f"solution must be a (generator, distance) pair, got {length} elements"
                )
            raw_generator, raw_distance = solution[0], solution[1]

        matrix = np.asarray(raw_generator)
        if matrix.dtype == object:
            raise ValueError("generator must be a rectangular numeric matrix")
        if matrix.ndim != 2:
            raise ValueError(f"generator must be 2-D, got shape {matrix.shape}")
        if matrix.shape != (instance.k, instance.n):
            raise ValueError(
                f"generator must have shape ({instance.k}, {instance.n}), got {matrix.shape}"
            )
        if not np.issubdtype(matrix.dtype, np.number) or np.issubdtype(
            matrix.dtype, np.complexfloating
        ):
            raise ValueError(f"generator must be real-numeric, got dtype {matrix.dtype}")
        if not np.all(np.isfinite(matrix)):
            raise ValueError("generator contains NaN or infinity")
        if not np.all(np.isin(matrix, (0, 1))):
            raise ValueError("generator must be binary (entries 0 or 1)")

        distance = ErrorCorrectingCodes._as_distance(raw_distance, instance)
        return _rows_to_masks(matrix.astype(np.int64)), distance

    @staticmethod
    def _as_distance(raw, instance: CodeInstance) -> int:
        if isinstance(raw, bool):
            raise ValueError("claimed distance must be an integer, got bool")
        if isinstance(raw, np.ndarray):
            if raw.ndim != 0:
                raise ValueError(f"claimed distance must be a scalar, got shape {raw.shape}")
            raw = raw.item()
        if isinstance(raw, (float, np.floating)):
            value = float(raw)
            if not np.isfinite(value):
                raise ValueError("claimed distance is NaN or infinity")
            if value != int(value):
                raise ValueError("claimed distance must be an integer")
            raw = int(value)
        if not isinstance(raw, (int, np.integer)):
            raise ValueError(f"claimed distance must be an integer, got {type(raw).__name__}")
        claimed = int(raw)
        if claimed < 1 or claimed > instance.n:
            raise ValueError(f"claimed distance out of range [1, {instance.n}]")
        return claimed


# ---------------------------------------------------------------------- search

#: The baseline's search budget, stated here so a miner can read exactly what they have
#: to beat. Counted in candidate codes evaluated, not in wall-clock, so it means the
#: same thing on every machine.
BASELINE_RESTARTS = 3
BASELINE_MOVES = 600

#: The reference solver's budget. Capped explicitly: the audit runs this over five
#: instances per track, and an unbounded search here is how an audit ends up hanging.
STRONGER_RESTARTS = 10
STRONGER_MOVES = 9_000


def _search(instance: CodeInstance, restarts: int, moves: int, targeted: bool) -> dict:
    """Shared engine: random restarts, plateau-accepting climb, two move sets.

    With `targeted=False` a move flips a uniformly random bit of a uniformly random free
    row. With `targeted=True` it flips a bit of a row that participates in a current
    minimum-weight codeword, at a position where that codeword is zero — the flip that
    directly lengthens the word holding the distance down. Same budget, better aim.
    """
    rng = generator(derive(instance.seed, f"search-{restarts}-{moves}-{int(targeted)}"))
    n, k = instance.n, instance.k
    fixed = _rows_to_masks(instance.fixed_rows)
    fixed_count = len(fixed)
    free_count = k - fixed_count
    full_mask = (1 << n) - 1
    per_restart = max(1, moves // max(1, restarts))

    best_masks: list[int] | None = None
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

    assert best_masks is not None
    return {"generator": _masks_to_rows(best_masks, n), "distance": int(best_distance)}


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


def _random_start(rng, fixed: list[int], free_count: int, n: int) -> list[int]:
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


def stronger_solver(instance: CodeInstance) -> dict:
    """The same climb with aimed moves and a larger budget.

    Not shipped to miners, and deliberately unclever: it uses no coding theory at all.

    **Read its margin carefully — it is a floor, and most of it is budget.** Measured
    over five instances a track, with the baseline given multiples of its own budget:

    | track | baseline | 3x | 9x | this solver | ceiling |
    |---|---|---|---|---|---|
    | `n24-k10` | 6.00 | 7.00 | 7.00 | 7.00 | 8 |
    | `n24-k12` | 5.20 | 5.60 | 6.00 | 6.00 | 8 |
    | `n32-k11` | 9.00 | 9.00 | 9.60 | 9.80 | 12 |

    So the 9-16% this reports against the baseline is a foothill that a miner buys with
    compute, and it runs out. What it runs out *below* is the point: nine times the
    budget still lands at 75%, 75% and 80% of a ceiling that is reachable on every
    instance by construction. A row-level greedy builder was tried as a second generic
    method and did no better, which is evidence that the remaining gap is not a search
    budget at all.

    That gap — 6 to 8, and 9.6 to 12 — is what this competition is paying for, and
    closing it needs coding theory rather than a longer climb. The audit cannot
    demonstrate it, because a reference solver that reached the ceiling would be handing
    out the construction; `goodcodes.py` is what guarantees the target exists.
    """
    return _search(
        instance,
        restarts=STRONGER_RESTARTS,
        moves=STRONGER_MOVES,
        targeted=True,
    )
