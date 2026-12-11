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


def min_distance(masks: list[int]) -> int:
    """Exact minimum distance: the lightest non-zero codeword, by Gray-code enumeration.

    Each step of the enumeration flips one generator row into the running codeword, so
    all `2^k - 1` non-zero codewords cost one XOR and one popcount each. Returns 0 when
    the rows are linearly dependent, which means some non-zero coefficient vector
    produces the zero codeword — a degenerate "code" the verifier rejects on rank.
    """
    k = len(masks)
    if k == 0:
        return 0
    best = 1 << 62
    codeword = 0
    for index in range(1, 1 << k):
        codeword ^= masks[(index & -index).bit_length() - 1]
        weight = codeword.bit_count()
        if weight == 0:
            return 0
        if weight < best:
            best = weight
    return best


def min_distance_at_least(masks: list[int], target: int) -> bool:
    """Whether every non-zero codeword weighs at least `target`, aborting on the first
    counterexample.

    The search loop asks this far more often than it needs the exact distance, and a
    candidate that is going to be rejected is usually rejected within a handful of
    codewords.
    """
    k = len(masks)
    if k == 0:
        return False
    codeword = 0
    for index in range(1, 1 << k):
        codeword ^= masks[(index & -index).bit_length() - 1]
        if codeword.bit_count() < target:
            return False
    return True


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
                name="n16-k8",
                params={"n": 16, "k": 8, "fixed_rows": 2, "fixed_min_weight": 6},
                description=(
                    "Rate one-half and short: [16, 8] codes top out at distance 5, and "
                    "the two fixed rows remove most of the easy ways to get there. 255 "
                    "codewords an evaluation. The warm-up tier."
                ),
            ),
            Track(
                name="n32-k6",
                params={"n": 32, "k": 6, "fixed_rows": 2, "fixed_min_weight": 14},
                description=(
                    "Low rate, long block: only 63 codewords to weigh, so evaluation is "
                    "nearly free and the difficulty is entirely the size of the search "
                    "space — 32 bits per free row, four free rows. A different regime, "
                    "not a different size."
                ),
            ),
            Track(
                name="n24-k12",
                params={"n": 24, "k": 12, "fixed_rows": 3, "fixed_min_weight": 8},
                description=(
                    "Rate one-half at the dimension where exact evaluation starts to "
                    "bite: 4095 codewords every time you touch a bit. The [24, 12, 8] "
                    "extended Golay code shows distance 8 is possible; reaching it "
                    "through three imposed rows is another matter. The hard tier."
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
        masks = self._draw_fixed(rng, n, rows, floor)
        return CodeInstance(
            n=n,
            k=k,
            fixed_rows=_masks_to_rows(masks, n),
            seed=seed,
        )

    @staticmethod
    def _draw_fixed(rng: np.random.Generator, n: int, rows: int, floor: int) -> list[int]:
        """Draw `rows` independent vectors whose span has minimum weight at least `floor`.

        Rejection sampling with a deterministic generator. The floor matters: a fixed
        subcode containing a light codeword would cap every submission's score at that
        weight, and the track would be decided by the draw rather than by the search.
        """
        for _ in range(10_000):
            candidate = []
            for _ in range(rows):
                positions = rng.choice(n, size=n // 2, replace=False)
                mask = 0
                for position in positions.tolist():
                    mask |= 1 << int(position)
                candidate.append(mask)
            if _rank(candidate) != rows:
                continue
            if min_distance(candidate) >= floor:
                return candidate
        raise RuntimeError(  # pragma: no cover - floor is calibrated well inside reach
            f"could not draw {rows} fixed rows of span weight >= {floor} in n={n}"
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
        """Randomised construction with plateau-accepting hill climbing on single bits.

        A real algorithm, and the one a competent implementer reaches for before opening
        a textbook: seed the free rows at random, then repeatedly flip one bit of one
        free row and keep the flip whenever the minimum distance does not fall. Accepting
        equal moves matters — the landscape is full of plateaus and a strictly improving
        climb stalls at once. Several restarts, because a single climb is at the mercy of
        its start.

        The fixed rows are used verbatim as the first rows of the generator, which is the
        cheapest way to satisfy the containment constraint.
        """
        return _search(instance, restarts=3, evaluation_budget=600_000)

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


def _search(instance: CodeInstance, restarts: int, evaluation_budget: int) -> dict:
    """Shared engine for the baseline and the reference solver.

    `evaluation_budget` is counted in *codewords weighed*, not in iterations, because an
    iteration costs `2^k - 1` codewords and the tracks differ by a factor of sixty-five
    in that. Budgeting the real work is what keeps a k=6 track from running sixty times
    longer than a k=12 one for the same nominal effort.
    """
    rng = generator(derive(instance.seed, f"search-{restarts}-{evaluation_budget}"))
    n, k = instance.n, instance.k
    fixed = _rows_to_masks(instance.fixed_rows)
    free_count = k - len(fixed)
    full_mask = (1 << n) - 1

    per_evaluation = max(1, (1 << k) - 1)
    iterations = max(32, evaluation_budget // (per_evaluation * max(1, restarts)))

    best_masks: list[int] | None = None
    best_distance = -1

    for _ in range(restarts):
        masks = _random_start(rng, fixed, free_count, n)
        distance = min_distance(masks)

        for _ in range(iterations):
            row = len(fixed) + int(rng.integers(0, free_count)) if free_count else None
            if row is None:
                break
            bit = int(rng.integers(0, n))
            candidate = list(masks)
            candidate[row] ^= 1 << bit
            if candidate[row] == 0 or candidate[row] > full_mask:
                continue
            if not min_distance_at_least(candidate, distance):
                continue
            if _rank(candidate) != k:
                continue
            masks = candidate
            # Only pay for the exact distance when the plateau may have been left.
            if min_distance_at_least(masks, distance + 1):
                distance = min_distance(masks)

        if distance > best_distance:
            best_masks, best_distance = list(masks), distance

    assert best_masks is not None
    return {
        "generator": _masks_to_rows(best_masks, n),
        "distance": int(best_distance),
    }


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


#: The reference solver's budget, as a multiple of the baseline's. Capped explicitly:
#: the audit runs this over five instances per track and an unbounded search here is how
#: an audit ends up hanging.
STRONGER_RESTARTS = 8
STRONGER_EVALUATION_BUDGET = 4_000_000


def stronger_solver(instance: CodeInstance) -> dict:
    """The same climb, with more restarts and a larger budget — the headroom proof.

    Not shipped to miners, and deliberately unclever: it proves the competition has room
    in it without revealing a construction, which is what the miners are being paid to
    find. If more of the same search could not beat the baseline, the baseline would
    already be at the ceiling and the competition would sit dead.
    """
    return _search(
        instance,
        restarts=STRONGER_RESTARTS,
        evaluation_budget=STRONGER_EVALUATION_BUDGET,
    )
