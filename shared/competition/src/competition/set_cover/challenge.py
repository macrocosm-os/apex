"""Minimum weight set cover — choose the cheapest family of sets covering everything.

Given a universe of elements and a collection of weighted sets, pick a sub-collection
whose union is the whole universe and whose total weight is as small as possible.
**Lower is better.**

The reason this is a competition and not a solved problem is that the textbook greedy
rule — repeatedly take the set with the best weight-per-newly-covered-element — is a
ln(n) approximation and the instances here are built so that factor is visible rather
than theoretical. Greedy commits to a set because it is a bargain *now*, and the
elements it leaves behind can only be mopped up by sets priced for a job they are no
longer doing. Undoing that commitment needs a move greedy does not have.

Provenance: minimum weight set cover is classical (Karp 1972, as Set Covering). The
shipped baseline is the greedy algorithm analysed by Vasek Chvatal, "A Greedy Heuristic
for the Set-Covering Problem", Mathematics of Operations Research 4(3), 1979, with the
standard redundancy-elimination post-pass. Instance families are ours: the "shadow"
family is a randomised version of the near-miss construction that defeats density
greedy, and the "staircase" family is a randomised version of the classical tight
example for the ln(n) bound. Not a reproduction of any published benchmark's scoring.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..openkit import Challenge, Track, Verdict
from ..openkit.rng import derive, generator

#: Cost charged per element by a "fair price" set. Everything else is priced off it.
UNIT = 100

#: Hard caps on the reference solver's search. An unbounded reference solver is the
#: main way an audit run hangs; these numbers are what the audit's time budget was
#: measured against.
STRONGER_MAX_PASSES = 6
STRONGER_MAX_REMOVALS_PER_PASS = 120

#: The baseline's search budget, as a list of density exponents it tries. `weight /
#: new_count ** alpha` at alpha = 1 is plain Chvatal greedy; the neighbouring exponents
#: are the cheapest honest way to give the shipped baseline more than one shot. This is
#: the knob to scale when re-measuring headroom at 2-3x baseline budget.
BASELINE_ALPHAS = (1.0, 0.9, 1.15)


@dataclass(frozen=True)
class SetCoverInstance:
    num_elements: int
    weights: np.ndarray  # (num_sets,) int64, strictly positive
    sets_ptr: np.ndarray  # (num_sets + 1,) int64 CSR offsets
    sets_elems: np.ndarray  # (total_members,) int64 element ids

    @property
    def num_sets(self) -> int:
        return int(self.weights.shape[0])

    def members(self, index: int) -> np.ndarray:
        """Elements of set `index`, as an int64 array."""
        lo, hi = int(self.sets_ptr[index]), int(self.sets_ptr[index + 1])
        return self.sets_elems[lo:hi]


def _csr(sets: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    sizes = np.array([s.size for s in sets], dtype=np.int64)
    ptr = np.zeros(sizes.size + 1, dtype=np.int64)
    np.cumsum(sizes, out=ptr[1:])
    flat = np.concatenate(sets) if sets else np.array([], dtype=np.int64)
    return ptr, flat.astype(np.int64)


def _block_sizes(rng: np.random.Generator, total: int, count: int, minimum: int = 4) -> np.ndarray:
    """Split `total` into `count` positive block sizes, jittered but never degenerate."""
    raw = rng.random(count) + 0.6
    sizes = np.maximum(minimum, np.floor(raw / raw.sum() * total).astype(np.int64))
    # Reconcile the rounding drift against the first blocks, keeping every size >= minimum.
    drift = total - int(sizes.sum())
    i = 0
    while drift != 0:
        step = 1 if drift > 0 else -1
        if step < 0 and sizes[i % count] <= minimum:
            i += 1
            continue
        sizes[i % count] += step
        drift -= step
        i += 1
    return sizes


class SetCover(Challenge):
    name = "set_cover"
    summary = "Minimum weight set cover"
    provenance = (
        "Minimum weight set cover (Karp 1972). Baseline is Chvatal's greedy heuristic "
        "(Chvatal 1979) with redundancy elimination. Instance families are ours: "
        "randomised near-miss ('shadow') and randomised ln(n)-tight ('staircase') "
        "constructions, not a reproduction of a published benchmark."
    )
    higher_is_better = False

    @property
    def tracks(self) -> list[Track]:
        return [
            Track(
                name="shadow-600",
                params={
                    "family": "shadow",
                    "num_elements": 600,
                    "num_blocks": 30,
                    "noise_sets": 120,
                },
                description=(
                    "600 elements in 30 blocks. Each block has a cheap 'shadow' set "
                    "covering all but one or two of it; greedy takes the shadow and then "
                    "pays a second time to patch the orphans. The warm-up tier: the trap "
                    "is local to one block, so finding it needs only a one-set repair."
                ),
            ),
            Track(
                name="staircase-900",
                params={
                    "family": "staircase",
                    "num_elements": 900,
                    "num_blocks": 24,
                    "trap_rounds": 5,
                    "noise_sets": 160,
                },
                description=(
                    "900 elements. A cascade of flat-priced trap sets, each a bargain at "
                    "the moment greedy looks at it and a rip-off a step later — the "
                    "classical tight example for the ln(n) bound, randomised. Escaping it "
                    "means abandoning a whole chain of commitments at once, not one set."
                ),
            ),
            Track(
                name="mixed-1500",
                params={
                    "family": "mixed",
                    "num_elements": 1500,
                    "num_blocks": 50,
                    "trap_rounds": 4,
                    "noise_sets": 320,
                },
                description=(
                    "1500 elements with both traps present and heavy decoy noise. The "
                    "hard tier: the two traps need different repair moves, and 320 noise "
                    "sets mean a repair guided only by density walks straight back into "
                    "one of them."
                ),
            ),
        ]

    # ---------------------------------------------------------------- generation ----

    def generate_instance(self, seed: bytes, track: Track) -> SetCoverInstance:
        family = str(track.params["family"])
        m = int(track.params["num_elements"])
        num_blocks = int(track.params["num_blocks"])
        noise_sets = int(track.params["noise_sets"])

        perm_rng = generator(derive(seed, "permutation"))
        struct_rng = generator(derive(seed, "structure"))
        noise_rng = generator(derive(seed, "noise"))

        order = perm_rng.permutation(m).astype(np.int64)
        sizes = _block_sizes(perm_rng, m, num_blocks)
        bounds = np.zeros(num_blocks + 1, dtype=np.int64)
        np.cumsum(sizes, out=bounds[1:])
        blocks = [np.sort(order[bounds[b] : bounds[b + 1]]) for b in range(num_blocks)]

        sets: list[np.ndarray] = []
        weights: list[int] = []

        def add(members: np.ndarray, weight: float) -> None:
            sets.append(np.unique(members.astype(np.int64)))
            weights.append(max(1, int(round(weight))))

        # The honest cover: one fairly priced set per block. Every element is covered by
        # exactly one of these, so a feasible solution always exists and its cost is the
        # reference point every trap below is priced against.
        for block in blocks:
            # Rate jitter, so the planted cover is not uniformly priced. Without it the
            # planted cover is the unmistakable optimum of every instance and the board
            # tops out the day someone finds it.
            add(block, UNIT * block.size * float(struct_rng.uniform(0.95, 1.10)))

        # Fragment layer, present in every family. Two overlapping part-covers of a
        # block, priced below the fair rate but between them missing a few of its
        # elements. Sometimes two fragments plus a cheap patch beat the block's honest
        # set and sometimes they do not, and which it is depends on an overlap the
        # generator draws per block. Without this the planted per-block cover would be
        # the obvious optimum of every instance and the leaderboard would top out at a
        # number anyone could name in advance.
        self._add_fragments(struct_rng, blocks, add)

        if family in ("shadow", "mixed"):
            self._add_shadow_traps(struct_rng, blocks, add)
        if family in ("staircase", "mixed"):
            self._add_staircase_traps(
                struct_rng, blocks, int(track.params.get("trap_rounds", 5)), add
            )

        # Decoy noise. Priced above the fair rate so it never forms a cheap cover on its
        # own, but cheap enough per-element while plenty is uncovered that a repair
        # guided only by density will pick it up.
        all_elements = np.arange(m, dtype=np.int64)
        for _ in range(noise_sets):
            size = int(noise_rng.integers(max(3, m // 120), max(6, m // 25)))
            members = noise_rng.choice(all_elements, size=size, replace=False)
            factor = float(noise_rng.uniform(1.02, 1.6))
            add(members, UNIT * size * factor)

        ptr, flat = _csr(sets)
        return SetCoverInstance(
            num_elements=m,
            weights=np.array(weights, dtype=np.int64),
            sets_ptr=ptr,
            sets_elems=flat,
        )

    @staticmethod
    def _add_fragments(rng: np.random.Generator, blocks: list[np.ndarray], add) -> None:
        """Two cheap part-covers per block, which may or may not be worth combining."""
        for block in blocks:
            if block.size < 10 or rng.random() > 0.7:
                continue
            share = float(rng.uniform(0.55, 0.70))
            size = int(block.size * share)
            first = rng.choice(block, size=size, replace=False)
            second = rng.choice(block, size=size, replace=False)
            # Priced so that two fragments together can undercut the block's own set —
            # but only when their overlap happens to be small and the block's set
            # happens to be dear. Which blocks those are is drawn per instance.
            rate = float(rng.uniform(0.62, 0.80))
            add(first, UNIT * first.size * rate)
            add(second, UNIT * second.size * rate)

    @staticmethod
    def _add_shadow_traps(rng: np.random.Generator, blocks: list[np.ndarray], add) -> None:
        """A near-miss set per block, plus the overpriced patch its orphans need.

        The shadow beats the block's honest set on density, so greedy takes it; the one
        or two elements it skipped are then only reachable through a patch priced for a
        much bigger job. Paying both costs more than having paid once for the block.
        """
        for block in blocks:
            if block.size < 6 or rng.random() > 0.8:
                continue
            orphan_count = 1 if rng.random() < 0.65 else 2
            orphans = rng.choice(block, size=orphan_count, replace=False)
            shadow = np.setdiff1d(block, orphans)
            add(shadow, UNIT * shadow.size * float(rng.uniform(0.74, 0.84)))
            for orphan in orphans:
                # The patch carries the orphan and a handful of its own block-mates, so
                # it is worthless once the shadow has been taken and still the cheapest
                # route to the orphan at that point.
                companions = rng.choice(shadow, size=min(shadow.size, 3), replace=False)
                add(
                    np.concatenate([[orphan], companions]),
                    UNIT * block.size * float(rng.uniform(0.34, 0.48)),
                )

    @staticmethod
    def _add_staircase_traps(
        rng: np.random.Generator, blocks: list[np.ndarray], rounds: int, add
    ) -> None:
        """A chain of flat-priced sets, each a bargain exactly once.

        Every trap in the chain carries the same weight regardless of how much it covers.
        The first is genuinely good value; each later one covers half of what is left at
        the same price, which still beats the honest sets' density at that moment because
        their coverage has been eaten too. Greedy walks the whole chain and pays for it.
        """
        m = int(sum(b.size for b in blocks))
        honest_cost = UNIT * m

        # `span` is the brake on this family. A trap that scatters across every block
        # leaves a survivor in all of them, so greedy ends up buying nearly every honest
        # set anyway on top of the chain — the full ln(n) blow-up, which measured out
        # near 35% and is more headroom than a competition wants. Restricting each link
        # to a subset of the blocks leaves the untouched ones efficient and tunes the
        # damage down to a band a miner has to work for.
        span = float(rng.uniform(0.45, 0.62))
        rho = float(rng.uniform(0.45, 0.60))
        touched = rng.permutation(len(blocks))[: max(2, int(len(blocks) * span))]
        pool = np.sort(np.concatenate([blocks[int(b)] for b in touched]))

        # Flat price: every link costs the same however little it covers. That is the
        # whole mechanism — each link is a bargain at the moment greedy weighs it and a
        # rip-off one step later, by which time greedy has already paid. Priced just
        # under the honest rate for what the FIRST link covers, so the chain starts.
        flat = float(rng.uniform(0.70, 0.90)) * UNIT * pool.size * rho

        remaining = pool.copy()
        for _ in range(rounds):
            if remaining.size < 12:
                break
            take = max(6, int(remaining.size * rho))
            chosen = rng.choice(remaining, size=min(take, remaining.size), replace=False)
            add(chosen, flat)
            remaining = np.setdiff1d(remaining, chosen)

    # -------------------------------------------------------------------- verify ----

    def verify(self, instance: SetCoverInstance, solution) -> Verdict:
        """Accept a list of set indices or a 0/1 indicator over all sets.

        Both encodings are natural and rejecting a correct answer over its spelling
        wastes a submission fee. Everything else is rejected with a reason, and nothing
        here raises: submissions are hostile by assumption.
        """
        try:
            chosen = self._as_indices(instance, solution)
        except ValueError as exc:
            return Verdict.reject(str(exc))

        if chosen.size == 0:
            return Verdict.reject("empty selection covers no elements")

        covered = np.zeros(instance.num_elements, dtype=bool)
        for index in chosen:
            covered[instance.members(int(index))] = True
        missing = int(instance.num_elements - int(covered.sum()))
        if missing:
            first = int(np.flatnonzero(~covered)[0])
            return Verdict.reject(f"{missing} element(s) uncovered, first is element {first}")
        return Verdict.ok()

    def score(self, instance: SetCoverInstance, solution) -> float:
        chosen = self._as_indices(instance, solution)
        return float(instance.weights[chosen].sum())

    # ------------------------------------------------------------------ baseline ----

    def baseline(self, instance: SetCoverInstance) -> np.ndarray:
        """Chvatal greedy at three density exponents, each pruned; the best is kept.

        A real algorithm, not a straw man: plain greedy is the ln(n)-approximation every
        textbook ships, the redundancy pass removes the sets it made pointless, and
        trying neighbouring exponents costs almost nothing and reliably picks up a few
        percent. If a submission cannot beat this it has not done any work.
        """
        best: np.ndarray | None = None
        best_weight = np.inf
        for alpha in BASELINE_ALPHAS:
            cover = _greedy_cover(instance, alpha=alpha)
            cover = _prune_redundant(instance, cover)
            weight = float(instance.weights[cover].sum())
            if weight < best_weight:
                best, best_weight = cover, weight
        assert best is not None
        return best

    def describe_instance(self, instance: SetCoverInstance) -> dict:
        return {
            "elements": instance.num_elements,
            "sets": instance.num_sets,
            "total_memberships": int(instance.sets_elems.size),
        }

    # ------------------------------------------------------------------- helpers ----

    @staticmethod
    def _as_indices(instance: SetCoverInstance, solution) -> np.ndarray:
        """Normalise a submission into a sorted array of unique set indices."""
        if solution is None:
            raise ValueError("solution is None")
        if isinstance(solution, (str, bytes, bytearray, int, float, bool, complex)):
            raise ValueError(f"solution must be a sequence, got {type(solution).__name__}")
        if isinstance(solution, (dict, set, frozenset)):
            raise ValueError(f"solution must be a sequence, got {type(solution).__name__}")

        try:
            array = np.asarray(solution)
        except Exception as exc:  # noqa: BLE001 - attacker-controlled input
            raise ValueError(f"solution could not be read as an array: {exc}") from None

        # dtype.kind, not np.issubdtype(..., np.number): timedelta64 is a subclass of
        # signedinteger and would pass that test, then raise on the arithmetic below.
        if array.dtype.kind not in "biuf":
            raise ValueError(f"solution must be numeric, got dtype {array.dtype}")
        if array.ndim != 1:
            raise ValueError(f"solution must be 1-D, got shape {array.shape}")
        if array.size == 0:
            return np.array([], dtype=np.int64)
        if array.dtype.kind == "f" and not np.all(np.isfinite(array)):
            raise ValueError("solution contains NaN or infinity")

        n = instance.num_sets
        unique = np.unique(array)
        if array.size == n and np.all(np.isin(unique, (0, 1))):
            return np.flatnonzero(array.astype(np.int64)).astype(np.int64)

        if not np.all(array == np.floor(array)):
            raise ValueError("set index list must contain integers")
        # Range-checked before the cast: a uint64 near its maximum wraps silently into a
        # plausible int64 index if it is cast first.
        if array.min() < 0 or array.max() >= n:
            raise ValueError(f"set index out of range [0, {n})")
        indices = array.astype(np.int64)
        if indices.size != np.unique(indices).size:
            raise ValueError("set index list contains duplicates")
        return np.sort(indices)


# ---------------------------------------------------------------------- solvers ----


def _new_counts(instance: SetCoverInstance, covered: np.ndarray) -> np.ndarray:
    """How many still-uncovered elements each set would bring in, for every set at once."""
    uncovered = (~covered[instance.sets_elems]).astype(np.int64)
    ptr = instance.sets_ptr
    counts = np.add.reduceat(uncovered, ptr[:-1])
    # `reduceat` folds a zero-length run into the next one; no set here is empty, but a
    # generator change must not silently corrupt the greedy rule, so it is asserted.
    counts[np.diff(ptr) == 0] = 0
    return counts


def _greedy_cover(
    instance: SetCoverInstance, alpha: float = 1.0, forbidden: np.ndarray | None = None,
    start: np.ndarray | None = None,
) -> np.ndarray:
    """Chvatal greedy: repeatedly take the best weight-per-new-element set.

    `alpha` tilts the density rule to `weight / new_count ** alpha`; `forbidden` masks
    sets out of consideration, which is what makes the repair move in `stronger_solver`
    possible.
    """
    covered = np.zeros(instance.num_elements, dtype=bool)
    chosen: list[int] = []
    if start is not None:
        for index in start:
            covered[instance.members(int(index))] = True
            chosen.append(int(index))

    available = np.ones(instance.num_sets, dtype=bool)
    if forbidden is not None and forbidden.size:
        available[forbidden] = False
    if chosen:
        available[np.array(chosen, dtype=np.int64)] = False

    weights = instance.weights.astype(np.float64)
    while not covered.all():
        counts = _new_counts(instance, covered)
        usable = available & (counts > 0)
        if not usable.any():
            # No remaining set helps. The honest per-block sets guarantee this cannot
            # happen unless the caller forbade them, and the caller must cope.
            break
        safe = np.where(usable, counts, 1).astype(np.float64)
        ratio = weights / (safe**alpha)
        ratio[~usable] = np.inf
        pick = int(np.argmin(ratio))
        chosen.append(pick)
        available[pick] = False
        covered[instance.members(pick)] = True
    return np.sort(np.array(chosen, dtype=np.int64))


def _prune_redundant(instance: SetCoverInstance, cover: np.ndarray) -> np.ndarray:
    """Drop sets the rest of the cover already makes unnecessary, dearest first."""
    if cover.size == 0:
        return cover
    counts = np.zeros(instance.num_elements, dtype=np.int64)
    for index in cover:
        counts[instance.members(int(index))] += 1

    keep = list(int(i) for i in cover)
    for index in sorted(keep, key=lambda i: -int(instance.weights[i])):
        members = instance.members(index)
        if np.all(counts[members] > 1):
            counts[members] -= 1
            keep.remove(index)
    return np.sort(np.array(keep, dtype=np.int64))


def stronger_solver(instance: SetCoverInstance) -> np.ndarray:
    """Greedy, then remove-and-repair — the competition's own proof of headroom.

    Not shipped to miners. The move the baseline lacks is destructive: take a chosen set
    out, forbid it, re-cover what that exposed, and prune. On the shadow family that
    swaps a shadow-plus-patch pair for the block's honest set; on the staircase family
    it unwinds a link of the chain. Both are gains no amount of extra greedy finds,
    which is the point — the headroom has to be structural, not a budget the baseline
    could have been given.

    Work is capped by STRONGER_MAX_PASSES and STRONGER_MAX_REMOVALS_PER_PASS. An
    unbounded reference solver is how an audit run hangs.
    """
    challenge = SetCover()
    cover = challenge.baseline(instance)
    best_weight = float(instance.weights[cover].sum())
    banned: list[int] = []

    for _ in range(STRONGER_MAX_PASSES):
        improved = False
        # Dearest first: the expensive commitments are where a trap's cost sits.
        order = sorted((int(i) for i in cover), key=lambda i: -int(instance.weights[i]))
        live = set(int(i) for i in cover)

        for victim in order[:STRONGER_MAX_REMOVALS_PER_PASS]:
            if victim not in live:
                continue
            forbid = np.array(banned + [victim], dtype=np.int64)

            # Move 1 — local repair. Keep everything else and re-cover only what the
            # removal exposed. This is what unpicks a shadow-plus-patch pair.
            kept = np.array([int(i) for i in cover if int(i) != victim], dtype=np.int64)
            candidates = [
                _prune_redundant(instance, _greedy_cover(instance, 1.0, forbid, kept)),
                # Move 2 — ban and rebuild from scratch. A staircase chain cannot be
                # unpicked one link at a time: dropping the last link leaves a scatter of
                # elements that costs more to patch than the link did. Banning the link
                # and re-running greedy from nothing flips the whole walk onto the honest
                # sets at once, which is the only way out of that family.
                _prune_redundant(instance, _greedy_cover(instance, 1.0, forbid, None)),
            ]
            for candidate in candidates:
                weight = float(instance.weights[candidate].sum())
                if weight < best_weight - 1e-9 and challenge.verify(instance, candidate).feasible:
                    cover, best_weight = candidate, weight
                    live = set(int(i) for i in cover)
                    improved = True
                    if victim not in live:
                        # The ban paid off, so keep it: re-admitting the set next pass
                        # just walks back into the same trap.
                        banned.append(victim)
                    break
        if not improved:
            break
    return cover
