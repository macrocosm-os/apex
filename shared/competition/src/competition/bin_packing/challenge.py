"""One-dimensional bin packing with item conflicts — use as few bins as possible.

Every item has a size; every bin has the same capacity. Pack all of them into bins so
that no bin is overfilled and no two *conflicting* items share a bin. Minimise the
number of bins used. **Lower is better.**

The conflict graph is what separates this from the textbook problem. Without it, a bin
is characterised entirely by how much room is left; with it, two bins with identical
free space can accept completely different items, and the greedy rule that drives
first-fit-decreasing — put the item in the first bin it fits — stops being a reasonable
proxy for anything.

Instance sizes follow Falkenauer's **triplet** scheme rather than a uniform draw, and
that choice is the whole competition. On uniformly random sizes first-fit-decreasing
lands within a percent or so of optimal and there is nothing for a miner to win. On
triplets — items generated in groups of three that fill a bin exactly — FFD is
systematically trapped: it places the large items first, pairs them greedily with the
largest item that still fits, and strands the remainder. The gap is structural and it
does not close by running FFD longer.

Provenance: one-dimensional bin packing is classical (Garey & Johnson 1979, problem
SR1). The triplet instance scheme is Emanuel Falkenauer, "A hybrid grouping genetic
algorithm for bin packing", Journal of Heuristics 2(1), 1996 — the t60/t120/t249/t501
family. The conflict-graph variant is bin packing with conflicts (Jansen & Ohring 1997).
Instances are generated to Falkenauer's scheme rather than copied from his published
files, and the conflict graphs are ours; the scoring is this competition's own.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..openkit import Challenge, Track, Verdict
from ..openkit.rng import derive, generator

#: Bin capacity for every track. Falkenauer's triplet scheme is defined against 1000.
CAPACITY = 1000

#: Cap on the reference solver's bin-elimination polish. An unbounded reference solver
#: is the main way an audit run hangs, and this is the number the audit's timings were
#: taken against. The completion search has its own caps, declared beside it below.
STRONGER_MAX_ROUNDS = 40

#: The baseline's search budget: how many times it tries to empty its least-full bin by
#: straight reinsertion. This is the knob to scale when re-measuring headroom at 2-3x
#: baseline budget.
BASELINE_ELIMINATION_PASSES = 2


@dataclass(frozen=True)
class BinPackingInstance:
    sizes: np.ndarray  # (n,) int64, each <= capacity
    capacity: int
    conflicts: np.ndarray  # (n, n) bool, symmetric, zero diagonal
    conflict_ptr: np.ndarray  # (n + 1,) int64 CSR offsets
    conflict_nodes: np.ndarray  # (2 * num_conflicts,) int64

    @property
    def n(self) -> int:
        return int(self.sizes.shape[0])

    def conflicts_with(self, item: int) -> np.ndarray:
        """The items that may not share a bin with `item`, as an int64 array."""
        lo, hi = int(self.conflict_ptr[item]), int(self.conflict_ptr[item + 1])
        return self.conflict_nodes[lo:hi]


def _conflict_csr(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = matrix.shape[0]
    degrees = matrix.sum(axis=1).astype(np.int64)
    ptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(degrees, out=ptr[1:])
    nodes = np.concatenate([np.flatnonzero(matrix[i]) for i in range(n)]) if n else np.array([])
    return ptr, nodes.astype(np.int64)


class BinPacking(Challenge):
    name = "bin_packing"
    summary = "One-dimensional bin packing with item conflicts"
    provenance = (
        "One-dimensional bin packing (Garey & Johnson 1979, SR1) with conflicts "
        "(Jansen & Ohring 1997). Sizes follow Falkenauer's triplet scheme (Falkenauer "
        "1996, Journal of Heuristics 2(1)), generated to the published scheme rather "
        "than copied from the published instance files. Conflict graphs and scoring "
        "are this competition's own."
    )
    higher_is_better = False

    @property
    def tracks(self) -> list[Track]:
        return [
            Track(
                name="triplet-240",
                params={
                    "family": "triplet",
                    "n": 240,
                    "conflict_model": "none",
                    "conflict_density": 0.0,
                },
                description=(
                    "240 items in Falkenauer triplets, no conflicts: the classical t-family "
                    "problem, where every bin has a perfect three-item filling and "
                    "first-fit-decreasing reliably fails to find most of them. The warm-up "
                    "tier, and the one where the gap is purely about packing."
                ),
            ),
            Track(
                name="triplet-conflict-360",
                params={
                    "family": "triplet",
                    "n": 360,
                    "conflict_model": "sparse",
                    "conflict_density": 0.012,
                },
                description=(
                    "360 items in triplets under a sparse uniform conflict graph. The "
                    "perfect fillings are still there but some of them are now forbidden, "
                    "so a packing heuristic that reasons only about free space chases "
                    "triples it is not allowed to make."
                ),
            ),
            Track(
                name="triplet-exclusion-450",
                params={
                    "family": "triplet",
                    "n": 450,
                    "conflict_model": "clustered",
                    "conflict_density": 1.0,
                    "num_clusters": 6,
                },
                description=(
                    "450 items in triplets, partitioned into 6 classes, with conflict "
                    "between every pair in the same class. No bin may contain two items "
                    "of one class, so a bin's three items must come from three different "
                    "ones and most of the perfect triples the sizes allow are forbidden. "
                    "The hard tier: the packing and the exclusion pull in different "
                    "directions and a heuristic that optimises either alone loses."
                ),
            ),
        ]

    # ---------------------------------------------------------------- generation ----

    def generate_instance(self, seed: bytes, track: Track) -> BinPackingInstance:
        family = str(track.params["family"])
        n = int(track.params["n"])
        model = str(track.params["conflict_model"])
        density = float(track.params["conflict_density"])

        size_rng = generator(derive(seed, "sizes"))
        order_rng = generator(derive(seed, "order"))
        conflict_rng = generator(derive(seed, "conflicts"))

        if family != "triplet":  # pragma: no cover - guarded by the track table
            raise ValueError(f"unknown family {family!r}")
        sizes = _triplet_sizes(size_rng, n)

        # Shuffle, so item index carries no information about which group an item came
        # from. Without this the planted perfect packing is readable straight off the
        # index and the competition is a formatting exercise.
        sizes = sizes[order_rng.permutation(sizes.size)]

        matrix = np.zeros((n, n), dtype=bool)
        if model == "sparse":
            upper = np.triu(conflict_rng.random((n, n)) < density, k=1)
            matrix = upper | upper.T
        elif model == "clustered":
            clusters = conflict_rng.integers(0, int(track.params["num_clusters"]), size=n)
            same = clusters[:, None] == clusters[None, :]
            upper = np.triu(same & (conflict_rng.random((n, n)) < density), k=1)
            matrix = upper | upper.T
        elif model != "none":  # pragma: no cover - guarded by the track table
            raise ValueError(f"unknown conflict model {model!r}")
        np.fill_diagonal(matrix, False)

        ptr, nodes = _conflict_csr(matrix)
        return BinPackingInstance(
            sizes=sizes.astype(np.int64),
            capacity=CAPACITY,
            conflicts=matrix,
            conflict_ptr=ptr,
            conflict_nodes=nodes,
        )

    # -------------------------------------------------------------------- verify ----

    def verify(self, instance: BinPackingInstance, solution) -> Verdict:
        """Reject anything that overfills a bin, seats a conflicting pair, or omits an item.

        Never raises: submissions are hostile by assumption, and an exception escaping a
        verifier reads to a miner as a platform fault rather than a rejected answer.
        """
        try:
            assignment = self._as_assignment(instance, solution)
        except ValueError as exc:
            return Verdict.reject(str(exc))

        # Every item must be placed. The assignment is length-checked above, so this is
        # about *capacity*, not about a missing entry — but a bin index out of range
        # would already have been rejected, and that is the only way to omit an item.
        loads = np.bincount(assignment, weights=instance.sizes, minlength=instance.n)
        over = np.flatnonzero(loads > instance.capacity)
        if over.size:
            bin_id = int(over[0])
            return Verdict.reject(
                f"bin {bin_id} holds {int(loads[bin_id])} > capacity {instance.capacity}"
            )

        # Conflicts, walked over the sparse edge list rather than the dense matrix: the
        # matrix is O(n^2) and the edge list is what a hostile submission can actually
        # make expensive.
        ptr, nodes = instance.conflict_ptr, instance.conflict_nodes
        for item in range(instance.n):
            lo, hi = int(ptr[item]), int(ptr[item + 1])
            if lo == hi:
                continue
            neighbours = nodes[lo:hi]
            clash = neighbours[assignment[neighbours] == assignment[item]]
            if clash.size:
                return Verdict.reject(
                    f"items {item} and {int(clash[0])} conflict but share bin "
                    f"{int(assignment[item])}"
                )
        return Verdict.ok()

    def score(self, instance: BinPackingInstance, solution) -> float:
        assignment = self._as_assignment(instance, solution)
        return float(np.unique(assignment).size)

    # ------------------------------------------------------------------ baseline ----

    def baseline(self, instance: BinPackingInstance) -> np.ndarray:
        """Conflict-aware first-fit-decreasing, then a bounded bin-elimination pass.

        FFD is the standard competent answer to bin packing and is an 11/9-approximation
        on the unconstrained problem, so this is a real algorithm, not a straw man. The
        elimination pass afterwards takes the least-full bin and tries to rehome its
        items one at a time into the bins that are already open, which is the cheapest
        honest improvement there is.
        """
        bins = _first_fit_decreasing(instance)
        for _ in range(BASELINE_ELIMINATION_PASSES):
            if not _eliminate_emptiest(instance, bins):
                break
        return _to_assignment(instance, bins)

    def describe_instance(self, instance: BinPackingInstance) -> dict:
        total = int(instance.sizes.sum())
        return {
            "items": instance.n,
            "capacity": instance.capacity,
            "total_size": total,
            # The volume bound: no packing can use fewer bins than this, whatever the
            # conflicts do. Useful context on the dashboard, not part of the score.
            "lower_bound_bins": int(-(-total // instance.capacity)),
            "conflict_edges": int(instance.conflict_nodes.size // 2),
        }

    # ------------------------------------------------------------------- helpers ----

    @staticmethod
    def _as_assignment(instance: BinPackingInstance, solution) -> np.ndarray:
        """Normalise a submission into an (n,) int64 array of bin indices."""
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
        if array.size != instance.n:
            raise ValueError(
                f"solution must give a bin for each of the {instance.n} items, got {array.size}"
            )
        if array.dtype.kind == "f" and not np.all(np.isfinite(array)):
            raise ValueError("solution contains NaN or infinity")
        if not np.all(array == np.floor(array)):
            raise ValueError("bin indices must be integers")
        # Range-checked before the cast: a uint64 near its maximum wraps silently into a
        # plausible int64 bin index if it is cast first.
        if array.min() < 0 or array.max() >= instance.n:
            raise ValueError(f"bin index out of range [0, {instance.n})")
        return array.astype(np.int64)


# ------------------------------------------------------------------ generation ----


def _triplet_sizes(rng: np.random.Generator, n: int) -> np.ndarray:
    """Falkenauer triplets: groups of three that fill a bin of 1000 exactly.

    The large item is drawn in [380, 490]; the second is drawn so that the third, which
    takes whatever is left, also lands in the admissible band. Every item ends up in
    [250, 490], and the optimal packing is exactly n/3 bins with no slack anywhere —
    which is precisely the structure first-fit-decreasing cannot find, because it fills
    the large items' bins with the largest partner that fits and strands the rest.
    """
    groups = n // 3
    out = np.empty(groups * 3, dtype=np.int64)
    for g in range(groups):
        a = int(rng.integers(380, 491))
        rest = CAPACITY - a
        low = max(250, rest - 500)
        high = rest // 2  # keeps b >= c, so c never exceeds b
        b = int(rng.integers(low, high + 1))
        out[3 * g : 3 * g + 3] = (a, b, rest - b)
    return out


# --------------------------------------------------------------------- solvers ----


class _Bins:
    """Open bins, with the bookkeeping every packing move needs kept incremental.

    `blocked[b]` is the union of the conflict rows of bin b's members, so asking whether
    an item may join a bin is one array lookup rather than a scan over its contents.
    Rebuilding that from scratch after every move is what makes a naive local search too
    slow to demonstrate anything inside the audit's time limit.
    """

    def __init__(self, instance: BinPackingInstance) -> None:
        self.instance = instance
        self.items: list[list[int]] = []
        self.load: list[int] = []
        self.blocked: list[np.ndarray] = []

    def open_bin(self) -> int:
        self.items.append([])
        self.load.append(0)
        self.blocked.append(np.zeros(self.instance.n, dtype=bool))
        return len(self.items) - 1

    def fits(self, item: int, b: int) -> bool:
        return (
            self.load[b] + int(self.instance.sizes[item]) <= self.instance.capacity
            and not self.blocked[b][item]
        )

    def place(self, item: int, b: int) -> None:
        self.items[b].append(item)
        self.load[b] += int(self.instance.sizes[item])
        self.blocked[b] |= self.instance.conflicts[item]

    def remove(self, item: int, b: int) -> None:
        self.items[b].remove(item)
        self.load[b] -= int(self.instance.sizes[item])
        # The blocked mask is a union and cannot be undone incrementally, so it is
        # rebuilt for this bin alone — O(members) and only on a removal.
        mask = np.zeros(self.instance.n, dtype=bool)
        for other in self.items[b]:
            mask |= self.instance.conflicts[other]
        self.blocked[b] = mask

    def drop_empty(self) -> None:
        keep = [b for b in range(len(self.items)) if self.items[b]]
        self.items = [self.items[b] for b in keep]
        self.load = [self.load[b] for b in keep]
        self.blocked = [self.blocked[b] for b in keep]


def _first_fit_decreasing(instance: BinPackingInstance) -> _Bins:
    """Largest item first, into the first bin that has room and no conflict."""
    bins = _Bins(instance)
    order = np.argsort(-instance.sizes, kind="stable")
    for item in order:
        item = int(item)
        for b in range(len(bins.items)):
            if bins.fits(item, b):
                bins.place(item, b)
                break
        else:
            bins.place(item, bins.open_bin())
    return bins


def _eliminate_emptiest(instance: BinPackingInstance, bins: _Bins) -> bool:
    """Try to empty the least-full bin by rehoming its items into the others.

    All-or-nothing: if even one item has nowhere to go, every move is undone, because a
    half-emptied bin is strictly worse than the one it came from.
    """
    if len(bins.items) < 2:
        return False
    target = min(range(len(bins.items)), key=lambda b: bins.load[b])
    members = list(bins.items[target])
    moved: list[tuple[int, int]] = []
    for item in sorted(members, key=lambda i: -int(instance.sizes[i])):
        bins.remove(item, target)
        for b in range(len(bins.items)):
            if b != target and bins.fits(item, b):
                bins.place(item, b)
                moved.append((item, b))
                break
        else:
            bins.place(item, target)
            for done_item, done_bin in moved:
                bins.remove(done_item, done_bin)
                bins.place(done_item, target)
            return False
    bins.drop_empty()
    return True


def _to_assignment(instance: BinPackingInstance, bins: _Bins) -> np.ndarray:
    assignment = np.zeros(instance.n, dtype=np.int64)
    for b, members in enumerate(bins.items):
        for item in members:
            assignment[item] = b
    return assignment


#: Caps on the reference solver's completion search: how many partners it will try as
#: the second member of a bin, and how many fill steps one bin may take. An unbounded
#: reference solver is how an audit run hangs.
STRONGER_PARTNER_CANDIDATES = 14
STRONGER_MAX_FILL_STEPS = 6


def _exact_pair(
    instance: BinPackingInstance,
    candidates: list[int],
    need: int,
    blocked: np.ndarray,
) -> tuple[int, int] | None:
    """Two candidate items whose sizes add to exactly `need` and that may share a bin."""
    sizes = instance.sizes
    by_size: dict[int, list[int]] = {}
    for item in candidates:
        by_size.setdefault(int(sizes[item]), []).append(item)
    for item in candidates:
        partner_size = need - int(sizes[item])
        for partner in by_size.get(partner_size, ()):  # noqa: B007
            if partner == item or blocked[partner]:
                continue
            if not instance.conflicts[item, partner]:
                return item, partner
    return None


def stronger_solver(instance: BinPackingInstance) -> np.ndarray:
    """Best-fill construction with exact-completion lookahead, then bin elimination.

    Not shipped to miners. The baseline's weakness is not its search budget, it is its
    *construction rule*: first-fit-decreasing places each item into the first bin with
    room, which on a Falkenauer instance means pairing each large item with the largest
    partner that fits and stranding the third. No amount of extra first-fit finds the
    exact triples, because first-fit never asks the question.

    This solver asks it. For each new bin it takes the largest unplaced item and then
    looks for a *combination* that closes the bin exactly: first a pair summing to the
    remaining space, and failing that a partner plus a pair, which is what the
    quadruplet family needs. Only when no exact completion exists does it fall back to
    putting in the largest thing that fits.

    Work is capped by STRONGER_PARTNER_CANDIDATES, STRONGER_MAX_FILL_STEPS and the
    elimination passes below.
    """
    sizes = instance.sizes
    capacity = instance.capacity
    bins = _Bins(instance)

    remaining = sorted(range(instance.n), key=lambda i: (-int(sizes[i]), i))
    placed = np.zeros(instance.n, dtype=bool)

    while remaining:
        first = remaining[0]
        b = bins.open_bin()
        bins.place(first, b)
        placed[first] = True
        remaining.pop(0)

        for _ in range(STRONGER_MAX_FILL_STEPS):
            need = capacity - bins.load[b]
            blocked = bins.blocked[b]
            candidates = [i for i in remaining if int(sizes[i]) <= need and not blocked[i]]
            if not candidates:
                break

            # Closing the bin exactly with two items: the triplet family's answer.
            pair = _exact_pair(instance, candidates, need, blocked)
            if pair is not None:
                for item in pair:
                    bins.place(item, b)
                    placed[item] = True
                remaining = [i for i in remaining if not placed[i]]
                break

            # Otherwise a partner plus an exact pair: the deeper fillings the exclusion forces.
            # Only the largest few partners are tried, because an exact completion built
            # on a small partner leaves the large items to strand each other later.
            found = None
            for partner in candidates[:STRONGER_PARTNER_CANDIDATES]:
                rest_need = need - int(sizes[partner])
                rest = [
                    i
                    for i in candidates
                    if i != partner
                    and int(sizes[i]) <= rest_need
                    and not instance.conflicts[partner, i]
                ]
                tail = _exact_pair(instance, rest, rest_need, blocked | instance.conflicts[partner])
                if tail is not None:
                    found = (partner, *tail)
                    break
            if found is not None:
                for item in found:
                    bins.place(item, b)
                    placed[item] = True
                remaining = [i for i in remaining if not placed[i]]
                break

            # No exact completion reachable: take the largest item that fits and go again.
            take = candidates[0]
            bins.place(take, b)
            placed[take] = True
            remaining.remove(take)

    # Polish. The construction can still leave a near-empty tail bin, and the baseline's
    # own elimination move is the cheapest way to absorb it.
    for _ in range(STRONGER_MAX_ROUNDS):
        if len(bins.items) < 2 or not _eliminate_emptiest(instance, bins):
            break
    bins.drop_empty()
    return _to_assignment(instance, bins)
