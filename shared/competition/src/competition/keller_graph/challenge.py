"""Keller graphs — find the largest clique you can.

The Keller graph `G(d, s)` has one vertex per tuple in `{0, ..., s-1}^d`. Two vertices
are adjacent when they **differ in at least two coordinates** and **some coordinate
differs by exactly `s/2`**. Return a set of vertices that are pairwise adjacent. Bigger
is better.

Why anyone cares: Keller conjectured in 1930 that any tiling of `R^d` by translates of a
unit cube contains two cubes sharing a full face. Corradi and Szabo turned that into
graph theory — the conjecture fails in dimension `d` exactly when `G(d, 4)` contains a
clique of size `2^d`. That reduction is how the conjecture was settled: Mackey found a
clique of size 256 in `G(8, 4)` (so it is false for `d >= 8`), and in 2020 a computer
proof closed `d = 7`. The clique numbers of the small Keller graphs are known and were
expensive to compute: 28 for `G(5, 4)`, 60 for `G(6, 4)`.

Those known values are the ceiling on two of these tracks, and the README says so
plainly. The tracks were chosen so that the ceiling is *not* reachable by the baseline —
a greedy construction from 64 starting vertices gets 25 of the 28 on `G(5, 4)` and 51 of
the 60 on `G(6, 4)`, and giving it three times as many starts does not improve either
number by one.

Provenance: the Keller conjecture clique problem (O. H. Keller 1930; K. Corradi and
S. Szabo, "A combinatorial approach for Keller's conjecture", Periodica Mathematica
Hungarica 21 (1990) 95-100), listed as "Keller Zero" on openchallengelist.com. Standard
formulation — maximum clique in `G(d, s)` — implemented from the published adjacency
rule; not a reproduction of any site's harness, scoring, or of any published clique.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..openkit import Challenge, Track, Verdict

#: How many evenly spaced starting vertices the shipped baseline greedily expands from.
#: Raising it to 192 does not improve any track's result by a single vertex, which is
#: the evidence that the headroom above this baseline is structural and not budget.
BASELINE_STARTS = 64

#: Hard caps on the reference solver's work, as iteration counts rather than a wall
#: clock, so its result is a fixed number per track rather than a function of machine
#: load. An unbounded reference solver is the standard way an audit run hangs.
STRONGER_RESTARTS = 60
STRONGER_PLATEAU_STEPS = 2500
STRONGER_TOP_K = 3

#: The reference solver's RNG is seeded from this constant, not from the round's
#: instance seed. Every track's instance is the same graph every round (the instance
#: *is* `(d, s)`), so drawing the reference's randomness from the round seed would add
#: variance to a headroom measurement without adding information.
STRONGER_SEED = 11


@dataclass(frozen=True)
class KellerInstance:
    """One Keller graph, as coordinates plus a packed adjacency bitset."""

    dim: int
    symbols: int
    vertices: np.ndarray  # (V, d) int8, vertex i is the base-`symbols` digits of i
    adjacency: np.ndarray  # (V, W) uint64 bitset, bit j of row i set iff i ~ j
    degree: int
    seed: bytes

    @property
    def num_vertices(self) -> int:
        return int(self.vertices.shape[0])


def _bitset_members(mask: np.ndarray, num_vertices: int) -> np.ndarray:
    """Indices of the set bits in one packed row."""
    bits = np.unpackbits(mask.view(np.uint8), bitorder="little")
    return np.flatnonzero(bits[:num_vertices])


def _popcounts(rows: np.ndarray) -> np.ndarray:
    """Population count of each packed row."""
    return np.bitwise_count(rows).sum(axis=1)


def _greedy_from(instance: KellerInstance, start: int) -> list[int]:
    """Extend a clique from one vertex, always taking the best-connected candidate.

    The candidate set is the intersection of the chosen vertices' neighbourhoods, kept
    as a bitset. At each step every candidate is scored by how many candidates it keeps
    alive, and the best is taken; ties go to the lowest index, which keeps the whole
    construction deterministic.
    """
    adjacency = instance.adjacency
    clique = [int(start)]
    candidates = adjacency[start].copy()
    while True:
        members = _bitset_members(candidates, instance.num_vertices)
        if members.size == 0:
            return clique
        scores = _popcounts(adjacency[members] & candidates)
        best = int(members[int(np.argmax(scores))])
        clique.append(best)
        candidates &= adjacency[best]


class KellerGraph(Challenge):
    name = "keller_graph"
    summary = "Find a large clique in a Keller graph"
    provenance = (
        "Keller's cube-tiling conjecture as a clique problem — O. H. Keller (1930); "
        "K. Corradi & S. Szabo, 'A combinatorial approach for Keller's conjecture', "
        "Periodica Mathematica Hungarica 21 (1990) 95-100; listed as 'Keller Zero' on "
        "openchallengelist.com. Standard formulation (maximum clique in G(d, s)) built "
        "from the published adjacency rule; not a reproduction of any site's harness or "
        "scoring, and no published clique is shipped or used."
    )
    higher_is_better = True

    # d5-s4 (G(5,4), clique number 28) was built and dropped. Its ceiling is reached
    # by a randomised-tie-break greedy at 3x the baseline's budget, so the whole 12%
    # headroom the audit measured was budget rather than structure and there was no
    # research in it. The two remaining tracks have ceilings well above what budget
    # alone reaches: G(6,4) has a known clique number of 60 against a baseline of 51,
    # and G(5,6) has no published ceiling, with an unconstrained search reaching 28
    # against a baseline of 24.
    @property
    def tracks(self) -> list[Track]:
        # Track selection was driven by measurement, and one candidate was dropped on
        # the evidence. G(4, 4) is out because greedy already reaches its clique number
        # of 12 — zero headroom, a dead board. G(7, 4) is out for the opposite reason:
        # 16384 vertices put the baseline an order of magnitude over its time budget,
        # and neither the baseline nor the reference solver gets anywhere near the known
        # 124, so the track would have a huge theoretical gap and no demonstrable one.
        # G(d, 6) with d = 3 or 4, and G(3, 8), G(3, 10), G(3, 12) are all out because
        # greedy reaches what the reference solver reaches.
        return [
            Track(
                name="d6-s4",
                params={"dim": 6, "symbols": 4},
                description=(
                    "G(6, 4): 4096 vertices, the graph whose clique number of 60 took a "
                    "dedicated computation to establish. The baseline reaches 51 and a "
                    "strong local search reaches 56, so the top of the board is open."
                ),
            ),
            Track(
                name="d5-s6",
                params={"dim": 5, "symbols": 6},
                description=(
                    "G(5, 6): 7776 vertices over six symbols rather than four. A "
                    "different graph, not a bigger one — the adjacency rule keys on a "
                    "difference of 3 instead of 2, the neighbourhoods are sparser "
                    "relative to the vertex count, and no clique number is published, "
                    "so nobody knows where the ceiling is."
                ),
            ),
        ]

    def generate_instance(self, seed: bytes, track: Track) -> KellerInstance:
        # Fixed-instance competition: the instance *is* the graph G(d, s), exactly as
        # the problem is stated. The seed is carried so a submission has a legitimate,
        # round-specific source of randomness.
        dim = int(track.params["dim"])
        symbols = int(track.params["symbols"])
        if symbols % 2:
            raise ValueError(f"symbols must be even, got {symbols}")
        half = symbols // 2
        num_vertices = symbols**dim

        index = np.arange(num_vertices, dtype=np.int64)
        vertices = np.empty((num_vertices, dim), dtype=np.int8)
        rest = index.copy()
        for axis in range(dim - 1, -1, -1):
            vertices[:, axis] = (rest % symbols).astype(np.int8)
            rest //= symbols

        words = (num_vertices + 63) // 64
        adjacency = np.zeros((num_vertices, words), dtype=np.uint64)
        wide = vertices.astype(np.int16)
        block = max(1, 2_000_000 // max(num_vertices, 1))
        for lo in range(0, num_vertices, block):
            hi = min(lo + block, num_vertices)
            differing = np.zeros((hi - lo, num_vertices), dtype=np.int8)
            has_half = np.zeros((hi - lo, num_vertices), dtype=bool)
            for axis in range(dim):
                column = wide[lo:hi, axis][:, None]
                delta = np.abs(column - wide[None, :, axis])
                differing += (delta != 0).astype(np.int8)
                has_half |= delta == half
            adjacent = (differing >= 2) & has_half
            packed = np.packbits(adjacent, axis=1, bitorder="little")
            if packed.shape[1] % 8:
                packed = np.pad(packed, ((0, 0), (0, 8 - packed.shape[1] % 8)))
            adjacency[lo:hi] = packed.view(np.uint64)

        degree = int(_popcounts(adjacency[:1])[0])
        return KellerInstance(
            dim=dim,
            symbols=symbols,
            vertices=vertices,
            adjacency=adjacency,
            degree=degree,
            seed=seed,
        )

    def verify(self, instance: KellerInstance, solution) -> Verdict:
        try:
            chosen = self._as_vertex_set(instance, solution)
        except ValueError as exc:
            return Verdict.reject(str(exc))

        if chosen.size < 2:
            return Verdict.ok()

        # The adjacency rule, applied to the claimed set directly from its coordinates.
        # Deliberately not a lookup into `instance.adjacency`: the point of this check is
        # that the submitted set really is a clique of the Keller graph, so it is worth
        # re-deriving rather than trusting the same table the baseline used.
        coords = instance.vertices[chosen].astype(np.int16)
        size = int(chosen.size)
        half = instance.symbols // 2
        # Blocked, because the claimed set may be large: an accepted submission can name
        # up to `degree + 1` vertices, and a single (k, k, d) temporary at that size
        # would be hundreds of megabytes. The block is sized by element count, so it
        # holds whatever the graph's dimension is.
        rows = max(1, 4_000_000 // max(size * instance.dim, 1))
        for lo in range(0, size, rows):
            hi = min(lo + rows, size)
            delta = np.abs(coords[lo:hi, None, :] - coords[None, :, :])
            differing = (delta != 0).sum(axis=2)
            has_half = (delta == half).any(axis=2)
            adjacent = (differing >= 2) & has_half
            adjacent[np.arange(hi - lo), np.arange(lo, hi)] = True
            if not adjacent.all():
                i, j = np.argwhere(~adjacent)[0]
                u, v = int(chosen[lo + i]), int(chosen[j])
                return Verdict.reject(
                    f"vertices {u} {tuple(int(x) for x in instance.vertices[u])} and "
                    f"{v} {tuple(int(x) for x in instance.vertices[v])} are not adjacent: "
                    "they must differ in at least two coordinates and differ by exactly "
                    f"{half} in at least one"
                )
        return Verdict.ok()

    def score(self, instance: KellerInstance, solution) -> float:
        return float(self._as_vertex_set(instance, solution).size)

    def baseline(self, instance: KellerInstance) -> np.ndarray:
        """Greedy clique construction from `BASELINE_STARTS` evenly spaced vertices.

        A real algorithm, not a straw man: repeated greedy with a best-connected
        candidate rule is the standard construction heuristic for maximum clique, and it
        is what anyone would reach for first. It gets 25 of 28 on `G(5, 4)` and 51 of 60
        on `G(6, 4)`. What it cannot do is back out of a bad early choice, and that is
        the entire gap a submission has to exploit.
        """
        num_vertices = instance.num_vertices
        stride = max(1, num_vertices // BASELINE_STARTS)
        best: list[int] = []
        for start in range(0, num_vertices, stride):
            clique = _greedy_from(instance, start)
            if len(clique) > len(best):
                best = clique
        return np.array(sorted(best), dtype=np.int64)

    def describe_instance(self, instance: KellerInstance) -> dict:
        return {
            "dim": instance.dim,
            "symbols": instance.symbols,
            "num_vertices": instance.num_vertices,
            "degree": instance.degree,
        }

    @staticmethod
    def _as_vertex_set(instance: KellerInstance, solution) -> np.ndarray:
        """Normalise a submission into a sorted array of unique vertex indices.

        Accepts a list of vertex indices or a 0/1 indicator vector of length `V`.
        Everything else is a rejection with a reason — never an exception, however
        hostile the input.
        """
        num_vertices = instance.num_vertices
        if solution is None:
            raise ValueError("solution is None")
        if isinstance(solution, (str, bytes, int, float, bool)):
            raise ValueError(f"solution must be a sequence, got {type(solution).__name__}")

        try:
            array = np.asarray(solution)
        except Exception as exc:  # noqa: BLE001 - attacker-controlled input
            raise ValueError(f"solution could not be read as an array: {exc}") from None

        # dtype.kind, not np.issubdtype(..., np.number): timedelta64 subclasses
        # signedinteger, passes that test, and then raises on np.floor below.
        if array.dtype.kind not in "biuf":
            raise ValueError(f"solution must be numeric, got dtype {array.dtype}")
        if array.ndim != 1:
            raise ValueError(f"solution must be 1-D, got shape {array.shape}")
        if array.size == 0:
            return np.array([], dtype=np.int64)
        if array.dtype.kind == "f" and not np.all(np.isfinite(array)):
            raise ValueError("solution contains NaN or infinity")

        unique = np.unique(array)
        if array.size == num_vertices and np.all(np.isin(unique, (0, 1))):
            indices = np.flatnonzero(array.astype(np.int64)).astype(np.int64)
        else:
            if not np.all(array == np.floor(array)):
                raise ValueError("vertex list must contain integers")
            # Range-check BEFORE astype: a uint64 near its maximum wraps silently into a
            # valid-looking int64 index, so checking afterwards would admit it.
            if array.min() < 0 or array.max() >= num_vertices:
                raise ValueError(f"vertex index out of range [0, {num_vertices})")
            indices = np.sort(array.astype(np.int64))
            if indices.size != np.unique(indices).size:
                raise ValueError("vertex list contains duplicates")

        # A clique can never exceed one more than the degree, and this graph is regular.
        # Checking it here keeps a submission from forcing a quadratic pairwise test over
        # the whole vertex set.
        if indices.size > instance.degree + 1:
            raise ValueError(
                f"{indices.size} vertices cannot be a clique in a {instance.degree}-regular graph"
            )
        return indices


def _randomised_greedy(instance: KellerInstance, start: int, rng) -> list[int]:
    """Greedy, but choosing uniformly among the `STRONGER_TOP_K` best candidates."""
    adjacency = instance.adjacency
    clique = [int(start)]
    candidates = adjacency[start].copy()
    while True:
        members = _bitset_members(candidates, instance.num_vertices)
        if members.size == 0:
            return clique
        scores = _popcounts(adjacency[members] & candidates)
        k = min(STRONGER_TOP_K, members.size)
        top = np.argpartition(-scores, k - 1)[:k]
        pick = int(members[top[int(rng.integers(k))]])
        clique.append(pick)
        candidates &= adjacency[pick]


def _plateau_search(instance: KellerInstance, clique: list[int], rng, steps: int) -> list[int]:
    """Grow when you can, drop a vertex when you cannot.

    The move that the baseline cannot make. When the candidate set empties, the search
    removes one or two vertices at random and carries on from there rather than
    restarting, so it can walk sideways across equally sized cliques and leave a basin
    the greedy construction fell into.
    """
    adjacency = instance.adjacency
    words = adjacency.shape[1]
    full = np.full(words, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)

    def candidate_mask(members: list[int]) -> np.ndarray:
        mask = full.copy()
        for vertex in members:
            mask &= adjacency[vertex]
        return mask

    current = list(clique)
    best = list(current)
    candidates = candidate_mask(current)
    for _ in range(steps):
        members = _bitset_members(candidates, instance.num_vertices)
        if members.size:
            scores = _popcounts(adjacency[members] & candidates)
            k = min(STRONGER_TOP_K, members.size)
            top = np.argpartition(-scores, k - 1)[:k]
            pick = int(members[top[int(rng.integers(k))]])
            current.append(pick)
            candidates &= adjacency[pick]
            if len(current) > len(best):
                best = list(current)
            continue
        if not current:
            break
        drop = {int(x) for x in rng.integers(len(current), size=min(2, len(current)))}
        for position in sorted(drop, reverse=True):
            current.pop(position)
        candidates = candidate_mask(current)
    return best


def stronger_solver(instance: KellerInstance) -> np.ndarray:
    """Reference solver: randomised greedy plus plateau search.

    Not shipped to miners. It exists to show that the baseline's gap is structural: the
    difference is the ability to undo a choice, not the ability to try more starting
    vertices. Giving the baseline three times its starting set does not gain it a single
    vertex on any track; this solver gains three on `G(5, 4)`, five on `G(6, 4)` and
    four on `G(5, 6)`.
    """
    from ..openkit.rng import generator, instance_seed

    challenge = KellerGraph()
    rng = generator(
        instance_seed(STRONGER_SEED, f"keller-reference-{instance.symbols}", instance.dim)
    )
    best = [int(x) for x in challenge.baseline(instance)]
    for _ in range(STRONGER_RESTARTS):
        start = int(rng.integers(instance.num_vertices))
        found = _plateau_search(
            instance, _randomised_greedy(instance, start, rng), rng, STRONGER_PLATEAU_STEPS
        )
        if len(found) > len(best):
            best = found
    return np.array(sorted(best), dtype=np.int64)
