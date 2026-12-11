"""Graph colouring — assign a colour to every vertex so no edge is monochromatic,
using as few colours as possible.

Minimum graph colouring is the textbook NP-hard problem and the one with the longest
record of serious heuristic work behind it. The reason it is still interesting as a
competition is the gap between what a good greedy finds and what exists: DSATUR, the
strongest classical constructive heuristic, is routinely 15-30% above the chromatic
number on instances whose chromatic number is known by construction. Closing that gap
needs search, not a better ordering rule.

Lower is better here, so `higher_is_better = False` and the kit's scoring flips the
sign for us.

Provenance: classic minimum graph colouring. The three tracks follow the instance
families used by the Second DIMACS Implementation Challenge (Johnson & Trick, 1993)
and distributed with its benchmark set:

* uniform random graphs in the style of `DSJC*` (Johnson, Aragon, McGeoch & Schevon),
* "flat" graphs with a planted equal-sized k-colouring, in the style of `flat*`
  (Culberson's flat graph generator),
* Leighton-style graphs built by embedding cliques over a planted k-colouring, in the
  style of `le450_*` (Leighton, 1979).

The generators here are our own reimplementations of those schemes, not copies of the
DIMACS files or of Culberson's degree-equalising generator: the problem and the family
shapes are theirs, the instances are ours. No DIMACS instance is redistributed.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from ..openkit import Challenge, Track, Verdict
from ..openkit.rng import derive, generator


@dataclass(frozen=True)
class ColouringInstance:
    """An undirected simple graph, plus the planted colour count where one exists."""

    n: int
    edges: np.ndarray  # (m, 2) int64, u < v, lexicographically sorted
    neighbours: tuple  # per-vertex int64 arrays, for the O(n) DSATUR inner loop
    family: str
    planted_k: int  # 0 when the family plants no colouring

    @property
    def m(self) -> int:
        return int(self.edges.shape[0])


def _neighbour_lists(n: int, edges: np.ndarray) -> tuple:
    """Adjacency lists as a tuple of sorted int64 arrays.

    Built from the edge array with a counting sort rather than a dict of sets, so the
    result is a pure function of `edges` with no dependence on hash or set ordering.
    """
    if edges.size == 0:
        return tuple(np.empty(0, dtype=np.int64) for _ in range(n))
    both = np.concatenate([edges, edges[:, ::-1]], axis=0)
    order = np.lexsort((both[:, 1], both[:, 0]))
    both = both[order]
    counts = np.bincount(both[:, 0], minlength=n)
    bounds = np.concatenate([[0], np.cumsum(counts)])
    tail = both[:, 1]
    return tuple(tail[bounds[v] : bounds[v + 1]].copy() for v in range(n))


def _dedup_edges(pairs: np.ndarray) -> np.ndarray:
    """Normalise a pile of vertex pairs into sorted unique u<v edges."""
    if pairs.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    pairs = pairs.astype(np.int64)
    lo = np.minimum(pairs[:, 0], pairs[:, 1])
    hi = np.maximum(pairs[:, 0], pairs[:, 1])
    keep = lo != hi
    lo, hi = lo[keep], hi[keep]
    if lo.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    packed = np.unique(lo * (1 << 32) + hi)
    return np.stack([packed >> 32, packed & 0xFFFFFFFF], axis=1).astype(np.int64)


class GraphColouring(Challenge):
    name = "graph_coloring"
    summary = "Minimum graph colouring"
    provenance = (
        "Classic minimum graph colouring. Track families follow the Second DIMACS "
        "Implementation Challenge benchmark set (Johnson & Trick, 1993): uniform random "
        "DSJC-style graphs, Culberson-style flat graphs with a planted equal-sized "
        "colouring, and Leighton-style graphs (Leighton, 1979) built from embedded "
        "cliques. Generators are our own reimplementations of those schemes, not a "
        "faithful reproduction of Culberson's degree-equalising generator, and no DIMACS "
        "instance file is redistributed."
    )
    higher_is_better = False

    @property
    def tracks(self) -> list[Track]:
        return [
            Track(
                name="flat-250-k10",
                params={"family": "flat", "n": 250, "k": 10, "density": 0.35},
                description=(
                    "250 vertices with a planted equal-sized 10-colouring and no other "
                    "structure. A proper 10-colouring exists; greedy orderings reliably "
                    "miss it. The entry tier."
                ),
            ),
            Track(
                name="gnp-300-p50",
                params={"family": "gnp", "n": 300, "p": 0.5},
                description=(
                    "Uniform random graph, 300 vertices, edge probability 0.5, no planted "
                    "colouring to find. DSJC-style: nothing to exploit but search quality."
                ),
            ),
            Track(
                name="leighton-450-k15",
                params={"family": "leighton", "n": 450, "k": 15, "cliques": 900, "max_clique": 15},
                description=(
                    "450 vertices, a planted 15-colouring hidden under 900 embedded "
                    "cliques of mixed size. Locally dense, globally sparse — the hard tier."
                ),
            ),
        ]

    def generate_instance(self, seed: bytes, track: Track) -> ColouringInstance:
        family = str(track.params["family"])
        n = int(track.params["n"])
        if family == "gnp":
            edges = self._gnp_edges(seed, n, float(track.params["p"]))
            planted = 0
        elif family == "flat":
            edges = self._flat_edges(seed, n, int(track.params["k"]), float(track.params["density"]))
            planted = int(track.params["k"])
        elif family == "leighton":
            edges = self._leighton_edges(
                seed,
                n,
                int(track.params["k"]),
                int(track.params["cliques"]),
                int(track.params["max_clique"]),
            )
            planted = int(track.params["k"])
        else:  # pragma: no cover - guarded by the track table above
            raise ValueError(f"unknown family {family!r}")

        return ColouringInstance(
            n=n,
            edges=edges,
            neighbours=_neighbour_lists(n, edges),
            family=family,
            planted_k=planted,
        )

    # -- generators ----------------------------------------------------------------

    @staticmethod
    def _gnp_edges(seed: bytes, n: int, p: float) -> np.ndarray:
        rng = generator(derive(seed, "gnp"))
        draws = rng.random((n, n))
        mask = np.triu(draws < p, k=1)
        u, v = np.nonzero(mask)
        return np.stack([u, v], axis=1).astype(np.int64)

    @staticmethod
    def _flat_edges(seed: bytes, n: int, k: int, density: float) -> np.ndarray:
        """Planted equal-sized k-colouring; edges only between colour classes."""
        rng = generator(derive(seed, "flat-classes"))
        classes = np.repeat(np.arange(k, dtype=np.int64), int(np.ceil(n / k)))[:n]
        rng.shuffle(classes)

        e_rng = generator(derive(seed, "flat-edges"))
        draws = e_rng.random((n, n))
        allowed = classes[:, None] != classes[None, :]
        mask = np.triu((draws < density) & allowed, k=1)
        u, v = np.nonzero(mask)
        return np.stack([u, v], axis=1).astype(np.int64)

    @staticmethod
    def _leighton_edges(seed: bytes, n: int, k: int, cliques: int, max_clique: int) -> np.ndarray:
        """Planted k-colouring with cliques of mixed size embedded across the classes.

        Leighton's construction gives a graph whose chromatic number is exactly the
        size of the largest embedded clique, which is why the family is used as a
        benchmark with known answers. Each clique takes at most one vertex per colour
        class, so the planted colouring survives.
        """
        rng = generator(derive(seed, "leighton-classes"))
        classes = np.repeat(np.arange(k, dtype=np.int64), int(np.ceil(n / k)))[:n]
        rng.shuffle(classes)
        by_class = [np.flatnonzero(classes == c) for c in range(k)]

        c_rng = generator(derive(seed, "leighton-cliques"))
        # Sizes skewed small, with the maximum guaranteed to appear so the chromatic
        # number is pinned at k rather than merely bounded by it.
        sizes = c_rng.integers(3, max_clique + 1, size=cliques)
        sizes[0] = max_clique
        pairs: list[np.ndarray] = []
        for size in sizes:
            size = int(min(size, k))
            chosen_classes = c_rng.choice(k, size=size, replace=False)
            members = np.array(
                [int(c_rng.choice(by_class[int(c)])) for c in chosen_classes], dtype=np.int64
            )
            a, b = np.triu_indices(size, k=1)
            pairs.append(np.stack([members[a], members[b]], axis=1))
        return _dedup_edges(np.concatenate(pairs, axis=0))

    # -- contract ------------------------------------------------------------------

    def verify(self, instance: ColouringInstance, solution) -> Verdict:
        """Accept a length-n vector of non-negative integer colour labels.

        Labels need not be contiguous or start at zero — only the count of distinct
        labels is scored — but every edge must be bichromatic. Any improper colouring
        is infeasible, not merely bad.
        """
        try:
            colours = self._as_colouring(instance, solution)
        except ValueError as exc:
            return Verdict.reject(str(exc))

        if instance.m:
            u = instance.edges[:, 0]
            v = instance.edges[:, 1]
            clash = np.flatnonzero(colours[u] == colours[v])
            if clash.size:
                first = int(clash[0])
                return Verdict.reject(
                    f"improper colouring: {clash.size} monochromatic edge(s), e.g. "
                    f"({int(u[first])}, {int(v[first])}) both colour {int(colours[u[first]])}"
                )
        return Verdict.ok()

    def score(self, instance: ColouringInstance, solution) -> float:
        colours = self._as_colouring(instance, solution)
        return float(np.unique(colours).size)

    def baseline(self, instance: ColouringInstance) -> np.ndarray:
        """DSATUR (Brelaz, 1979) — the standard constructive heuristic.

        Not a straw man: DSATUR beats random-order and largest-first greedy on every
        family here, and on the uniform random track it is within a few colours of what
        published metaheuristics reach. The headroom a miner is being paid for is the
        search that DSATUR, being a single pass, cannot do.
        """
        n = instance.n
        neighbours = instance.neighbours
        degree = np.array([nb.size for nb in neighbours], dtype=np.int64)

        # used[v, c] is True when a neighbour of v already holds colour c. At most n
        # colours can ever be needed, so the matrix is sized once and never grows.
        used = np.zeros((n, n), dtype=bool)
        saturation = np.zeros(n, dtype=np.int64)
        colours = np.full(n, -1, dtype=np.int64)
        uncoloured = np.ones(n, dtype=bool)

        for _ in range(n):
            candidates = np.flatnonzero(uncoloured)
            sat = saturation[candidates]
            best = candidates[sat == sat.max()]
            # argmax takes the first maximum, so ties break on the lowest index and the
            # whole procedure is a pure function of the graph.
            v = int(best[degree[best].argmax()])

            colour = int(np.argmin(used[v]))
            colours[v] = colour
            uncoloured[v] = False

            nb = neighbours[v]
            if nb.size:
                fresh = nb[~used[nb, colour]]
                used[fresh, colour] = True
                saturation[fresh] += 1

        return colours

    def describe_instance(self, instance: ColouringInstance) -> dict:
        return {
            "n": instance.n,
            "edges": instance.m,
            "family": instance.family,
            "planted_k": instance.planted_k,
        }

    @staticmethod
    def _as_colouring(instance: ColouringInstance, solution) -> np.ndarray:
        """Normalise a submission into a length-n int64 array of colour labels."""
        if solution is None:
            raise ValueError("solution is None")
        if isinstance(solution, (str, bytes, int, float, bool)):
            raise ValueError(f"solution must be a sequence, got {type(solution).__name__}")

        try:
            array = np.asarray(solution)
        except Exception as exc:  # noqa: BLE001 - ragged or exotic input
            raise ValueError(f"solution is not array-like: {type(exc).__name__}") from exc

        if array.ndim != 1:
            raise ValueError(f"solution must be 1-D of length {instance.n}, got shape {array.shape}")
        if array.shape[0] != instance.n:
            raise ValueError(f"solution must have {instance.n} entries, got {array.shape[0]}")
        if not np.issubdtype(array.dtype, np.number) or np.issubdtype(array.dtype, np.complexfloating):
            raise ValueError(f"solution must be real numeric, got dtype {array.dtype}")
        if not np.all(np.isfinite(array)):
            raise ValueError("solution contains NaN or infinity")
        if not np.all(array == np.floor(array)):
            raise ValueError("colour labels must be integers")
        colours = array.astype(np.int64)
        if colours.min() < 0:
            raise ValueError("colour labels must be non-negative")
        return colours


def _conflict_counts(n: int, k: int, edges: np.ndarray, colours: np.ndarray) -> np.ndarray:
    """gamma[v, c] = number of neighbours of v currently holding colour c."""
    gamma = np.zeros((n, k), dtype=np.int64)
    if edges.size:
        u, v = edges[:, 0], edges[:, 1]
        np.add.at(gamma, (u, colours[v]), 1)
        np.add.at(gamma, (v, colours[u]), 1)
    return gamma


def _tabucol(
    instance: ColouringInstance,
    k: int,
    start: np.ndarray,
    rng: np.random.Generator,
    max_iterations: int,
) -> np.ndarray | None:
    """TabuCol (Hertz & de Werra, 1987): search for a conflict-free k-colouring.

    Returns the colouring if one is found inside the iteration cap, else None. The cap
    is an explicit argument rather than a wall-clock check so the audit's runtime is a
    function of the inputs and nothing else.
    """
    n = instance.n
    edges = instance.edges
    neighbours = instance.neighbours
    colours = np.clip(start, 0, k - 1).astype(np.int64)

    gamma = _conflict_counts(n, k, edges, colours)
    rows = np.arange(n)
    conflicts = int(gamma[rows, colours].sum()) // 2
    tabu = np.zeros((n, k), dtype=np.int64)

    best = conflicts
    for it in range(1, max_iterations + 1):
        if conflicts == 0:
            return colours
        clashing = np.flatnonzero(gamma[rows, colours] > 0)
        if clashing.size == 0:
            return colours

        current = gamma[clashing, colours[clashing]][:, None]
        delta = gamma[clashing] - current
        # Staying put is not a move.
        delta[np.arange(clashing.size), colours[clashing]] = 1 << 20

        banned = tabu[clashing] > it
        # Aspiration: a tabu move is allowed when it would beat the best seen so far.
        aspirate = (conflicts + delta) < best
        blocked = banned & ~aspirate
        scored = np.where(blocked, 1 << 20, delta)

        floor = scored.min()
        if floor >= (1 << 20):
            # Everything is tabu; age the list rather than stalling.
            tabu[clashing] = 0
            continue
        choices = np.flatnonzero(scored.ravel() == floor)
        pick = int(choices[rng.integers(choices.size)])
        row, new_colour = divmod(pick, k)
        v = int(clashing[row])
        old_colour = int(colours[v])

        nb = neighbours[v]
        if nb.size:
            np.add.at(gamma, (nb, old_colour), -1)
            np.add.at(gamma, (nb, new_colour), 1)
        colours[v] = new_colour
        conflicts += int(floor)
        best = min(best, conflicts)

        tenure = int(10 + 0.6 * conflicts) + int(rng.integers(0, 10))
        tabu[v, old_colour] = it + tenure

    return colours if conflicts == 0 else None


def stronger_solver(instance: ColouringInstance) -> np.ndarray:
    """DSATUR, then TabuCol driven down one colour at a time.

    Not shipped to miners. It is the competition's evidence that the baseline has room
    above it: on every track the planted or achievable colour count sits well below what
    a single constructive pass finds, and this demonstrates the gap is reachable inside
    a sane budget. Iteration caps are explicit because the audit runs this over five
    instances.
    """
    challenge = GraphColouring()
    best = challenge.baseline(instance)
    best_k = int(np.unique(best).size)

    # Seeded from the instance itself: the same graph always gets the same search, so
    # nothing here can make a score depend on when it was computed.
    digest = hashlib.blake2b(
        instance.edges.tobytes() + str(instance.n).encode(), digest_size=32
    ).digest()
    rng = generator(digest)

    # Relabel to contiguous colours so k can be stepped down meaningfully.
    _, compact = np.unique(best, return_inverse=True)
    current = compact.astype(np.int64)

    budget = 24_000  # total tabu iterations across every k attempted
    k = best_k - 1
    while k >= 1 and budget > 0:
        attempt = min(6_000, budget)
        start = np.where(current >= k, rng.integers(0, k, size=instance.n), current)
        found = _tabucol(instance, k, start, rng, attempt)
        budget -= attempt
        if found is None:
            break
        best, best_k, current = found.copy(), k, found.copy()
        k -= 1

    return best
