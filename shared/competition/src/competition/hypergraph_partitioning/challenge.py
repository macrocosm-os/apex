"""Hypergraph partitioning — split a hypergraph into k balanced parts, cutting few nets.

A hypergraph generalises a graph: a *net* (hyperedge) connects any number of vertices,
not just two. Partitioning one into k parts of roughly equal size while minimising the
number of nets that span more than one part is the core routine behind VLSI placement,
sparse matrix decomposition and distributed query planning. It is the problem hMETIS
solves, and it is hard in a way ordinary graph partitioning is not: a net with twelve
vertices is cut the moment any one of them moves, so local moves interact at long range.

Lower is better here — the objective is the cut count.

Provenance: classic hypergraph partitioning in the multilevel tradition of Karypis &
Kumar (hMETIS, 1998/1999); featured as challenge c005 on The Innovation Game
(tig-foundation/tig-monorepo, MIT licensed). Instance generation is a planted-cluster
scheme of our own — vertices drawn into latent groups, nets drawn mostly inside a group
at a controlled locality — rather than a copy of TIG's generator, so the instances are
ours while the problem and the cut-net objective are the published standard. Inspired by
TIG c005, standard connectivity-1 (cut-net) formulation, not a faithful reproduction of
TIG's scoring.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..openkit import Challenge, Track, Verdict
from ..openkit.rng import derive, generator


@dataclass(frozen=True)
class HypergraphInstance:
    """A hypergraph in CSR form, plus the balance contract.

    Nets are stored as a flat vertex array with an offset pointer, the layout every
    serious partitioner uses, because the alternative — a list of lists — makes the
    inner loop of any refinement pass allocate.
    """

    num_vertices: int
    net_ptr: np.ndarray  # (m+1,) int64, offsets into net_vertices
    net_vertices: np.ndarray  # (nnz,) int64
    vertex_ptr: np.ndarray  # (n+1,) int64, offsets into vertex_nets
    vertex_nets: np.ndarray  # (nnz,) int64, the transpose incidence
    k: int
    epsilon: float

    @property
    def num_nets(self) -> int:
        return int(self.net_ptr.shape[0] - 1)

    @property
    def max_part_size(self) -> int:
        """Largest a part may be and still satisfy the balance constraint."""
        return int(np.floor((1.0 + self.epsilon) * self.num_vertices / self.k))


class HypergraphPartitioning(Challenge):
    name = "hypergraph_partitioning"
    summary = "Partition a hypergraph into k balanced parts, minimising cut nets"
    provenance = (
        "Classic hypergraph partitioning (Karypis & Kumar, hMETIS 1998); featured as TIG "
        "challenge c005 (tig-foundation/tig-monorepo, MIT). Planted-cluster instance "
        "generation is ours; cut-net objective and balance constraint are the standard "
        "formulation, not a faithful reproduction of TIG's scoring."
    )
    higher_is_better = False

    @property
    def tracks(self) -> list[Track]:
        return [
            Track(
                name="bisect-clustered",
                params={
                    "n": 600,
                    "k": 2,
                    "nets_per_vertex": 3.0,
                    "net_size_max": 8,
                    "locality": 0.85,
                    "epsilon": 0.05,
                    "groups": 2,
                },
                description=(
                    "600 vertices into 2 parts. Strong planted structure and a loose 5% "
                    "balance tolerance: the signal is there to be found."
                ),
            ),
            Track(
                name="k4-mixed",
                params={
                    "n": 1200,
                    "k": 4,
                    "nets_per_vertex": 3.5,
                    "net_size_max": 12,
                    "locality": 0.70,
                    "epsilon": 0.05,
                    "groups": 6,
                },
                description=(
                    "1200 vertices into 4 parts, with 6 latent groups so the natural "
                    "clustering does not line up with the part count. Larger nets."
                ),
            ),
            Track(
                name="k8-tight-balance",
                params={
                    "n": 2000,
                    "k": 8,
                    "nets_per_vertex": 4.0,
                    "net_size_max": 8,
                    "locality": 0.85,
                    "epsilon": 0.03,
                    "groups": 8,
                },
                description=(
                    "2000 vertices into 8 parts with a 3% balance tolerance. The planted "
                    "structure is strong but eight-way balance leaves almost no slack, so "
                    "most single-vertex moves are blocked and progress needs swaps. The "
                    "hard tier."
                ),
            ),
        ]

    def generate_instance(self, seed: bytes, track: Track) -> HypergraphInstance:
        n = int(track.params["n"])
        k = int(track.params["k"])
        groups = int(track.params["groups"])
        locality = float(track.params["locality"])
        net_size_max = int(track.params["net_size_max"])
        epsilon = float(track.params["epsilon"])
        num_nets = int(round(n * float(track.params["nets_per_vertex"])))

        # Separate sub-seeds per structure: changing how net sizes are drawn must not
        # also reshuffle which vertex sits in which latent group.
        g_rng = generator(derive(seed, "groups"))
        s_rng = generator(derive(seed, "net-sizes"))
        m_rng = generator(derive(seed, "net-membership"))

        group_of = g_rng.integers(0, groups, size=n, dtype=np.int64)
        members = [np.flatnonzero(group_of == g) for g in range(groups)]
        # A group that drew no vertices would make the membership draw below undefined.
        members = [arr if arr.size >= 2 else np.arange(n, dtype=np.int64) for arr in members]

        sizes = s_rng.integers(2, net_size_max + 1, size=num_nets, dtype=np.int64)
        local = m_rng.random(num_nets) < locality
        home = m_rng.integers(0, groups, size=num_nets, dtype=np.int64)

        pieces: list[np.ndarray] = []
        ptr = np.zeros(num_nets + 1, dtype=np.int64)
        for i in range(num_nets):
            pool = members[int(home[i])] if local[i] else None
            size = int(sizes[i])
            if pool is None:
                size = min(size, n)
                chosen = m_rng.choice(n, size=size, replace=False)
            else:
                size = min(size, int(pool.size))
                chosen = pool[m_rng.choice(pool.size, size=size, replace=False)]
            chosen = np.sort(chosen.astype(np.int64))
            pieces.append(chosen)
            ptr[i + 1] = ptr[i] + chosen.size

        net_vertices = np.concatenate(pieces).astype(np.int64)

        # Build the transpose incidence once, at generation time: every solver and the
        # scorer want vertex -> nets, and recomputing it per call is the single easiest
        # way to blow the time budget.
        owner = np.repeat(np.arange(num_nets, dtype=np.int64), np.diff(ptr))
        order = np.argsort(net_vertices, kind="stable")
        vertex_nets = owner[order]
        counts = np.bincount(net_vertices, minlength=n).astype(np.int64)
        vertex_ptr = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(counts, out=vertex_ptr[1:])

        return HypergraphInstance(
            num_vertices=n,
            net_ptr=ptr,
            net_vertices=net_vertices,
            vertex_ptr=vertex_ptr,
            vertex_nets=vertex_nets,
            k=k,
            epsilon=epsilon,
        )

    def verify(self, instance: HypergraphInstance, solution) -> Verdict:
        """Check the assignment is well formed *and* balanced.

        Balance is a hard constraint, not a penalty term. Without it the trivial answer
        — put every vertex in part 0 — cuts nothing and wins, which is why the check
        lives here rather than being folded into the score.
        """
        try:
            parts = _as_assignment(solution, instance.num_vertices, instance.k)
        except ValueError as exc:
            return Verdict.reject(str(exc))

        sizes = np.bincount(parts, minlength=instance.k)
        limit = instance.max_part_size
        worst = int(sizes.max())
        if worst > limit:
            heaviest = int(np.argmax(sizes))
            return Verdict.reject(
                f"part {heaviest} holds {worst} vertices, over the balance limit of {limit} "
                f"(epsilon={instance.epsilon})"
            )
        return Verdict.ok()

    def score(self, instance: HypergraphInstance, solution) -> float:
        """Number of nets spanning more than one part. Lower is better."""
        parts = _as_assignment(solution, instance.num_vertices, instance.k)
        return float(_cut_nets(instance, parts))

    def baseline(self, instance: HypergraphInstance) -> np.ndarray:
        """Breadth-first linear ordering, cut into k equal consecutive chunks.

        A genuine classic — the ordering-then-slicing partitioner that predates the
        multilevel era and is still what you reach for when you want something defensible
        in twenty lines. It finds the planted structure well enough to be a real bar:
        BFS from the highest-degree vertex keeps a net's vertices adjacent in the
        ordering, so most nets land inside one chunk. What it cannot do is repair a bad
        early decision, which is exactly where a refinement pass earns its keep.
        """
        n = instance.num_vertices
        k = instance.k
        order = _bfs_order(instance)
        parts = np.empty(n, dtype=np.int64)
        # Chunk boundaries chosen so no chunk exceeds ceil(n/k); with epsilon >= 0 this
        # always satisfies the balance constraint the verifier enforces.
        bounds = np.linspace(0, n, k + 1).astype(np.int64)
        for part in range(k):
            parts[order[bounds[part] : bounds[part + 1]]] = part
        # One boundary-refinement pass. Shipping the raw ordering would be a straw man:
        # slicing an ordering into chunks strands every vertex that happens to sit near a
        # boundary, and sweeping those once is cheap and obvious enough that any miner
        # would do it on day one. The bar should already include it.
        return _refine(instance, parts, passes=1)

    def describe_instance(self, instance: HypergraphInstance) -> dict:
        return {
            "vertices": instance.num_vertices,
            "nets": instance.num_nets,
            "pins": int(instance.net_vertices.size),
            "k": instance.k,
            "max_part_size": instance.max_part_size,
        }


# --------------------------------------------------------------------------------------
# helpers shared by the challenge and the reference solver
# --------------------------------------------------------------------------------------


def _as_assignment(solution, n: int, k: int) -> np.ndarray:
    """Normalise a submission into an (n,) int64 part-assignment vector.

    Raises `ValueError` on anything malformed. `verify` turns that into a rejection;
    nothing here is allowed to escape as an exception to the referee.
    """
    if solution is None:
        raise ValueError("solution is None")
    if isinstance(solution, (str, bytes, bytearray, int, float, bool, complex)):
        raise ValueError(f"solution must be a sequence of {n} part labels, got {type(solution).__name__}")
    if isinstance(solution, dict):
        raise ValueError("solution must be a sequence of part labels, got dict")

    try:
        array = np.asarray(solution)
    except Exception as exc:  # noqa: BLE001 - ragged input raises from numpy itself
        raise ValueError(f"solution is not array-like: {type(exc).__name__}") from exc

    if array.dtype == object:
        raise ValueError("solution has object dtype; expected numeric part labels")
    if array.ndim != 1:
        raise ValueError(f"solution must be 1-D of length {n}, got shape {array.shape}")
    if array.shape[0] != n:
        raise ValueError(f"solution must have one label per vertex: expected {n}, got {array.shape[0]}")
    # Tested on `dtype.kind`, not with `np.issubdtype(..., np.number)`. numpy's
    # `timedelta64` is a subclass of `signedinteger`, so the issubdtype test calls it a
    # number, and `np.floor` below then raises TypeError on it — a hostile submission
    # turning into what reads as a platform fault, which is the one thing `verify` must
    # never do. Bool, signed, unsigned and float are the only kinds a part label can
    # honestly have; datetime64, timedelta64, complex, void and strings are not labels.
    if array.dtype.kind not in "biuf":
        raise ValueError(f"solution must be integer or float part labels, got dtype {array.dtype}")
    if array.dtype.kind == "f":
        if not np.all(np.isfinite(array)):
            raise ValueError("solution contains NaN or infinity")
        if not np.all(array == np.floor(array)):
            raise ValueError("part labels must be integers")

    # Range-checked before the cast, not after: `astype(np.int64)` on a value outside
    # int64 wraps silently, so a uint64 label of 2**64-1 would otherwise land inside
    # [0, k) and be accepted.
    if np.any(array < 0) or np.any(array >= k):
        raise ValueError(f"part labels must lie in [0, {k})")
    return array.astype(np.int64)


def _cut_nets(instance: HypergraphInstance, parts: np.ndarray) -> int:
    """Count nets whose vertices do not all share a part.

    Vectorised over pins rather than looped over nets: at 8000 nets the Python-level
    loop costs more than the whole rest of the evaluation.
    """
    pin_part = parts[instance.net_vertices]
    owner = np.repeat(np.arange(instance.num_nets, dtype=np.int64), np.diff(instance.net_ptr))
    # A net is cut iff two consecutive pins (within the same net) disagree.
    if pin_part.size == 0:
        return 0
    same_net = owner[1:] == owner[:-1]
    disagree = pin_part[1:] != pin_part[:-1]
    cut_flags = np.zeros(instance.num_nets, dtype=bool)
    np.logical_or.at(cut_flags, owner[1:][same_net & disagree], True)
    return int(cut_flags.sum())


def _bfs_order(instance: HypergraphInstance, start: int | None = None) -> np.ndarray:
    """A breadth-first vertex ordering over the hypergraph's net incidence.

    Deterministic: starts from `start` (default: the highest-degree vertex, ties broken
    by index) and expands nets and their vertices in stored order. No set iteration
    anywhere — a set's iteration order is stable within a process but is not something
    to stake a leaderboard on.
    """
    n = instance.num_vertices
    degree = np.diff(instance.vertex_ptr)
    start = int(np.argmax(degree)) if start is None else int(start)

    seen = np.zeros(n, dtype=bool)
    order = np.empty(n, dtype=np.int64)
    filled = 0
    queue: list[int] = []
    head = 0
    next_unseen = 0

    while filled < n:
        if head >= len(queue):
            # New component (or the very first vertex): take the lowest unvisited index,
            # except that the first seed is the highest-degree vertex.
            if filled == 0:
                root = start
            else:
                while next_unseen < n and seen[next_unseen]:
                    next_unseen += 1
                if next_unseen >= n:
                    break
                root = next_unseen
            if seen[root]:
                continue
            seen[root] = True
            order[filled] = root
            filled += 1
            queue.append(root)

        vertex = queue[head]
        head += 1
        nets = instance.vertex_nets[instance.vertex_ptr[vertex] : instance.vertex_ptr[vertex + 1]]
        for net in nets:
            lo, hi = instance.net_ptr[net], instance.net_ptr[net + 1]
            for other in instance.net_vertices[lo:hi]:
                o = int(other)
                if not seen[o]:
                    seen[o] = True
                    order[filled] = o
                    filled += 1
                    queue.append(o)

    return order[:filled] if filled == n else np.concatenate([order[:filled], np.flatnonzero(~seen)])


def _net_part_counts(instance: HypergraphInstance, parts: np.ndarray) -> np.ndarray:
    """(m, k) matrix of how many of each net's pins sit in each part."""
    owner = np.repeat(np.arange(instance.num_nets, dtype=np.int64), np.diff(instance.net_ptr))
    counts = np.zeros((instance.num_nets, instance.k), dtype=np.int64)
    np.add.at(counts, (owner, parts[instance.net_vertices]), 1)
    return counts


def _refine(instance: HypergraphInstance, parts: np.ndarray, passes: int) -> np.ndarray:
    """Fiduccia-Mattheyses style boundary refinement, balance-respecting.

    Each pass walks the vertices that sit on a cut net and moves any whose relocation
    strictly reduces the cut count, skipping targets that would breach the balance
    limit. The (m, k) pin-count matrix is maintained incrementally; recomputing the cut
    after every candidate move would be correct and far too slow.

    `passes=1` is what the shipped baseline uses; the reference solver runs to
    convergence. Returns a fresh array — callers keep their input.
    """
    parts = np.asarray(parts, dtype=np.int64).copy()
    k = instance.k
    counts = _net_part_counts(instance, parts)
    nonzero = (counts > 0).sum(axis=1)  # distinct parts touched, per net
    sizes = np.bincount(parts, minlength=k).astype(np.int64)
    limit = instance.max_part_size

    vertex_ptr, vertex_nets = instance.vertex_ptr, instance.vertex_nets
    net_ptr, net_vertices = instance.net_ptr, instance.net_vertices

    def move_gain(vertex: int, source: int, target: int) -> int:
        """Reduction in cut nets from moving `vertex` out of `source` into `target`."""
        gain = 0
        for net in vertex_nets[vertex_ptr[vertex] : vertex_ptr[vertex + 1]]:
            touched = nonzero[net]
            after = touched - (1 if counts[net, source] == 1 else 0) + (
                1 if counts[net, target] == 0 else 0
            )
            gain += (1 if touched > 1 else 0) - (1 if after > 1 else 0)
        return gain

    def apply_move(vertex: int, source: int, target: int) -> None:
        for net in vertex_nets[vertex_ptr[vertex] : vertex_ptr[vertex + 1]]:
            if counts[net, source] == 1:
                nonzero[net] -= 1
            counts[net, source] -= 1
            if counts[net, target] == 0:
                nonzero[net] += 1
            counts[net, target] += 1
        parts[vertex] = target
        sizes[source] -= 1
        sizes[target] += 1

    for _ in range(max(0, passes)):
        cut_nets = np.flatnonzero(nonzero > 1)
        if cut_nets.size == 0:
            break
        # Only a vertex on a cut net can have positive gain, so the sweep is over the
        # boundary rather than over all n vertices.
        boundary = np.unique(
            np.concatenate([net_vertices[net_ptr[net] : net_ptr[net + 1]] for net in cut_nets])
        )

        moved = 0
        for vertex in boundary:
            v = int(vertex)
            source = int(parts[v])
            best_target, best_gain = -1, 0
            for target in range(k):
                if target == source or sizes[target] + 1 > limit:
                    continue
                gain = move_gain(v, source, target)
                if gain > best_gain:
                    best_target, best_gain = target, gain
            if best_target >= 0:
                apply_move(v, source, best_target)
                moved += 1
        if moved == 0:
            break

    return parts


def stronger_solver(instance: HypergraphInstance) -> np.ndarray:
    """Multi-start BFS ordering, each refined to convergence; best cut wins.

    Not shipped to miners. It exists so `audit` can show the baseline leaves real room.
    The baseline commits to one ordering and refines it once; this tries several seeds
    for the ordering and refines each until no improving move remains, which is the
    standard way the gross structure gets rescued when the first BFS root happened to
    sit in an awkward place.

    Deterministic without an RNG: the alternative roots are the highest-degree vertices
    in index order, so the same instance always produces the same answer.
    """
    challenge = HypergraphPartitioning()
    n = instance.num_vertices
    degree = np.diff(instance.vertex_ptr)
    # Highest-degree vertices, ties broken by index — `argsort(kind="stable")` on the
    # negated degree gives exactly that.
    roots = np.argsort(-degree, kind="stable")[:4]

    best_parts = _refine(instance, challenge.baseline(instance), passes=12)
    best_cut = _cut_nets(instance, best_parts)

    for root in roots:
        order = _bfs_order(instance, int(root))
        parts = np.empty(n, dtype=np.int64)
        bounds = np.linspace(0, n, instance.k + 1).astype(np.int64)
        for part in range(instance.k):
            parts[order[bounds[part] : bounds[part + 1]]] = part
        parts = _refine(instance, parts, passes=12)
        cut = _cut_nets(instance, parts)
        if cut < best_cut:
            best_parts, best_cut = parts, cut

    return best_parts
