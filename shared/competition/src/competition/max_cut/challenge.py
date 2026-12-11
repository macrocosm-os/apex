"""Max-Cut — split a weighted graph's vertices in two, maximising the weight crossing.

Pick a side for every vertex; an edge pays its weight if its endpoints end up on
opposite sides. Maximising that total is one of Karp's original 21 NP-complete problems
and the canonical testbed for everything from simulated annealing to the
Goemans-Williamson semidefinite relaxation, whose 0.878 approximation ratio is the
benchmark any heuristic is implicitly measured against.

Higher is better here — the objective is the cut weight.

What makes it a real competition rather than an exercise: a uniformly random assignment
already collects half the total weight, so the whole contest lives in the margin above
half. These tracks are deliberately sparse, because on sparse graphs that margin is
wide — a good cut on a 3-regular graph takes roughly 92% of the weight against random's
50% — whereas on dense graphs every method clusters just above half and the leaderboard
becomes a measurement of noise.

Provenance: classic Max-Cut (Karp 1972); instance generation follows the two standard
random families, Erdos-Renyi G(n, m) and Barabasi-Albert preferential attachment, which
are what the heuristic literature reports on. The Goemans-Williamson (1995) SDP bound is
the reference point for solution quality but is not computed here: the score is the raw
cut weight, measured against the competition's own baseline, which is the standard
formulation rather than a reproduction of any particular paper's benchmark protocol.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..openkit import Challenge, Track, Verdict
from ..openkit.rng import derive, generator


@dataclass(frozen=True)
class MaxCutInstance:
    """An undirected weighted graph as an edge list plus a CSR adjacency.

    Both representations are carried because both are needed in the hot path: the edge
    list scores a whole assignment in one vectorised pass, the adjacency answers "what
    does flipping this vertex cost?" without touching the other n-1 vertices.
    """

    num_vertices: int
    edges: np.ndarray  # (m, 2) int64, u < v, no self-loops, no duplicates
    weights: np.ndarray  # (m,) int64, strictly positive
    adj_ptr: np.ndarray  # (n+1,) int64
    adj_nodes: np.ndarray  # (2m,) int64
    adj_weights: np.ndarray  # (2m,) int64

    @property
    def num_edges(self) -> int:
        return int(self.edges.shape[0])

    @property
    def total_weight(self) -> int:
        return int(self.weights.sum())


class MaxCut(Challenge):
    name = "max_cut"
    summary = "Maximum cut on weighted graphs"
    provenance = (
        "Classic Max-Cut (Karp 1972), the standard benchmark problem behind the "
        "Goemans-Williamson (1995) SDP approximation. Instances use the two standard "
        "random families, Erdos-Renyi and Barabasi-Albert. Standard formulation — raw "
        "cut weight scored against a shipped baseline — not a reproduction of any "
        "specific paper's benchmark protocol."
    )
    higher_is_better = True

    @property
    def tracks(self) -> list[Track]:
        return [
            Track(
                name="er-sparse-unit",
                params={
                    "n": 800,
                    "model": "erdos_renyi",
                    "avg_degree": 4.0,
                    "weight_max": 1,
                },
                description=(
                    "800 vertices, Erdos-Renyi at average degree 4, unit weights. Sparse "
                    "and unweighted: the margin above a random cut is wide, so the "
                    "leaderboard measures search quality rather than luck."
                ),
            ),
            Track(
                name="ba-scalefree-weighted",
                params={
                    "n": 1500,
                    "model": "barabasi_albert",
                    "attachment": 3,
                    "weight_max": 10,
                },
                description=(
                    "1500 vertices grown by preferential attachment (m=3) with weights "
                    "1-10. Hubs make the greedy ordering matter and the weights break the "
                    "ties that unit weights leave open."
                ),
            ),
            Track(
                name="er-dense-weighted",
                params={
                    "n": 600,
                    "model": "erdos_renyi",
                    "avg_degree": 20.0,
                    "weight_max": 20,
                },
                description=(
                    "600 vertices at average degree 20 with weights 1-20. Dense: every "
                    "method lands just above half the total weight and the contest is "
                    "over a narrow margin. The hard tier, and the one where a percent is "
                    "worth most."
                ),
            ),
        ]

    def generate_instance(self, seed: bytes, track: Track) -> MaxCutInstance:
        n = int(track.params["n"])
        model = str(track.params["model"])
        weight_max = int(track.params["weight_max"])

        e_rng = generator(derive(seed, "edges"))
        w_rng = generator(derive(seed, "weights"))

        if model == "erdos_renyi":
            edges = _erdos_renyi_edges(n, float(track.params["avg_degree"]), e_rng)
        elif model == "barabasi_albert":
            edges = _barabasi_albert_edges(n, int(track.params["attachment"]), e_rng)
        else:  # pragma: no cover - guarded by the track table above
            raise ValueError(f"unknown model {model!r}")

        weights = (
            np.ones(edges.shape[0], dtype=np.int64)
            if weight_max <= 1
            else w_rng.integers(1, weight_max + 1, size=edges.shape[0], dtype=np.int64)
        )

        adj_ptr, adj_nodes, adj_weights = _build_adjacency(n, edges, weights)
        return MaxCutInstance(
            num_vertices=n,
            edges=edges,
            weights=weights,
            adj_ptr=adj_ptr,
            adj_nodes=adj_nodes,
            adj_weights=adj_weights,
        )

    def verify(self, instance: MaxCutInstance, solution) -> Verdict:
        """Any well-formed 0/1 vector of length n is feasible.

        Max-Cut has no side constraints — every assignment is a legal cut, including the
        all-zero one that cuts nothing. Feasibility is therefore purely about the
        submission being the right shape, and the work of separating good from bad falls
        entirely to the score. That is a deliberate difference from the partitioning and
        colouring competitions in this family, where `verify` carries real weight.
        """
        try:
            _as_sides(solution, instance.num_vertices)
        except ValueError as exc:
            return Verdict.reject(str(exc))
        return Verdict.ok()

    def score(self, instance: MaxCutInstance, solution) -> float:
        """Total weight of edges whose endpoints sit on opposite sides."""
        sides = _as_sides(solution, instance.num_vertices)
        if instance.num_edges == 0:
            return 0.0
        crossing = sides[instance.edges[:, 0]] != sides[instance.edges[:, 1]]
        return float(instance.weights[crossing].sum())

    def baseline(self, instance: MaxCutInstance) -> np.ndarray:
        """Degree-ordered greedy construction, then one full sweep of improving flips.

        The construction is the textbook one: visit vertices heaviest-first and place
        each on whichever side its already-placed neighbours argue for. Heaviest-first
        matters — placing hubs while the graph is still empty wastes the decisions that
        constrain everything else.

        The single local-search sweep afterwards is included on purpose. Greedy alone is
        a straw man here: the first thing anyone tries on Max-Cut is flipping vertices
        that are on the wrong side, it takes four lines, and a baseline that omits it
        would be beaten on day one by a submission that has learned nothing.
        """
        n = instance.num_vertices
        strength = np.zeros(n, dtype=np.int64)
        np.add.at(strength, instance.edges[:, 0], instance.weights)
        np.add.at(strength, instance.edges[:, 1], instance.weights)
        order = np.argsort(-strength, kind="stable")

        sides = np.full(n, -1, dtype=np.int64)
        adj_ptr, adj_nodes, adj_weights = instance.adj_ptr, instance.adj_nodes, instance.adj_weights
        for vertex in order:
            v = int(vertex)
            lo, hi = adj_ptr[v], adj_ptr[v + 1]
            neighbours = adj_nodes[lo:hi]
            nweights = adj_weights[lo:hi]
            placed = sides[neighbours]
            # Weight already committed to each side by this vertex's settled neighbours.
            on_zero = int(nweights[placed == 0].sum())
            on_one = int(nweights[placed == 1].sum())
            # Join the lighter side, so the heavier side's weight becomes cut weight.
            sides[v] = 1 if on_zero >= on_one else 0

        return _local_search(instance, sides, max_sweeps=1)

    def describe_instance(self, instance: MaxCutInstance) -> dict:
        return {
            "vertices": instance.num_vertices,
            "edges": instance.num_edges,
            "total_weight": instance.total_weight,
            "random_cut_weight": instance.total_weight / 2.0,
        }


# --------------------------------------------------------------------------------------
# generation helpers
# --------------------------------------------------------------------------------------


def _erdos_renyi_edges(n: int, avg_degree: float, rng: np.random.Generator) -> np.ndarray:
    """G(n, m): draw a fixed edge count uniformly from the possible pairs, without repeats.

    Sampling edge *indices* out of the n(n-1)/2 possible pairs and decoding them beats
    rejection-sampling endpoint pairs: it needs one draw, cannot loop, and gives exactly
    the requested edge count on every instance, which keeps total weight comparable
    across a round.
    """
    target = int(round(n * avg_degree / 2.0))
    possible = n * (n - 1) // 2
    target = max(1, min(target, possible))

    picked = rng.choice(possible, size=target, replace=False)
    # Decode each linear index into (u, v) with u < v. Row u holds the n-1-u pairs
    # (u, u+1)...(u, n-1), so the row is found by a binary search over the row starts.
    # Done with integer arithmetic rather than by inverting the triangular-number formula
    # in floating point, which lands a row off at the extremes and silently drops edges.
    row_sizes = np.arange(n - 1, 0, -1, dtype=np.int64)
    row_starts = np.zeros(n, dtype=np.int64)
    np.cumsum(row_sizes, out=row_starts[1:])
    u = np.searchsorted(row_starts, picked, side="right").astype(np.int64) - 1
    v = picked - row_starts[u] + u + 1

    edges = np.stack([u, v], axis=1).astype(np.int64)
    assert np.all(edges[:, 0] < edges[:, 1]) and np.all(edges[:, 1] < n), "edge decode is wrong"
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    return np.ascontiguousarray(edges[order])


def _barabasi_albert_edges(n: int, attachment: int, rng: np.random.Generator) -> np.ndarray:
    """Preferential attachment: each new vertex links to `attachment` existing ones.

    Targets are drawn from the running list of edge endpoints, which is the standard
    way to make selection probability proportional to degree without recomputing a
    distribution every step.
    """
    attachment = max(1, min(attachment, n - 1))
    repeated: list[int] = list(range(attachment))  # seed clique of `attachment` vertices
    edges: list[tuple[int, int]] = []

    for new in range(attachment, n):
        chosen: list[int] = []
        # Draw without replacement from the degree-weighted pool; retry a bounded number
        # of times rather than looping until success, so generation cannot hang.
        for _ in range(8 * attachment):
            if len(chosen) >= attachment:
                break
            pick = int(repeated[int(rng.integers(0, len(repeated)))])
            if pick not in chosen:
                chosen.append(pick)
        # Top up deterministically if the draws collided too often.
        candidate = 0
        while len(chosen) < attachment and candidate < new:
            if candidate not in chosen:
                chosen.append(candidate)
            candidate += 1

        for target in chosen:
            edges.append((min(new, target), max(new, target)))
            repeated.append(new)
            repeated.append(target)

    array = np.array(sorted(set(edges)), dtype=np.int64)
    return array.reshape(-1, 2)


def _build_adjacency(
    n: int, edges: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CSR adjacency over both directions of every edge."""
    sources = np.concatenate([edges[:, 0], edges[:, 1]])
    targets = np.concatenate([edges[:, 1], edges[:, 0]])
    doubled = np.concatenate([weights, weights])

    order = np.argsort(sources, kind="stable")
    adj_nodes = targets[order]
    adj_weights = doubled[order]
    counts = np.bincount(sources, minlength=n).astype(np.int64)
    adj_ptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(counts, out=adj_ptr[1:])
    return adj_ptr, adj_nodes, adj_weights


# --------------------------------------------------------------------------------------
# solution handling
# --------------------------------------------------------------------------------------


def _as_sides(solution, n: int) -> np.ndarray:
    """Normalise a submission into an (n,) int64 vector of 0/1 side labels.

    Raises `ValueError` on anything malformed; `verify` converts that into a rejection.
    Booleans are accepted because `np.array([True, False, ...])` is the most natural
    thing to return from a solver and rejecting it would cost a miner a submission fee
    over a dtype.
    """
    if solution is None:
        raise ValueError("solution is None")
    if isinstance(solution, (str, bytes, bytearray, int, float, bool, complex)):
        raise ValueError(f"solution must be a sequence of {n} side labels, got {type(solution).__name__}")
    if isinstance(solution, dict):
        raise ValueError("solution must be a sequence of side labels, got dict")

    try:
        array = np.asarray(solution)
    except Exception as exc:  # noqa: BLE001 - ragged input raises from numpy itself
        raise ValueError(f"solution is not array-like: {type(exc).__name__}") from exc

    if array.dtype == object:
        raise ValueError("solution has object dtype; expected numeric side labels")
    if array.ndim != 1:
        raise ValueError(f"solution must be 1-D of length {n}, got shape {array.shape}")
    if array.shape[0] != n:
        raise ValueError(f"solution must have one label per vertex: expected {n}, got {array.shape[0]}")
    if array.dtype == bool:
        return array.astype(np.int64)
    if not np.issubdtype(array.dtype, np.number):
        raise ValueError(f"solution must be numeric, got dtype {array.dtype}")
    if np.issubdtype(array.dtype, np.complexfloating):
        raise ValueError("solution must be real-valued")
    if not np.all(np.isfinite(array)):
        raise ValueError("solution contains NaN or infinity")
    if not np.all(array == np.floor(array)):
        raise ValueError("side labels must be integers")

    sides = array.astype(np.int64)
    if not np.all((sides == 0) | (sides == 1)):
        raise ValueError("side labels must be 0 or 1")
    return sides


def _vertex_strength(instance: MaxCutInstance) -> np.ndarray:
    """Total incident weight per vertex."""
    strength = np.zeros(instance.num_vertices, dtype=np.int64)
    np.add.at(strength, instance.edges[:, 0], instance.weights)
    np.add.at(strength, instance.edges[:, 1], instance.weights)
    return strength


def _flip_gains(instance: MaxCutInstance, sides: np.ndarray, strength: np.ndarray) -> np.ndarray:
    """Gain in cut weight from flipping each vertex, for every vertex at once.

    A vertex's flip converts the weight it currently shares with same-side neighbours
    into cut weight, and gives up the weight it currently cuts. So the gain is
    `same - opposite`, and `same` is one vectorised scatter-add over the edge list.
    """
    agree = np.zeros(instance.num_vertices, dtype=np.int64)
    same_side = sides[instance.edges[:, 0]] == sides[instance.edges[:, 1]]
    if np.any(same_side):
        np.add.at(agree, instance.edges[same_side, 0], instance.weights[same_side])
        np.add.at(agree, instance.edges[same_side, 1], instance.weights[same_side])
    return 2 * agree - strength


def _local_search(
    instance: MaxCutInstance,
    sides: np.ndarray,
    max_sweeps: int,
    strength: np.ndarray | None = None,
) -> np.ndarray:
    """Flip any vertex whose neighbourhood says it is on the wrong side; repeat.

    Each sweep computes every vertex's flip gain in one vectorised pass, then applies
    the improving flips sequentially so later vertices see earlier ones — applying them
    all at once instead lets two neighbours flip together and undo each other, which
    oscillates rather than converges.

    Computing gains for all n vertices costs one pass over the edges, which is cheaper
    than n slices of the adjacency once more than a handful of vertices are still
    improving. Converges to a 1-opt local optimum.
    """
    sides = np.asarray(sides, dtype=np.int64).copy()
    if strength is None:
        strength = _vertex_strength(instance)
    adj_ptr, adj_nodes, adj_weights = instance.adj_ptr, instance.adj_nodes, instance.adj_weights

    for _ in range(max(0, max_sweeps)):
        gains = _flip_gains(instance, sides, strength)
        candidates = np.flatnonzero(gains > 0)
        if candidates.size == 0:
            break
        for vertex in candidates:
            v = int(vertex)
            lo, hi = adj_ptr[v], adj_ptr[v + 1]
            if lo == hi:
                continue
            neighbours = adj_nodes[lo:hi]
            nweights = adj_weights[lo:hi]
            same = int(nweights[sides[neighbours] == sides[v]].sum())
            # Re-check against the live assignment: an earlier flip in this same sweep
            # may already have removed this vertex's reason to move.
            if 2 * same - int(strength[v]) > 0:
                sides[v] = 1 - sides[v]
    return sides


def stronger_solver(instance: MaxCutInstance) -> np.ndarray:
    """Iterated local search: converge, kick, converge, keep what helps.

    Not shipped to miners. It exists so `audit` can show the baseline leaves real room.

    The baseline reaches a 1-opt local optimum and stops, and on Max-Cut that is a trap
    rather than a resting place: single-vertex flips cannot escape a basin, and random
    restarts are worse than useless because a random assignment starts at half the total
    weight and climbs back to a *worse* optimum than the greedy construction found. What
    works is perturbation — break a converged solution by flipping a contiguous slice of
    vertices, let local search repair it, and keep the result only if it is better. That
    is the standard iterated-local-search recipe and it is what actually clears the gap.

    Deterministic without touching global random state: the perturbation stream comes
    from `openkit.rng` seeded by the instance's own structure, so the same graph always
    produces the same answer, which matters because the referee re-scores the reigning
    submission every round.
    """
    challenge = MaxCut()
    strength = _vertex_strength(instance)
    n = instance.num_vertices

    best = _local_search(instance, challenge.baseline(instance), max_sweeps=200, strength=strength)
    best_value = challenge.score(instance, best)
    current, current_value = best.copy(), best_value

    fingerprint = (int(instance.weights.sum()) * 1_000_003 + instance.num_edges * 31 + n) % (2**255)
    rng = generator(derive(fingerprint.to_bytes(32, "little"), "maxcut-ils"))

    # Kick size as a fraction of the graph: too small and local search undoes it
    # immediately, too large and it is a restart in disguise.
    kick = max(2, n // 20)
    for _ in range(120):
        candidate = current.copy()
        victims = rng.choice(n, size=kick, replace=False)
        candidate[victims] = 1 - candidate[victims]
        candidate = _local_search(instance, candidate, max_sweeps=200, strength=strength)
        value = challenge.score(instance, candidate)

        if value >= current_value:
            current, current_value = candidate, value
        if value > best_value:
            best, best_value = candidate.copy(), value

    return best
