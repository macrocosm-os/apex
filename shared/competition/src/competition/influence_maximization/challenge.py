"""Influence maximisation — pick k seed nodes whose cascade reaches the most people.

Under the Independent Cascade model an activated node gets one chance to activate each
of its out-neighbours, succeeding on edge (u, v) with probability p(u, v). Expected
spread is monotone and submodular, so greedy is within (1 - 1/e) of optimal — which is
exactly why the problem is interesting as a competition: greedy is a known, strong,
*slow* target, and the work is in getting near it without paying for it.

Determinism, and why it is not optional here
--------------------------------------------
Expected spread has no closed form, so it is estimated. If that estimate were fresh
Monte Carlo at scoring time, the same submission would score differently on every run:
the leaderboard would reshuffle on its own, the incumbent would be re-scored against a
different objective each round, and the kit's determinism check would correctly refuse
to deploy it.

So the randomness is moved into the instance. Each instance carries a fixed set of
pre-sampled **live-edge graphs**, drawn once from the instance seed: each edge is
independently kept with its own probability, and a seed set's spread in that sample is
simply the number of nodes reachable from it. The score is the mean over those fixed
samples. This is the standard live-edge (reachability) formulation of Independent
Cascade from Kempe, Kleinberg & Tardos, section 4.1 — not an approximation of a
different objective, but the same objective with its expectation replaced by a fixed
empirical average that every participant can compute exactly.

Provenance: Kempe, Kleinberg & Tardos, "Maximizing the Spread of Influence through a
Social Network", KDD 2003. Featured as TIG challenge c008 (tig-foundation/tig-monorepo,
MIT licensed). The scoring here is the standard live-edge formulation over a fixed
sample set; it is not a reproduction of TIG's scoring, which we did not copy.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

from ..openkit import Challenge, Track, Verdict
from ..openkit.rng import derive, generator


@dataclass(frozen=True)
class ICInstance:
    """A directed graph with per-edge activation probabilities and its fixed samples."""

    n: int
    k: int
    edges: np.ndarray  # (m, 2) int64, directed u -> v
    probs: np.ndarray  # (m,) float64, activation probability per edge
    out_neighbours: tuple  # per-node int64 arrays over the full graph
    out_probs: tuple  # per-node float64 arrays, aligned with out_neighbours
    in_degree: np.ndarray  # (n,) int64
    samples: tuple  # the fixed live-edge graphs: per sample, per node, a tuple of heads
    family: str

    @property
    def m(self) -> int:
        return int(self.edges.shape[0])

    @property
    def num_samples(self) -> int:
        return len(self.samples)


def _adjacency(n: int, edges: np.ndarray, probs: np.ndarray) -> tuple[tuple, tuple]:
    """Out-adjacency of the full graph as sorted per-node arrays."""
    if edges.size == 0:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return tuple(empty_i for _ in range(n)), tuple(empty_f for _ in range(n))
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    tails, heads, ps = edges[order, 0], edges[order, 1], probs[order]
    counts = np.bincount(tails, minlength=n)
    bounds = np.concatenate([[0], np.cumsum(counts)])
    nbrs = tuple(heads[bounds[v] : bounds[v + 1]].copy() for v in range(n))
    pr = tuple(ps[bounds[v] : bounds[v + 1]].copy() for v in range(n))
    return nbrs, pr


def _live_edge_sample(n: int, edges: np.ndarray, live: np.ndarray) -> tuple:
    """One live-edge graph as a tuple of per-node tuples of heads.

    Plain Python tuples rather than numpy slices: every evaluation of a seed set walks
    this structure node by node, and the pure-Python traversal of small tuples is
    several times faster than slicing arrays. Tuples also make the instance hashable in
    spirit — nothing downstream can mutate a sample and change a score.
    """
    kept = edges[live]
    if kept.size == 0:
        return tuple(() for _ in range(n))
    order = np.lexsort((kept[:, 1], kept[:, 0]))
    kept = kept[order]
    counts = np.bincount(kept[:, 0], minlength=n)
    bounds = np.concatenate([[0], np.cumsum(counts)])
    heads = kept[:, 1].tolist()
    return tuple(tuple(heads[bounds[v] : bounds[v + 1]]) for v in range(n))


def _reachable_count(adjacency: tuple, seeds, n: int) -> int:
    """Number of nodes reachable from `seeds` in one live-edge graph."""
    seen = bytearray(n)
    stack = []
    for s in seeds:
        if not seen[s]:
            seen[s] = 1
            stack.append(s)
    count = len(stack)
    while stack:
        u = stack.pop()
        for w in adjacency[u]:
            if not seen[w]:
                seen[w] = 1
                count += 1
                stack.append(w)
    return count


class InfluenceMaximization(Challenge):
    name = "influence_maximization"
    summary = "Influence maximisation under the Independent Cascade model"
    provenance = (
        "Kempe, Kleinberg & Tardos, 'Maximizing the Spread of Influence through a Social "
        "Network', KDD 2003; featured as TIG challenge c008 (tig-foundation/tig-monorepo, "
        "MIT). Scored with the standard live-edge formulation of Independent Cascade over "
        "a fixed, seed-derived sample set — the standard formulation, not a faithful "
        "reproduction of TIG's scoring or instance generator."
    )
    higher_is_better = True

    @property
    def tracks(self) -> list[Track]:
        return [
            Track(
                name="wc-1000-k10",
                params={
                    "family": "weighted_cascade",
                    "n": 1000,
                    "avg_out_degree": 8,
                    "k": 10,
                    "samples": 24,
                },
                description=(
                    "1000 nodes, weighted-cascade probabilities (p = 1/in-degree), 10 "
                    "seeds. Popularity works against you: the nodes everyone points at "
                    "are the hardest to activate. Degree heuristics misfire here."
                ),
            ),
            Track(
                name="pa-1500-k25",
                params={
                    "family": "preferential_attachment",
                    "n": 1500,
                    "attach": 4,
                    "p": 0.10,
                    "k": 25,
                    "samples": 24,
                },
                description=(
                    "1500 nodes, scale-free by preferential attachment, uniform p = 0.10, "
                    "25 seeds. Hubs genuinely are the right answer — the whole game is "
                    "overlap between hubs that share their neighbourhoods."
                ),
            ),
            Track(
                name="comm-1200-k25",
                params={
                    "family": "communities",
                    "n": 1200,
                    "groups": 12,
                    "p_in": 0.05,
                    "p_out": 0.004,
                    "inner_prob": 0.05,
                    "outer_prob": 0.20,
                    "k": 25,
                    "samples": 24,
                },
                description=(
                    "1200 nodes in 12 dense communities joined by rare, highly infectious "
                    "bridges, 25 seeds. Coverage across communities beats raw influence "
                    "inside one, so the greedy marginal-gain signal is what matters."
                ),
            ),
        ]

    def generate_instance(self, seed: bytes, track: Track) -> ICInstance:
        family = str(track.params["family"])
        n = int(track.params["n"])
        k = int(track.params["k"])
        num_samples = int(track.params["samples"])

        if family == "weighted_cascade":
            edges = self._random_digraph(seed, n, int(track.params["avg_out_degree"]))
            in_degree = np.bincount(edges[:, 1], minlength=n).astype(np.int64)
            probs = 1.0 / np.maximum(in_degree[edges[:, 1]], 1).astype(np.float64)
        elif family == "preferential_attachment":
            edges = self._preferential_digraph(seed, n, int(track.params["attach"]))
            in_degree = np.bincount(edges[:, 1], minlength=n).astype(np.int64)
            probs = np.full(edges.shape[0], float(track.params["p"]), dtype=np.float64)
        elif family == "communities":
            edges, cross = self._community_digraph(
                seed, n, int(track.params["groups"]), float(track.params["p_in"]), float(track.params["p_out"])
            )
            in_degree = np.bincount(edges[:, 1], minlength=n).astype(np.int64)
            probs = np.where(
                cross, float(track.params["outer_prob"]), float(track.params["inner_prob"])
            ).astype(np.float64)
        else:  # pragma: no cover - guarded by the track table above
            raise ValueError(f"unknown family {family!r}")

        out_neighbours, out_probs = _adjacency(n, edges, probs)

        # The fixed live-edge graphs. Drawn once, from the instance seed, and carried on
        # the instance — never resampled at scoring time.
        s_rng = generator(derive(seed, "live-edges"))
        draws = s_rng.random((num_samples, edges.shape[0]))
        samples = tuple(_live_edge_sample(n, edges, draws[r] < probs) for r in range(num_samples))

        return ICInstance(
            n=n,
            k=k,
            edges=edges,
            probs=probs,
            out_neighbours=out_neighbours,
            out_probs=out_probs,
            in_degree=in_degree,
            samples=samples,
            family=family,
        )

    # -- generators ----------------------------------------------------------------

    @staticmethod
    def _dedup_directed(pairs: np.ndarray, n: int) -> np.ndarray:
        pairs = pairs.astype(np.int64)
        keep = pairs[:, 0] != pairs[:, 1]
        pairs = pairs[keep]
        if pairs.size == 0:
            return np.empty((0, 2), dtype=np.int64)
        packed = np.unique(pairs[:, 0] * n + pairs[:, 1])
        return np.stack([packed // n, packed % n], axis=1).astype(np.int64)

    @classmethod
    def _random_digraph(cls, seed: bytes, n: int, avg_out_degree: int) -> np.ndarray:
        rng = generator(derive(seed, "random-digraph"))
        m = n * avg_out_degree
        tails = rng.integers(0, n, size=m)
        heads = rng.integers(0, n, size=m)
        return cls._dedup_directed(np.stack([tails, heads], axis=1), n)

    @classmethod
    def _preferential_digraph(cls, seed: bytes, n: int, attach: int) -> np.ndarray:
        """Barabasi-Albert growth, then orient every link both ways.

        Both directions because influence flows out of hubs: an undirected scale-free
        graph with one-way edges from the newcomer would give hubs no out-degree at all
        and quietly turn the problem into something else.
        """
        rng = generator(derive(seed, "preferential"))
        # `repeated` is the standard BA trick: a multiset where a node appears once per
        # incident edge, so drawing uniformly from it is drawing proportional to degree.
        repeated = list(range(attach))
        pairs: list[tuple[int, int]] = []
        for v in range(attach, n):
            targets: set[int] = set()
            while len(targets) < attach:
                targets.add(int(repeated[int(rng.integers(len(repeated)))]))
            for t in targets:
                pairs.append((v, t))
                pairs.append((t, v))
                repeated.append(v)
                repeated.append(t)
        return cls._dedup_directed(np.array(pairs, dtype=np.int64), n)

    @classmethod
    def _community_digraph(
        cls, seed: bytes, n: int, groups: int, p_in: float, p_out: float
    ) -> tuple[np.ndarray, np.ndarray]:
        rng = generator(derive(seed, "communities"))
        labels = np.repeat(np.arange(groups, dtype=np.int64), int(np.ceil(n / groups)))[:n]
        rng.shuffle(labels)

        draws = rng.random((n, n))
        same = labels[:, None] == labels[None, :]
        threshold = np.where(same, p_in, p_out)
        mask = draws < threshold
        np.fill_diagonal(mask, False)
        tails, heads = np.nonzero(mask)
        edges = np.stack([tails, heads], axis=1).astype(np.int64)
        cross = labels[edges[:, 0]] != labels[edges[:, 1]]
        return edges, cross

    # -- contract ------------------------------------------------------------------

    def verify(self, instance: ICInstance, solution) -> Verdict:
        """Accept up to k distinct node indices. Fewer is allowed; more is not."""
        try:
            self._as_seed_set(instance, solution)
        except ValueError as exc:
            return Verdict.reject(str(exc))
        return Verdict.ok()

    def score(self, instance: ICInstance, solution) -> float:
        seeds = self._as_seed_set(instance, solution)
        if not seeds:
            return 0.0
        total = 0
        for adjacency in instance.samples:
            total += _reachable_count(adjacency, seeds, instance.n)
        return total / float(instance.num_samples)

    def baseline(self, instance: ICInstance) -> np.ndarray:
        """DegreeDiscount (Chen, Wang & Yang, KDD 2009).

        A real published heuristic, not a straw man. Plain top-degree selection is the
        straw man: it piles every seed into one neighbourhood. DegreeDiscount subtracts
        the part of a node's degree already covered by chosen seeds, which closes most
        of the gap to greedy on uniform-probability graphs at a tiny fraction of the
        cost. The headroom a miner is paid for is the rest of that gap, and it is real
        on every track here.
        """
        n, k = instance.n, instance.k
        out_degree = np.array([nb.size for nb in instance.out_neighbours], dtype=np.float64)
        # DegreeDiscount is stated for a single uniform p; per-node mean outgoing
        # probability is the natural reading when probabilities vary by edge.
        mean_p = np.array(
            [float(pr.mean()) if pr.size else 0.0 for pr in instance.out_probs], dtype=np.float64
        )

        discounted = out_degree.copy()
        covered = np.zeros(n, dtype=np.float64)  # chosen in-neighbours of each node
        chosen: list[int] = []
        taken = np.zeros(n, dtype=bool)

        for _ in range(min(k, n)):
            discounted[taken] = -np.inf
            v = int(np.argmax(discounted))
            if not np.isfinite(discounted[v]):
                break
            chosen.append(v)
            taken[v] = True
            for w in instance.out_neighbours[v].tolist():
                if taken[w]:
                    continue
                covered[w] += 1.0
                d, t, p = out_degree[w], covered[w], mean_p[w]
                discounted[w] = d - 2.0 * t - (d - t) * t * p

        return np.array(sorted(chosen), dtype=np.int64)

    def describe_instance(self, instance: ICInstance) -> dict:
        return {
            "n": instance.n,
            "edges": instance.m,
            "k": instance.k,
            "samples": instance.num_samples,
            "family": instance.family,
        }

    @staticmethod
    def _as_seed_set(instance: ICInstance, solution) -> list[int]:
        """Normalise a submission into a list of distinct in-range node indices."""
        if solution is None:
            raise ValueError("solution is None")
        if isinstance(solution, (str, bytes, int, float, bool)):
            raise ValueError(f"solution must be a sequence, got {type(solution).__name__}")

        try:
            array = np.asarray(solution)
        except Exception as exc:  # noqa: BLE001 - ragged or exotic input
            raise ValueError(f"solution is not array-like: {type(exc).__name__}") from exc

        if array.ndim == 1 and array.shape[0] == 0:
            return []
        if array.ndim != 1:
            raise ValueError(f"solution must be a 1-D list of node indices, got shape {array.shape}")
        # dtype.kind, not issubdtype(..., np.number): timedelta64 subclasses
        # signedinteger, passes that test, then raises on np.floor below.
        if array.dtype.kind not in "biuf":
            raise ValueError(f"solution must be real numeric, got dtype {array.dtype}")
        if not np.all(np.isfinite(array)):
            raise ValueError("solution contains NaN or infinity")
        if not np.all(array == np.floor(array)):
            raise ValueError("node indices must be integers")
        indices = array.astype(np.int64)
        if indices.size > instance.k:
            raise ValueError(f"at most {instance.k} seeds allowed, got {indices.size}")
        if np.unique(indices).size != indices.size:
            raise ValueError("seed set contains duplicate nodes")
        if int(indices.min()) < 0 or int(indices.max()) >= instance.n:
            raise ValueError(f"node index out of range [0, {instance.n})")
        return [int(i) for i in indices]


def stronger_solver(instance: ICInstance) -> np.ndarray:
    """CELF lazy greedy over the instance's fixed live-edge samples.

    Not shipped to miners. Because the objective is a fixed empirical average rather
    than a fresh simulation, greedy on it is exact — no Monte Carlo noise, and the
    (1 - 1/e) guarantee applies to the thing actually being scored. That makes this the
    honest ceiling to measure the baseline against.

    Marginal gain is computed incrementally: the set already covered by chosen seeds is
    maintained per sample, and a candidate's gain is the number of *uncovered* nodes it
    reaches. Evaluations are capped explicitly, since the audit runs this over five
    instances.
    """
    n, k = instance.n, instance.k
    samples = instance.samples
    covered = [bytearray(n) for _ in samples]

    def marginal_gain(v: int) -> int:
        total = 0
        for s, adjacency in enumerate(samples):
            cov = covered[s]
            if cov[v]:
                continue
            seen = {v}
            stack = [v]
            reached = 1
            while stack:
                u = stack.pop()
                for w in adjacency[u]:
                    if not cov[w] and w not in seen:
                        seen.add(w)
                        reached += 1
                        stack.append(w)
            total += reached
        return total

    def absorb(v: int) -> None:
        for s, adjacency in enumerate(samples):
            cov = covered[s]
            stack = [v]
            if not cov[v]:
                cov[v] = 1
            while stack:
                u = stack.pop()
                for w in adjacency[u]:
                    if not cov[w]:
                        cov[w] = 1
                        stack.append(w)

    # First pass: every node's standalone spread. This is the expensive part and is
    # paid once; CELF's point is that later rounds re-evaluate only a handful.
    heap = [(-marginal_gain(v), v, 0) for v in range(n)]
    heapq.heapify(heap)

    max_reevaluations = 4_000
    spent = 0
    chosen: list[int] = []
    taken = set()

    while len(chosen) < min(k, n) and heap:
        neg_gain, v, stamp = heapq.heappop(heap)
        if v in taken:
            continue
        if stamp == len(chosen) or spent >= max_reevaluations:
            chosen.append(v)
            taken.add(v)
            absorb(v)
            continue
        spent += 1
        heapq.heappush(heap, (-marginal_gain(v), v, len(chosen)))

    return np.array(sorted(chosen), dtype=np.int64)
