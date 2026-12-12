"""Approximate nearest neighbour search over binary codes.

Given a large base set of binary codes and a batch of query codes, return the `k`
nearest base codes for each query under Hamming distance. Exhaustive search is correct
but far too slow to finish inside the time limit at these sizes, so the problem is to
find good neighbours while looking at a small fraction of the data — which is what every
production vector database does and what the ANN literature is about.

The codes are 256-bit and the metric is Hamming. That is a deliberate choice rather than
float vectors under L2: a float brute force is a single matrix product and numpy runs it
at tens of GFLOPS, so at any size that fits the authoring budget on two cores the exact
answer is simply cheap and the competition is dead on arrival. Hamming distance has no
BLAS kernel, costs about 8 nanoseconds per code-query pair here, and so the time limit
actually binds: on every track, exhaustive search over all queries would take **several
minutes**, against a 20-second budget.

Each instance also ships a **coarse index**: the base codes are sorted by an LSH
signature and cut into equal-sized contiguous cells.

**A submission returns a probe plan, not a list of neighbours.** For each query it names
exactly `nprobe` distinct cells; the referee scans those cells itself and keeps the `k`
nearest codes it finds there. This is the whole mechanism of the competition and it is
not a convenience — it is what makes the question well-posed.

The earlier design asked for the neighbours directly, and it was unsalvageable. The
submission held the codes, so nothing stopped it from scanning more of them than the
baseline did, and nothing could: a scan budget cannot be enforced against code that owns
the data it is scanning. Measured, a submission probing three times as many cells beat
the reference solver by 10-13%, which is not a better algorithm, it is a bigger bill.
Every cell is the same size, so under the plan format each submission examines exactly
the same number of candidates as every other and as the baseline. **The only thing left
to win on is which cells you choose**, which is the research question this competition
was always meant to ask.

A submission may spend its own time however it likes while deciding — the per-instance
limit is the only cap, and exhaustive search does not fit inside it. What it cannot do
is convert that spending into a wider scan, because it does not perform the scan.

**Scoring is the mean Hamming distance of the neighbours you return, and lower is
better.** It is deliberately *not* recall against a stored ground truth. A stored ground
truth would sit on the instance object, which the submission can read, and a submission
that returned it would score a perfect recall without searching anything. Mean returned
distance is the quantity recall is a proxy for, it is minimised exactly by the true
nearest neighbours, and it is computed from data the submission cannot shortcut: there
is no answer on the instance to steal, only a computation to perform.

Provenance: the problem is classical approximate nearest neighbour search over binary
codes. The index is bit-sampling / sign-projection LSH (Indyk & Motwani 1998; Charikar
2002) with the multi-probe probing strategy of Lv, Josephson, Wang, Charikar & Li,
"Multi-probe LSH" (VLDB 2007). Vector search is also TIG challenge c003
(tig-foundation/tig-monorepo, MIT); no TIG code, instance generator or scoring is
reproduced here, and the binary-code formulation is this package's own.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..openkit import Challenge, Track, Verdict
from ..openkit.rng import derive, generator

#: 256-bit codes, held as four uint64 words.
CODE_WORDS = 4
CODE_BITS = CODE_WORDS * 64

#: Probe budgets. Named constants so neither the baseline nor the reference solver can
#: quietly become "the same algorithm with more compute".
BASELINE_PROBES_KEY = "nprobe"
STRONGER_PROBES_KEY = "nprobe"


@dataclass(frozen=True)
class VectorSearchInstance:
    """A base set sorted into LSH cells, a batch of queries, and the index to probe."""

    codes: np.ndarray  # (n, CODE_WORDS) uint64, sorted by signature
    queries: np.ndarray  # (nq, CODE_WORDS) uint64
    hash_plus: np.ndarray  # (b, CODE_WORDS) uint64
    hash_minus: np.ndarray  # (b, CODE_WORDS) uint64
    cell_first_signature: np.ndarray  # (m,) int64, ascending
    cell_size: int
    k: int
    nprobe: int

    @property
    def n(self) -> int:
        return int(self.codes.shape[0])

    @property
    def num_queries(self) -> int:
        return int(self.queries.shape[0])

    @property
    def num_cells(self) -> int:
        return int(self.cell_first_signature.shape[0])

    @property
    def num_hash_bits(self) -> int:
        return int(self.hash_plus.shape[0])


def hamming(codes: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Hamming distance from every row of `codes` to one `query` code."""
    return np.bitwise_count(codes ^ query).sum(axis=1).astype(np.int64)


def projections(instance: VectorSearchInstance, codes: np.ndarray) -> np.ndarray:
    """Signed LSH projections of each code: `(len(codes), num_hash_bits)` int64.

    Projection `j` counts the set bits a code has inside `hash_plus[j]` minus those
    inside `hash_minus[j]`. The sign gives the signature bit; the magnitude is how
    confident that bit is, which is what query-directed probing uses.
    """
    result = np.empty((codes.shape[0], instance.num_hash_bits), dtype=np.int64)
    for j in range(instance.num_hash_bits):
        positive = np.bitwise_count(codes & instance.hash_plus[j]).sum(axis=1)
        negative = np.bitwise_count(codes & instance.hash_minus[j]).sum(axis=1)
        result[:, j] = positive.astype(np.int64) - negative.astype(np.int64)
    return result


def signatures(instance: VectorSearchInstance, projected: np.ndarray) -> np.ndarray:
    """Pack projection signs into an integer signature per row."""
    weights = (1 << np.arange(instance.num_hash_bits)).astype(np.int64)
    return ((projected > 0).astype(np.int64) * weights).sum(axis=1)


def cells_for_signatures(instance: VectorSearchInstance, signature_values) -> list[int]:
    """Map signatures to the cells that contain them."""
    located = np.searchsorted(instance.cell_first_signature, signature_values, side="right") - 1
    return sorted({max(0, int(cell)) for cell in np.atleast_1d(located)})


def scan_cells(instance: VectorSearchInstance, cells: list[int], query: np.ndarray) -> np.ndarray:
    """Return the ids of the `k` nearest codes among the given cells."""
    size = instance.cell_size
    pieces = [np.arange(cell * size, min((cell + 1) * size, instance.n)) for cell in cells]
    candidates = np.concatenate(pieces) if len(pieces) > 1 else pieces[0]
    distances = hamming(instance.codes[candidates], query)
    if distances.size <= instance.k:
        # Cannot happen with the shipped track parameters (every cell holds far more
        # than k codes), but padding beats returning a short row that `verify` rejects.
        chosen = np.argsort(distances, kind="stable")
        padded = np.resize(candidates[chosen], instance.k)
        return np.unique(padded) if padded.size == instance.k else candidates[:instance.k]
    nearest = np.argpartition(distances, instance.k - 1)[: instance.k]
    return candidates[nearest]


def _pad_to_nprobe(instance: VectorSearchInstance, cells: list[int]) -> list[int]:
    """Make a cell list exactly `nprobe` distinct ids.

    Flipping different signature bits can land in the same cell, so a probing rule can
    name fewer distinct cells than it has probes. Padding with neighbours of the cells
    already chosen keeps every plan the same size, which is what makes two submissions
    comparable: a plan with fewer cells would examine fewer candidates, and the whole
    point of the format is that it cannot.
    """
    chosen = list(dict.fromkeys(int(c) for c in cells))[: instance.nprobe]
    seen = set(chosen)
    offset = 1
    while len(chosen) < instance.nprobe:
        base = chosen[(len(chosen) - 1) % max(1, len(chosen))] if chosen else 0
        for candidate in (base + offset, base - offset):
            if 0 <= candidate < instance.num_cells and candidate not in seen:
                chosen.append(candidate)
                seen.add(candidate)
                if len(chosen) == instance.nprobe:
                    break
        offset += 1
        if offset > instance.num_cells:  # pragma: no cover - needs nprobe > num_cells
            break
    return chosen


def _probe(instance: VectorSearchInstance, query_order_key: np.ndarray, signature: int) -> list[int]:
    """Cells to scan: the query's own cell, then one bit flipped, in the given order."""
    order = np.argsort(query_order_key, kind="stable")[: instance.nprobe - 1]
    wanted = [signature] + [signature ^ (1 << int(bit)) for bit in order]
    return _pad_to_nprobe(instance, cells_for_signatures(instance, np.array(wanted, dtype=np.int64)))


def plan_from_order_keys(instance: VectorSearchInstance, order_keys: np.ndarray) -> np.ndarray:
    """Turn a per-query bit-flip ordering into a probe plan. Shape (num_queries, nprobe)."""
    projected = projections(instance, instance.queries)
    signature_values = signatures(instance, projected)
    plan = np.empty((instance.num_queries, instance.nprobe), dtype=np.int64)
    for index in range(instance.num_queries):
        plan[index] = _probe(instance, order_keys[index], int(signature_values[index]))
    return plan


class VectorSearch(Challenge):
    name = "vector_search"
    summary = "Approximate nearest neighbour search over 256-bit codes"
    provenance = (
        "Classical approximate nearest neighbour search. Index is LSH "
        "(Indyk & Motwani 1998; Charikar 2002) with multi-probe probing "
        "(Lv et al., VLDB 2007). Vector search is also TIG challenge c003 "
        "(tig-foundation/tig-monorepo, MIT); no TIG code, generator or scoring is "
        "reproduced, and the binary-code formulation here is this package's own."
    )
    higher_is_better = False

    @property
    def tracks(self) -> list[Track]:
        return [
            Track(
                name="n1m-k10",
                params={
                    "n": 1_000_000,
                    "queries": 12_000,
                    "cell_size": 500,
                    "hash_bits": 18,
                    "k": 10,
                    "nprobe": 6,
                    "query_noise": 3,
                    "clusters": 1_000,
                },
                description=(
                    "One million codes, 12000 queries, 10 neighbours each. Exhaustive "
                    "search would take about 95 seconds of pure distance computation "
                    "against a 20-second budget, so roughly a fifth of the data is "
                    "reachable. The warm-up tier."
                ),
            ),
            Track(
                name="n1500k-k25",
                params={
                    "n": 1_500_000,
                    "queries": 10_000,
                    "cell_size": 500,
                    "hash_bits": 20,
                    "k": 25,
                    "nprobe": 5,
                    "query_noise": 4,
                    "clusters": 1_500,
                },
                description=(
                    "Twenty-five neighbours per query instead of ten, from a finer "
                    "index with fewer probes. Asking for a longer list changes which "
                    "mistakes are expensive — a single missed cell costs far more when "
                    "the list is long — so this is a different problem, not a bigger "
                    "one."
                ),
            ),
            Track(
                name="n2m-wide",
                params={
                    "n": 2_000_000,
                    "queries": 9_000,
                    "cell_size": 1_000,
                    "hash_bits": 22,
                    "k": 10,
                    "nprobe": 8,
                    "query_noise": 3,
                    "clusters": 2_000,
                },
                description=(
                    "Two million codes behind a much finer hash with twice the cell "
                    "size: more probes, each landing in a wider cell. Exhaustive search "
                    "is around 140 seconds here. The research tier."
                ),
            ),
        ]

    def generate_instance(self, seed: bytes, track: Track) -> VectorSearchInstance:
        """Plant clusters of related codes, then index them with a mismatched LSH hash.

        Two decisions worth stating, both learned the hard way:

        * **Uniformly random codes are the degenerate case.** In 256-bit Hamming space
          random codes concentrate hard around distance 128, no query has meaningfully
          near neighbours, every index returns the same noise and there is nothing to
          compete over. So codes are drawn in clusters: a cluster centre plus sparse
          flips inside a per-cluster mask, with cluster radii spanning a wide range.
        * **The index must not be the generative clustering.** When the cells *are* the
          planted clusters, one probe finds everything, more probes change nothing, and
          the competition is dead. The index here is an independent LSH signature, so a
          cluster straddles many cells and the neighbours of a query really are spread
          out.
        """
        n = int(track.params["n"])
        num_queries = int(track.params["queries"])
        cell_size = int(track.params["cell_size"])
        hash_bits = int(track.params["hash_bits"])
        clusters = int(track.params["clusters"])
        query_noise = int(track.params["query_noise"])

        centre_rng = generator(derive(seed, "centres"))
        code_rng = generator(derive(seed, "codes"))
        hash_rng = generator(derive(seed, "hash"))
        query_rng = generator(derive(seed, "queries"))

        def words(rng, shape) -> np.ndarray:
            return rng.integers(0, 1 << 63, size=shape, dtype=np.int64).view(np.uint64)

        # Cluster centres, in groups around a shared parent so that some clusters are
        # genuinely close to one another and their members interleave.
        group = 8
        parents = words(centre_rng, (-(-clusters // group), CODE_WORDS))
        centre_noise = (
            words(centre_rng, (clusters, CODE_WORDS))
            & words(centre_rng, (clusters, CODE_WORDS))
            & words(centre_rng, (clusters, CODE_WORDS))
        )
        centres = np.repeat(parents, group, axis=0)[:clusters] ^ centre_noise

        # Per-cluster flip masks at three densities, so cluster radii span a wide range:
        # ANDing j independent uniform words leaves each bit set with probability 2^-j.
        pool = [words(centre_rng, (clusters, CODE_WORDS))]
        for _ in range(4):
            pool.append(pool[-1] & words(centre_rng, (clusters, CODE_WORDS)))
        level = centre_rng.integers(0, 3, size=clusters)
        masks = np.empty((clusters, CODE_WORDS), dtype=np.uint64)
        for index, depth in enumerate((1, 2, 4)):
            masks[level == index] = pool[depth][level == index]

        per_cluster = n // clusters
        assignment = np.repeat(np.arange(clusters), per_cluster)
        total = assignment.shape[0]
        codes = centres[assignment] ^ (words(code_rng, (total, CODE_WORDS)) & masks[assignment])

        # The LSH hash: each bit is the sign of (bits inside a plus-mask) minus (bits
        # inside a disjoint minus-mask). Integral, and computed with popcounts alone.
        plus = words(hash_rng, (hash_bits, CODE_WORDS)) & words(hash_rng, (hash_bits, CODE_WORDS))
        minus = (
            words(hash_rng, (hash_bits, CODE_WORDS))
            & words(hash_rng, (hash_bits, CODE_WORDS))
            & ~plus
        )

        shell = VectorSearchInstance(
            codes=codes,
            queries=codes[:1],
            hash_plus=plus,
            hash_minus=minus,
            cell_first_signature=np.zeros(1, dtype=np.int64),
            cell_size=cell_size,
            k=int(track.params["k"]),
            nprobe=int(track.params["nprobe"]),
        )
        signature_values = signatures(shell, projections(shell, codes))
        order = np.argsort(signature_values, kind="stable")
        codes = codes[order]
        signature_values = signature_values[order]

        # Equal-sized contiguous cells cut out of the signature ordering. Balanced by
        # construction, which matters: with ragged cells a probing rule can look better
        # merely by landing in bigger cells, and the comparison stops being equal-cost.
        num_cells = total // cell_size
        cell_first_signature = signature_values[: num_cells * cell_size : cell_size].copy()

        # Queries are near-duplicates of base codes, so each really does have close
        # neighbours; the noise depth sets how close.
        picked = query_rng.integers(0, total, size=num_queries)
        noise = words(query_rng, (num_queries, CODE_WORDS))
        for _ in range(query_noise - 1):
            noise &= words(query_rng, (num_queries, CODE_WORDS))
        queries = codes[picked] ^ noise

        return VectorSearchInstance(
            codes=codes,
            queries=queries,
            hash_plus=plus,
            hash_minus=minus,
            cell_first_signature=cell_first_signature,
            cell_size=cell_size,
            k=int(track.params["k"]),
            nprobe=int(track.params["nprobe"]),
        )

    def verify(self, instance: VectorSearchInstance, solution) -> Verdict:
        try:
            self._as_plan(instance, solution)
        except ValueError as exc:
            return Verdict.reject(str(exc))
        return Verdict.ok()

    def score(self, instance: VectorSearchInstance, solution) -> float:
        """Mean Hamming distance of the neighbours the plan finds. Lower is better.

        **The referee does the scanning**, which is the mechanism, not an implementation
        detail. Every plan names exactly `nprobe` distinct cells and every cell holds
        `cell_size` codes, so every submission is charged the same candidate budget and
        the only difference between two scores is which cells were named.
        """
        plan = self._as_plan(instance, solution)
        total = 0.0
        for index in range(instance.num_queries):
            chosen = scan_cells(instance, [int(c) for c in plan[index]], instance.queries[index])
            total += float(hamming(instance.codes[chosen], instance.queries[index]).sum())
        return total / (instance.num_queries * instance.k)

    def baseline(self, instance: VectorSearchInstance) -> np.ndarray:
        """Step-wise multi-probe LSH: probe the query's cell, then flip bits in order.

        The textbook rule, and the one every introduction to multi-probe LSH starts
        from. It is not a straw man — it uses the whole index correctly — it simply
        decides *which* cells to probe without looking at the query.
        """
        order_keys = np.tile(
            np.arange(instance.num_hash_bits, dtype=np.int64), (instance.num_queries, 1)
        )
        return plan_from_order_keys(instance, order_keys)

    def describe_instance(self, instance: VectorSearchInstance) -> dict:
        return {
            "n": instance.n,
            "queries": instance.num_queries,
            "k": instance.k,
            "cells": instance.num_cells,
            "nprobe": instance.nprobe,
        }

    @staticmethod
    def _as_plan(instance: VectorSearchInstance, solution) -> np.ndarray:
        """Normalise a submission into a `(num_queries, nprobe)` array of distinct cells."""
        if solution is None:
            raise ValueError("solution is None")
        if isinstance(solution, (str, bytes, int, float, bool)):
            raise ValueError(
                f"solution must be a ({instance.num_queries}, {instance.nprobe}) array of cell ids"
            )

        try:
            array = np.asarray(solution)
        except Exception as exc:  # noqa: BLE001 - attacker-controlled input
            raise ValueError(f"solution could not be read as an array: {exc}") from None

        # dtype.kind, not np.issubdtype(..., np.number): timedelta64 is a subclass of
        # signedinteger and would pass that test, then raise on the integrality check.
        if array.dtype.kind not in "biuf":
            raise ValueError(f"solution must be numeric, got dtype {array.dtype}")
        if array.ndim != 2 or array.shape != (instance.num_queries, instance.nprobe):
            raise ValueError(
                f"solution must have shape ({instance.num_queries}, {instance.nprobe}), "
                f"got shape {array.shape}"
            )
        if array.dtype.kind == "f" and not np.all(np.isfinite(array)):
            raise ValueError("solution contains NaN or infinity")
        if not np.all(array == np.floor(array)):
            raise ValueError("cell ids must be integers")
        # Range-checked before the cast: a uint64 near its maximum wraps into range.
        if array.min() < 0 or array.max() >= instance.num_cells:
            raise ValueError(f"cell ids must lie in [0, {instance.num_cells})")
        ids = array.astype(np.int64)
        # Distinctness is the budget. A plan that names the same cell twice would be
        # scanning fewer candidates than everyone else — harmless to its own score, but
        # it breaks the equal-cost comparison the format exists to guarantee, so it is
        # rejected rather than quietly allowed.
        ordered = np.sort(ids, axis=1)
        if np.any(ordered[:, 1:] == ordered[:, :-1]):
            raise ValueError(f"each row must name {instance.nprobe} distinct cells")
        return ids


def stronger_solver(instance: VectorSearchInstance) -> np.ndarray:
    """Query-directed multi-probe LSH: flip the least confident hash bits first.

    Not shipped to miners. The only difference from the baseline is the order in which
    the cells are chosen: a signature bit whose projection is close to zero is the one
    most likely to have come out the other way for a true neighbour, so flipping it
    reaches the cell most likely to hold one. This is the central idea of Lv et al.'s
    multi-probe LSH.

    Under the plan format this is the *only* kind of thing a submission can do, which is
    the point. Both solvers name `nprobe` cells and the referee scans them identically,
    so the margin between them is attributable to the choice and to nothing else.
    """
    projected = projections(instance, instance.queries)
    return plan_from_order_keys(instance, np.abs(projected))
