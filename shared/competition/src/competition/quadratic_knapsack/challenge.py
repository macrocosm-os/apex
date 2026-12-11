"""Quadratic knapsack — the reference port, and the template for the others.

Choose a subset of items maximising total value under a weight budget, where value is
not additive: selecting two items together pays an interaction bonus on top of their
individual values. That quadratic term is what makes the problem hard. Greedy
value-density, which is near-optimal on the linear knapsack, leaves a lot on the table
here because it cannot see the bonuses it forgoes.

Provenance: the problem is the Quadratic Knapsack Problem (Gallo, Hammer & Simeone,
1980), featured as a challenge on The Innovation Game (tig-foundation/tig-monorepo,
challenge c004, MIT licensed). Instance generation follows the standard Billionnet &
Soutif scheme — uniform weights and values, interaction matrix at a controlled density,
capacity a fixed fraction of total weight — rather than copying TIG's generator, so the
instances are ours while the problem is theirs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..openkit import Challenge, Track, Verdict
from ..openkit.rng import derive, generator


@dataclass(frozen=True)
class QKPInstance:
    weights: np.ndarray  # (n,) int64
    values: np.ndarray  # (n,) int64, the linear term
    interactions: np.ndarray  # (n, n) int64, symmetric, zero diagonal
    capacity: int

    @property
    def n(self) -> int:
        return int(self.weights.shape[0])


class QuadraticKnapsack(Challenge):
    name = "quadratic_knapsack"
    summary = "Quadratic knapsack"
    provenance = (
        "Quadratic Knapsack Problem (Gallo, Hammer & Simeone 1980); featured as TIG "
        "challenge c004 (tig-foundation/tig-monorepo, MIT). Instances generated with the "
        "Billionnet & Soutif scheme."
    )
    higher_is_better = True

    @property
    def tracks(self) -> list[Track]:
        return [
            Track(
                name="n200-d25",
                params={"n": 200, "density": 0.25, "capacity_ratio": 0.5},
                description="200 items, 25% interaction density. The warm-up tier.",
            ),
            Track(
                name="n500-d50",
                params={"n": 500, "density": 0.50, "capacity_ratio": 0.5},
                description="500 items at half density, where greedy starts to hurt.",
            ),
            Track(
                name="n1000-d10",
                params={"n": 1000, "density": 0.10, "capacity_ratio": 0.3},
                description=(
                    "1000 items, sparse interactions, tight budget. The hard tier: with "
                    "few pairs interacting, value concentrates in clusters of items that "
                    "pay off together, and a density heuristic that averages interactions "
                    "cannot see them."
                ),
            ),
        ]

    def generate_instance(self, seed: bytes, track: Track) -> QKPInstance:
        n = int(track.params["n"])
        density = float(track.params["density"])
        capacity_ratio = float(track.params["capacity_ratio"])

        # Separate sub-seeds per structure, so changing how interactions are drawn does
        # not also change the weights of every historical instance.
        w_rng = generator(derive(seed, "weights"))
        v_rng = generator(derive(seed, "values"))
        i_rng = generator(derive(seed, "interactions"))

        weights = w_rng.integers(1, 101, size=n, dtype=np.int64)
        values = v_rng.integers(1, 101, size=n, dtype=np.int64)

        # Symmetric interaction matrix: draw the upper triangle, mirror it, clear the
        # diagonal so an item never pays a bonus with itself.
        upper = i_rng.integers(1, 101, size=(n, n), dtype=np.int64)
        mask = i_rng.random((n, n)) < density
        upper = np.triu(upper * mask, k=1)
        interactions = upper + upper.T

        capacity = int(capacity_ratio * weights.sum())
        return QKPInstance(weights=weights, values=values, interactions=interactions, capacity=capacity)

    def verify(self, instance: QKPInstance, solution) -> Verdict:
        """Accept a 0/1 selection vector or a list of selected indices.

        Both forms are accepted because both are natural to write, and rejecting a
        correct answer over its encoding wastes a miner's submission fee. Everything
        else is rejected with a reason.
        """
        try:
            selection = self._as_selection(instance, solution)
        except ValueError as exc:
            return Verdict.reject(str(exc))

        weight = int(instance.weights[selection].sum()) if selection.size else 0
        if weight > instance.capacity:
            return Verdict.reject(f"over capacity: weight {weight} > {instance.capacity}")
        return Verdict.ok()

    def score(self, instance: QKPInstance, solution) -> float:
        selection = self._as_selection(instance, solution)
        if selection.size == 0:
            return 0.0
        linear = int(instance.values[selection].sum())
        sub = instance.interactions[np.ix_(selection, selection)]
        # Halved: the symmetric matrix counts each unordered pair twice.
        quadratic = int(sub.sum()) // 2
        return float(linear + quadratic)

    def baseline(self, instance: QKPInstance) -> np.ndarray:
        """Greedy by value density, including a one-pass estimate of interaction value.

        Deliberately a real algorithm rather than a straw man. A baseline that ignores
        the quadratic term entirely would be beaten by any miner who noticed it existed,
        the board would top out in a day, and the competition would teach us nothing.
        """
        potential = instance.values.astype(np.float64) + instance.interactions.sum(axis=1) / max(
            1, instance.n - 1
        )
        density = potential / instance.weights
        order = np.argsort(-density)

        chosen: list[int] = []
        remaining = instance.capacity
        for idx in order:
            w = int(instance.weights[idx])
            if w <= remaining:
                chosen.append(int(idx))
                remaining -= w
        return np.array(sorted(chosen), dtype=np.int64)

    def describe_instance(self, instance: QKPInstance) -> dict:
        return {
            "n": instance.n,
            "capacity": instance.capacity,
            "total_weight": int(instance.weights.sum()),
        }

    @staticmethod
    def _as_selection(instance: QKPInstance, solution) -> np.ndarray:
        """Normalise a submission into a sorted array of unique selected indices."""
        if solution is None:
            raise ValueError("solution is None")
        if isinstance(solution, (str, bytes, int, float, bool)):
            raise ValueError(f"solution must be a sequence, got {type(solution).__name__}")

        # np.asarray itself raises on a ragged nested list, and quietly produces a 0-d
        # object array from a generator, so the conversion is guarded too.
        try:
            array = np.asarray(solution)
        except Exception as exc:  # noqa: BLE001 - attacker-controlled input
            raise ValueError(f"solution could not be read as an array: {exc}") from None

        # dtype.kind, not np.issubdtype(..., np.number). timedelta64 is a subclass of
        # signedinteger and so passes the issubdtype test, then raises on np.floor
        # below — a hostile submission surfacing as what reads like a platform fault.
        # "biuf" is bool, signed, unsigned, float: everything this solution may be.
        if array.dtype.kind not in "biuf":
            raise ValueError(f"solution must be numeric, got dtype {array.dtype}")
        if array.ndim != 1:
            raise ValueError(f"solution must be 1-D, got shape {array.shape}")
        if array.size == 0:
            return np.array([], dtype=np.int64)
        if array.dtype.kind == "f" and not np.all(np.isfinite(array)):
            raise ValueError("solution contains NaN or infinity")

        # A 0/1 vector of exactly n entries is a mask; anything else is an index list.
        unique = np.unique(array)
        if array.size == instance.n and np.all(np.isin(unique, (0, 1))):
            return np.flatnonzero(array.astype(np.int64)).astype(np.int64)

        if not np.all(array == np.floor(array)):
            raise ValueError("index list must contain integers")
        # Range-check BEFORE astype. A uint64 near its maximum wraps silently into a
        # valid-looking int64 index, so checking after the cast would admit it.
        if array.min() < 0 or array.max() >= instance.n:
            raise ValueError(f"index out of range [0, {instance.n})")
        indices = array.astype(np.int64)
        if indices.size != np.unique(indices).size:
            raise ValueError("index list contains duplicates")
        return np.sort(indices)


def stronger_solver(instance: QKPInstance) -> np.ndarray:
    """Greedy start, then local search — the competition's own proof of headroom.

    Not shipped to miners. It exists so `audit` can show the baseline is beatable by a
    clear margin; if this cannot beat the baseline, the competition is miscalibrated and
    should not be deployed.
    """
    challenge = QuadraticKnapsack()
    selected = set(int(i) for i in challenge.baseline(instance))
    weights, values, interactions = instance.weights, instance.values, instance.interactions

    def marginal(idx: int, members: set[int]) -> float:
        others = list(members - {idx})
        bonus = float(interactions[idx, others].sum()) if others else 0.0
        return float(values[idx]) + bonus

    used = int(weights[list(selected)].sum()) if selected else 0

    # Add anything that fits and pays, then try swaps that free weight for a better item.
    for _ in range(3):
        improved = False

        candidates = sorted(
            (i for i in range(instance.n) if i not in selected and weights[i] <= instance.capacity - used),
            key=lambda i: -marginal(i, selected) / float(weights[i]),
        )
        for idx in candidates:
            w = int(weights[idx])
            if w <= instance.capacity - used and marginal(idx, selected) > 0:
                selected.add(idx)
                used += w
                improved = True

        for out in sorted(selected, key=lambda i: marginal(i, selected) / float(weights[i]))[:20]:
            gain_out = marginal(out, selected)
            freed = used - int(weights[out])
            best_in, best_gain = None, gain_out
            for cand in range(instance.n):
                if cand in selected:
                    continue
                if freed + int(weights[cand]) > instance.capacity:
                    continue
                gain_in = marginal(cand, selected - {out})
                if gain_in > best_gain:
                    best_in, best_gain = cand, gain_in
            if best_in is not None:
                selected.discard(out)
                selected.add(best_in)
                used = freed + int(weights[best_in])
                improved = True

        if not improved:
            break

    return np.array(sorted(selected), dtype=np.int64)
