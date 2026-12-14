"""A deliberately stronger colouring solver, used only to measure headroom locally.

Not shipped to miners and not part of either image: it exists so `tests/run_local.py` can
show how much room sits above the shipped baseline and above the referee's DSATUR reference.
DSATUR for a starting point, then TabuCol (Hertz & de Werra, 1987) driven down one colour at
a time. Iteration caps are explicit arguments rather than wall-clock checks so the measured
headroom is a function of the inputs and the budget, and of nothing else.
"""

from __future__ import annotations

import hashlib

import numpy as np

#: Total tabu iterations a single instance may spend, across every k attempted.
TOTAL_BUDGET = 60_000
#: Cap on one k attempt, so a hopeless target cannot eat the whole budget.
PER_K_BUDGET = 12_000


def _neighbour_lists(n: int, edges: np.ndarray) -> list[np.ndarray]:
    out: list[list[int]] = [[] for _ in range(n)]
    for u, v in edges.tolist():
        out[u].append(v)
        out[v].append(u)
    return [np.array(nb, dtype=np.int64) for nb in out]


def _dsatur(n: int, neighbours: list[np.ndarray]) -> np.ndarray:
    degree = np.array([nb.size for nb in neighbours], dtype=np.int64)
    used = np.zeros((n, n), dtype=bool)
    saturation = np.zeros(n, dtype=np.int64)
    colours = np.full(n, -1, dtype=np.int64)
    uncoloured = np.ones(n, dtype=bool)
    for _ in range(n):
        candidates = np.flatnonzero(uncoloured)
        sat = saturation[candidates]
        best = candidates[sat == sat.max()]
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


def _conflict_counts(n: int, k: int, edges: np.ndarray, colours: np.ndarray) -> np.ndarray:
    gamma = np.zeros((n, k), dtype=np.int64)
    if edges.size:
        u, v = edges[:, 0], edges[:, 1]
        np.add.at(gamma, (u, colours[v]), 1)
        np.add.at(gamma, (v, colours[u]), 1)
    return gamma


def _tabucol(n, edges, neighbours, k, start, rng, max_iterations):
    """Search for a conflict-free k-colouring.

    Returns (colouring or None, iterations actually spent). The iteration count is returned
    so the caller can charge the budget for work done rather than for work allowed - charging
    the whole cap for an attempt that succeeded on its third move is how a budgeted search
    silently stops searching.
    """
    colours = np.clip(start, 0, k - 1).astype(np.int64)
    gamma = _conflict_counts(n, k, edges, colours)
    rows = np.arange(n)
    conflicts = int(gamma[rows, colours].sum()) // 2
    tabu = np.zeros((n, k), dtype=np.int64)
    best = conflicts

    it = 0
    for it in range(1, max_iterations + 1):
        if conflicts == 0:
            return colours, it
        clashing = np.flatnonzero(gamma[rows, colours] > 0)
        if clashing.size == 0:
            return colours, it
        current = gamma[clashing, colours[clashing]][:, None]
        delta = gamma[clashing] - current
        delta[np.arange(clashing.size), colours[clashing]] = 1 << 20
        banned = tabu[clashing] > it
        aspirate = (conflicts + delta) < best
        scored = np.where(banned & ~aspirate, 1 << 20, delta)
        floor = scored.min()
        if floor >= (1 << 20):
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
    return (colours, it) if conflicts == 0 else (None, it)


def solve(observation: dict, total_budget: int = TOTAL_BUDGET, per_k: int = PER_K_BUDGET) -> list[int]:
    n = int(observation["n"])
    edges = np.asarray(observation["edges"], dtype=np.int64).reshape(-1, 2)
    neighbours = _neighbour_lists(n, edges)

    best = _dsatur(n, neighbours)
    best_k = int(np.unique(best).size)

    digest = hashlib.blake2b(edges.tobytes() + str(n).encode(), digest_size=32).digest()
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(int.from_bytes(digest, "little"))))

    _, compact = np.unique(best, return_inverse=True)
    current = compact.astype(np.int64)

    budget = total_budget
    k = best_k - 1
    while k >= 1 and budget > 0:
        attempt = min(per_k, budget)
        start = np.where(current >= k, rng.integers(0, k, size=n), current)
        found, spent = _tabucol(n, edges, neighbours, k, start, rng, attempt)
        budget -= spent
        if found is None:
            break
        best, best_k, current = found.copy(), k, found.copy()
        k -= 1
    return best.tolist()
