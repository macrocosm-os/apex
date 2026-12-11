"""Starter submission for `set_cover`.

Copy this file, improve `solve`, submit it. The referee imports your file and calls
`solve(instance)` once per instance, so the module must define a callable named `solve`.

What you get:

    instance.num_elements      int    the universe is 0 .. num_elements - 1
    instance.num_sets          int
    instance.weights           (num_sets,) int64, strictly positive
    instance.sets_ptr          (num_sets + 1,) int64 CSR offsets
    instance.sets_elems        (total_memberships,) int64 element ids
    instance.members(i)        the elements of set i, as an int64 array

What you return: the indices of the sets you are buying — either a list/array of set
indices, or a 0/1 indicator array of length `num_sets`. Your score is the total weight
of the sets you chose. **Lower is better.**

Your selection must cover **every** element. A cover that misses even one element is
INFEASIBLE and scores nothing at all, so the empty selection is worthless here, unlike
in the knapsack competitions in this family. Check your answer before you submit it.

This starter is the shipped baseline: Chvatal's greedy heuristic run at three density
exponents, each followed by a redundancy-elimination pass, keeping the best of the
three. It is the number you have to beat, so read it before you replace it.

Where the room is, and it is real:

  * Greedy is a ln(n) approximation and these instances are built so that factor shows.
    Every one of them contains sets that are a bargain at the moment greedy weighs them
    and a liability once it has committed. The gap is not noise.
  * The move greedy does not have is **destructive**. Take a chosen set back out, forbid
    it, re-cover what that exposed, prune whatever the repair made redundant, and keep
    the result only if it is cheaper. One pass of that over your own cover is the single
    biggest win available.
  * Local repair is not enough on every instance. Some traps are a *chain*: dropping the
    last link leaves a scatter of elements that costs more to patch than the link did,
    so the cover only improves if you abandon the chain and rebuild from nothing with
    that link banned. Keep both moves.
  * Redundancy elimination is cheap and you should run it after every change, dearest
    set first. It is not optional — a repair almost always leaves something pointless
    behind.
  * Prefer incremental bookkeeping (a per-element coverage count) to recomputing
    coverage from scratch; the repair loop is where your time goes.

Whatever you write must finish inside the per-instance time limit on the competition
page; an answer that arrives late scores the same as no answer at all.
"""

from __future__ import annotations

import numpy as np

#: The density exponents tried. `weight / new_count ** alpha` at alpha = 1 is plain
#: Chvatal greedy; the neighbours are a cheap second and third opinion.
ALPHAS = (1.0, 0.9, 1.15)


def _new_counts(instance, covered: np.ndarray) -> np.ndarray:
    """Uncovered elements each set would bring in — every set at once, in one pass."""
    uncovered = (~covered[instance.sets_elems]).astype(np.int64)
    ptr = instance.sets_ptr
    counts = np.add.reduceat(uncovered, ptr[:-1])
    counts[np.diff(ptr) == 0] = 0
    return counts


def _greedy(instance, alpha: float) -> list[int]:
    covered = np.zeros(instance.num_elements, dtype=bool)
    available = np.ones(instance.num_sets, dtype=bool)
    weights = instance.weights.astype(np.float64)
    chosen: list[int] = []

    while not covered.all():
        counts = _new_counts(instance, covered)
        usable = available & (counts > 0)
        if not usable.any():
            break
        safe = np.where(usable, counts, 1).astype(np.float64)
        ratio = weights / (safe**alpha)
        ratio[~usable] = np.inf
        pick = int(np.argmin(ratio))
        chosen.append(pick)
        available[pick] = False
        covered[instance.members(pick)] = True
    return chosen


def _prune(instance, cover: list[int]) -> list[int]:
    """Drop sets the rest of the cover already makes unnecessary, dearest first."""
    counts = np.zeros(instance.num_elements, dtype=np.int64)
    for index in cover:
        counts[instance.members(index)] += 1
    keep = list(cover)
    for index in sorted(cover, key=lambda i: -int(instance.weights[i])):
        members = instance.members(index)
        if np.all(counts[members] > 1):
            counts[members] -= 1
            keep.remove(index)
    return keep


def solve(instance) -> np.ndarray:
    """Chvatal greedy at three density exponents, each pruned; the cheapest is kept."""
    best: list[int] | None = None
    best_weight = np.inf
    for alpha in ALPHAS:
        cover = _prune(instance, _greedy(instance, alpha))
        weight = float(instance.weights[cover].sum())
        if weight < best_weight:
            best, best_weight = cover, weight
    return np.sort(np.array(best if best else [], dtype=np.int64))
