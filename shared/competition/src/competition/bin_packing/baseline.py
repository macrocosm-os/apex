"""Starter submission for `bin_packing`.

Copy this file, improve `solve`, submit it. The referee imports your file and calls
`solve(instance)` once per instance, so the module must define a callable named `solve`.

What you get:

    instance.n                  int    number of items
    instance.capacity           int    every bin holds at most this much
    instance.sizes              (n,) int64, each <= capacity
    instance.conflicts          (n, n) bool, symmetric, zero diagonal
    instance.conflict_ptr       (n + 1,) int64 CSR offsets
    instance.conflict_nodes     int64, the neighbour lists the offsets index into
    instance.conflicts_with(i)  the items that may not share a bin with item i

What you return: an `(n,)` array of bin indices, one per item. Bin indices live in
`[0, n)` and need not be contiguous — your score is the number of *distinct* bins you
used. **Lower is better.**

A packing is INFEASIBLE, and scores nothing at all, if any bin's contents exceed
`capacity`, or if two conflicting items share a bin. There is no partial credit: an
answer that overfills one bin is worth exactly as much as no answer. Note also that
because you must give a bin for every item, there is no way to leave an item unplaced —
an array of the wrong length is rejected outright.

The safe fallback, always feasible, is `np.arange(n)`: every item in its own bin. It
scores `n` and is terrible. Everything above that you have to earn.

This starter is the shipped baseline: conflict-aware first-fit-decreasing, then two
passes that try to empty the least-full bin by rehoming its items. FFD is an
11/9-approximation on the unconstrained problem and is the right thing to compare
against, so read it before you replace it.

Where the room is, and on these instances it is large:

  * The sizes are **Falkenauer triplets**: they were generated in groups of three that
    fill a bin exactly, so a perfect packing with zero slack exists and uses `n/3` bins.
    FFD typically needs about `1.17 * n/3`. The whole gap is there.
  * FFD's weakness is its *construction rule*, not its budget. It puts each item in the
    first bin with room, which pairs every large item with the largest partner that fits
    and strands the third. Re-running FFD from perturbed orderings is almost free and
    buys almost nothing — measured at 40 restarts it recovers one or two bins out of
    ninety. Do not spend your time there.
  * What works is asking a different question: for each new bin, take the largest
    unplaced item and then **search for a combination that closes the bin exactly**. A
    pair summing to the remaining space is cheap to find with a size-indexed lookup.
  * On the conflict tracks an exact completion may be forbidden, so you need the second
    best one and you need to know when to stop looking. On `triplet-exclusion-450` no
    bin may hold two items of the same class at all, which means a bin's three items
    must come from three different classes — plan the class mix, not just the sizes.
  * Ejection chains are the standard next step: when an item has nowhere to go, evict a
    smaller item from another bin to make room and carry the evicted one along.

Whatever you write must finish inside the per-instance time limit on the competition
page; an answer that arrives late scores the same as no answer at all.
"""

from __future__ import annotations

import numpy as np

#: How many times to try emptying the least-full bin. Raising it does not help much —
#: see the note above about where the room actually is.
ELIMINATION_PASSES = 2


def _fits(instance, item: int, load: int, blocked: np.ndarray) -> bool:
    return load + int(instance.sizes[item]) <= instance.capacity and not blocked[item]


def solve(instance) -> np.ndarray:
    """Conflict-aware first-fit-decreasing, then bounded bin elimination."""
    n = instance.n
    items: list[list[int]] = []
    load: list[int] = []
    # blocked[b] is the union of the conflict rows of bin b's members, so "may this item
    # join this bin" is one lookup instead of a scan over the bin's contents.
    blocked: list[np.ndarray] = []

    for item in np.argsort(-instance.sizes, kind="stable"):
        item = int(item)
        for b in range(len(items)):
            if _fits(instance, item, load[b], blocked[b]):
                items[b].append(item)
                load[b] += int(instance.sizes[item])
                blocked[b] = blocked[b] | instance.conflicts[item]
                break
        else:
            items.append([item])
            load.append(int(instance.sizes[item]))
            blocked.append(instance.conflicts[item].copy())

    for _ in range(ELIMINATION_PASSES):
        if len(items) < 2:
            break
        target = min(range(len(items)), key=lambda b: load[b])
        members = sorted(items[target], key=lambda i: -int(instance.sizes[i]))
        plan: list[tuple[int, int]] = []
        # Simulated first, applied only if every item finds a home: a half-emptied bin is
        # strictly worse than the bin it came from.
        trial_load = list(load)
        trial_blocked = [m.copy() for m in blocked]
        trial_load[target] = 0
        ok = True
        for item in members:
            for b in range(len(items)):
                if b != target and _fits(instance, item, trial_load[b], trial_blocked[b]):
                    trial_load[b] += int(instance.sizes[item])
                    trial_blocked[b] = trial_blocked[b] | instance.conflicts[item]
                    plan.append((item, b))
                    break
            else:
                ok = False
                break
        if not ok:
            break
        for item, b in plan:
            items[b].append(item)
        items.pop(target)
        load = [sum(int(instance.sizes[i]) for i in group) for group in items]
        blocked = [
            np.logical_or.reduce([instance.conflicts[i] for i in group]) for group in items
        ]

    assignment = np.zeros(n, dtype=np.int64)
    for b, group in enumerate(items):
        for item in group:
            assignment[item] = b
    return assignment
