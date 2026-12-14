"""Baseline submission for set_cover_staircase.

Chvatal's greedy heuristic with a redundancy post-pass: repeatedly take the set with the
best weight-per-newly-covered-element, then drop any set the rest of the cover has made
unnecessary. It is the textbook ln(n)-approximation and a working, scoring submission — it
is not a strong one.

Where the room is:

  * Greedy commits. It takes a set because the set is a bargain at the moment it is weighed,
    and never reconsiders — even once the elements that made it a bargain are covered twice
    over. The move it lacks is destructive: take something out, forbid it, re-cover what
    that exposed, keep the result if it is cheaper.
  * The density rule has a free parameter. `weight / new_count ** alpha` at alpha = 1 is
    plain greedy; neighbouring exponents cost almost nothing to try and reliably pick up a
    few percent.
  * Pruning is cheap and strictly helps. Do it after every repair, not once at the end.
  * Check coverage yourself before returning. An incomplete cover scores zero on that task,
    which is strictly worse than an expensive complete one.

Copy this file, beat it locally against the fixture, then submit.
"""

from __future__ import annotations


def solve(observation: dict) -> list[int]:
    """Choose the set indices that make up your cover.

    observation:
        num_elements  int               elements are 0 .. num_elements-1
        weights       list[int]         weight of each set, strictly positive
        sets          list[list[int]]   the elements each set contains

    Returns the indices of the chosen sets (a 0/1 indicator list over all sets is also
    accepted). The union must be the whole universe; total weight is the objective and less
    is better.
    """
    num_elements = int(observation["num_elements"])
    weights = [float(w) for w in observation["weights"]]
    sets = [list(s) for s in observation["sets"]]

    covered = [False] * num_elements
    remaining = num_elements
    available = [True] * len(sets)
    chosen: list[int] = []

    while remaining > 0:
        best_index = -1
        best_ratio = float("inf")
        for i, members in enumerate(sets):
            if not available[i]:
                continue
            new_count = 0
            for element in members:
                if not covered[element]:
                    new_count += 1
            if new_count == 0:
                available[i] = False
                continue
            ratio = weights[i] / new_count
            if ratio < best_ratio:
                best_ratio, best_index = ratio, i
        if best_index < 0:
            break  # nothing left that helps
        available[best_index] = False
        chosen.append(best_index)
        for element in sets[best_index]:
            if not covered[element]:
                covered[element] = True
                remaining -= 1

    return _prune(chosen, sets, weights, num_elements)


def _prune(chosen: list[int], sets, weights, num_elements: int) -> list[int]:
    """Drop sets the rest of the cover already makes unnecessary, dearest first."""
    counts = [0] * num_elements
    for i in chosen:
        for element in sets[i]:
            counts[element] += 1

    keep = list(chosen)
    for i in sorted(chosen, key=lambda i: -weights[i]):
        if all(counts[element] > 1 for element in sets[i]):
            for element in sets[i]:
                counts[element] -= 1
            keep.remove(i)
    return sorted(keep)
