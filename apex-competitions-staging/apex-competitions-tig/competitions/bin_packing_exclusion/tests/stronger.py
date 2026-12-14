"""A deliberately stronger solver, used ONLY to measure headroom locally.

NOT shipped to miners and NOT part of either image. It is submission-shaped (`solve(observation)`)
so `tests/run_local.py` can drive it through the same path as a real submission, and it sees
exactly what a miner sees — the observation and nothing else.

Best-fill construction with exact-completion lookahead, then bin elimination. The reference
solver's weakness is not its search budget, it is its construction rule: first-fit-decreasing
places each item in the first bin with room, which on a Falkenauer instance means pairing each
large item with the largest partner that fits and stranding the third. No amount of extra
first-fit finds the exact triples, because first-fit never asks the question. This asks it.
"""

from __future__ import annotations

import numpy as np

PARTNER_CANDIDATES = 14
MAX_FILL_STEPS = 6
MAX_ELIMINATION_ROUNDS = 40


def _exact_pair(sizes, conflicts, candidates, need, blocked):
    by_size: dict[int, list[int]] = {}
    for item in candidates:
        by_size.setdefault(int(sizes[item]), []).append(item)
    for item in candidates:
        for partner in by_size.get(need - int(sizes[item]), ()):
            if partner == item or blocked[partner]:
                continue
            if not conflicts[item, partner]:
                return item, partner
    return None


def solve(observation: dict) -> list[int]:
    sizes = np.asarray(observation["sizes"], dtype=np.int64)
    capacity = int(observation["capacity"])
    n = int(observation["num_items"])
    conflicts = np.zeros((n, n), dtype=bool)
    for u, v in observation["conflicts"]:
        conflicts[u, v] = True
        conflicts[v, u] = True

    items: list[list[int]] = []
    load: list[int] = []
    blocked: list[np.ndarray] = []

    def open_bin():
        items.append([])
        load.append(0)
        blocked.append(np.zeros(n, dtype=bool))
        return len(items) - 1

    def place(item, b):
        items[b].append(item)
        load[b] += int(sizes[item])
        blocked[b] |= conflicts[item]

    def remove(item, b):
        items[b].remove(item)
        load[b] -= int(sizes[item])
        mask = np.zeros(n, dtype=bool)
        for other in items[b]:
            mask |= conflicts[other]
        blocked[b] = mask

    def fits(item, b):
        return load[b] + int(sizes[item]) <= capacity and not blocked[b][item]

    remaining = sorted(range(n), key=lambda i: (-int(sizes[i]), i))
    placed = np.zeros(n, dtype=bool)

    while remaining:
        first = remaining.pop(0)
        b = open_bin()
        place(first, b)
        placed[first] = True

        for _ in range(MAX_FILL_STEPS):
            need = capacity - load[b]
            mask = blocked[b]
            candidates = [i for i in remaining if int(sizes[i]) <= need and not mask[i]]
            if not candidates:
                break

            pair = _exact_pair(sizes, conflicts, candidates, need, mask)
            if pair is not None:
                for item in pair:
                    place(item, b)
                    placed[item] = True
                remaining = [i for i in remaining if not placed[i]]
                break

            found = None
            for partner in candidates[:PARTNER_CANDIDATES]:
                rest_need = need - int(sizes[partner])
                rest = [
                    i for i in candidates
                    if i != partner and int(sizes[i]) <= rest_need and not conflicts[partner, i]
                ]
                tail = _exact_pair(sizes, conflicts, rest, rest_need, mask | conflicts[partner])
                if tail is not None:
                    found = (partner, *tail)
                    break
            if found is not None:
                for item in found:
                    place(item, b)
                    placed[item] = True
                remaining = [i for i in remaining if not placed[i]]
                break

            take = candidates[0]
            place(take, b)
            placed[take] = True
            remaining.remove(take)

    for _ in range(MAX_ELIMINATION_ROUNDS):
        if len(items) < 2:
            break
        target = min(range(len(items)), key=lambda x: load[x])
        moved = []
        ok = True
        for item in sorted(list(items[target]), key=lambda i: -int(sizes[i])):
            remove(item, target)
            for other in range(len(items)):
                if other != target and fits(item, other):
                    place(item, other)
                    moved.append((item, other))
                    break
            else:
                place(item, target)
                for done_item, done_bin in moved:
                    remove(done_item, done_bin)
                    place(done_item, target)
                ok = False
                break
        if not ok:
            break
        keep = [b for b in range(len(items)) if items[b]]
        items[:] = [items[b] for b in keep]
        load[:] = [load[b] for b in keep]
        blocked[:] = [blocked[b] for b in keep]

    assignment = [0] * n
    for b, members in enumerate(items):
        for item in members:
            assignment[item] = b
    return assignment
