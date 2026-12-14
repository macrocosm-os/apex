"""A deliberately stronger submission, used only to measure headroom locally.

NOT shipped to miners and not part of the player image. It is a submission-shaped
`solve(observation)` so `tests/run_local.py` can drive it exactly like any other entry.

Multi-start BFS ordering, each refined to convergence; best cut wins. The shipped baseline
commits to one ordering and never repairs it; this tries several roots and runs a
Fiduccia-Mattheyses style boundary sweep on each until no improving move remains, which is
the standard way the gross structure gets rescued when the first BFS root happened to sit
in an awkward place.

Deterministic without an RNG: the alternative roots are the highest-degree vertices in
index order. ROOTS and PASSES are the compute dials, sized to fit the referee's per-task
deadline on two cores, so the headroom measured is headroom a miner could actually realise.
"""

from __future__ import annotations

import numpy as np

ROOTS = 3
PASSES = 12


def _csr(observation: dict):
    n = int(observation["num_vertices"])
    nets = observation["nets"]
    ptr = np.zeros(len(nets) + 1, dtype=np.int64)
    flat: list[int] = []
    for i, net in enumerate(nets):
        flat.extend(net)
        ptr[i + 1] = len(flat)
    net_vertices = np.array(flat, dtype=np.int64)
    owner = np.repeat(np.arange(len(nets), dtype=np.int64), np.diff(ptr))
    order = np.argsort(net_vertices, kind="stable")
    vertex_nets = owner[order]
    counts = np.bincount(net_vertices, minlength=n).astype(np.int64)
    vertex_ptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(counts, out=vertex_ptr[1:])
    return {
        "num_vertices": n,
        "k": int(observation["k"]),
        "max_part_size": int(observation["max_part_size"]),
        "net_ptr": ptr,
        "net_vertices": net_vertices,
        "vertex_ptr": vertex_ptr,
        "vertex_nets": vertex_nets,
        "num_nets": len(nets),
    }


def _bfs_order(inst, start):
    n = inst["num_vertices"]
    vertex_ptr, vertex_nets = inst["vertex_ptr"], inst["vertex_nets"]
    net_ptr, net_vertices = inst["net_ptr"], inst["net_vertices"]
    seen = np.zeros(n, dtype=bool)
    order = np.empty(n, dtype=np.int64)
    filled = 0
    queue: list[int] = []
    head = 0
    next_unseen = 0
    while filled < n:
        if head >= len(queue):
            if filled == 0:
                root = int(start)
            else:
                while next_unseen < n and seen[next_unseen]:
                    next_unseen += 1
                if next_unseen >= n:
                    break
                root = next_unseen
            seen[root] = True
            order[filled] = root
            filled += 1
            queue.append(root)
        vertex = queue[head]
        head += 1
        for net in vertex_nets[vertex_ptr[vertex] : vertex_ptr[vertex + 1]]:
            for other in net_vertices[net_ptr[net] : net_ptr[net + 1]]:
                o = int(other)
                if not seen[o]:
                    seen[o] = True
                    order[filled] = o
                    filled += 1
                    queue.append(o)
    return order[:filled] if filled == n else np.concatenate([order[:filled], np.flatnonzero(~seen)])


def _cut(inst, parts):
    pin_part = parts[inst["net_vertices"]]
    owner = np.repeat(np.arange(inst["num_nets"], dtype=np.int64), np.diff(inst["net_ptr"]))
    same = owner[1:] == owner[:-1]
    diff = pin_part[1:] != pin_part[:-1]
    flags = np.zeros(inst["num_nets"], dtype=bool)
    np.logical_or.at(flags, owner[1:][same & diff], True)
    return int(flags.sum())


def _refine(inst, parts, passes):
    parts = np.asarray(parts, dtype=np.int64).copy()
    k = inst["k"]
    owner = np.repeat(np.arange(inst["num_nets"], dtype=np.int64), np.diff(inst["net_ptr"]))
    counts = np.zeros((inst["num_nets"], k), dtype=np.int64)
    np.add.at(counts, (owner, parts[inst["net_vertices"]]), 1)
    nonzero = (counts > 0).sum(axis=1)
    sizes = np.bincount(parts, minlength=k).astype(np.int64)
    limit = inst["max_part_size"]
    vertex_ptr, vertex_nets = inst["vertex_ptr"], inst["vertex_nets"]
    net_ptr, net_vertices = inst["net_ptr"], inst["net_vertices"]

    for _ in range(passes):
        cut = np.flatnonzero(nonzero > 1)
        if cut.size == 0:
            break
        boundary = np.unique(np.concatenate([net_vertices[net_ptr[c] : net_ptr[c + 1]] for c in cut]))
        moved = 0
        for vertex in boundary:
            v = int(vertex)
            source = int(parts[v])
            incident = vertex_nets[vertex_ptr[v] : vertex_ptr[v + 1]]
            best_target, best_gain = -1, 0
            for target in range(k):
                if target == source or sizes[target] + 1 > limit:
                    continue
                gain = 0
                for net in incident:
                    touched = nonzero[net]
                    after = touched - (1 if counts[net, source] == 1 else 0) + (1 if counts[net, target] == 0 else 0)
                    gain += (1 if touched > 1 else 0) - (1 if after > 1 else 0)
                if gain > best_gain:
                    best_target, best_gain = target, gain
            if best_target >= 0:
                for net in incident:
                    if counts[net, source] == 1:
                        nonzero[net] -= 1
                    counts[net, source] -= 1
                    if counts[net, best_target] == 0:
                        nonzero[net] += 1
                    counts[net, best_target] += 1
                parts[v] = best_target
                sizes[source] -= 1
                sizes[best_target] += 1
                moved += 1
        if moved == 0:
            break
    return parts


def _chunk(inst, order):
    n, k = inst["num_vertices"], inst["k"]
    parts = np.empty(n, dtype=np.int64)
    bounds = np.linspace(0, n, k + 1).astype(np.int64)
    for part in range(k):
        parts[order[bounds[part] : bounds[part + 1]]] = part
    return parts


def solve(observation: dict) -> list[int]:
    inst = _csr(observation)
    degree = np.diff(inst["vertex_ptr"])
    roots = np.argsort(-degree, kind="stable")[:ROOTS]

    best_parts, best_cut = None, None
    for root in roots:
        parts = _refine(inst, _chunk(inst, _bfs_order(inst, int(root))), PASSES)
        cut = _cut(inst, parts)
        if best_cut is None or cut < best_cut:
            best_parts, best_cut = parts, cut
    return best_parts.tolist()
