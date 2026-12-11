"""Starter submission for the influence maximisation competition.

Copy this file, improve `solve`, submit it. A submission is a Python file defining a
callable `solve(instance)` that returns the seed set.

What you get
------------
`instance` has:

    instance.n              number of nodes
    instance.k              how many seeds you may pick
    instance.edges          (m, 2) int64 array of directed edges, u -> v
    instance.probs          (m,) float64 activation probability per edge
    instance.out_neighbours tuple of n int64 arrays: out-neighbours of each node
    instance.out_probs      tuple of n float64 arrays, aligned with out_neighbours
    instance.in_degree      (n,) int64
    instance.samples        the fixed live-edge graphs, see below
    instance.family         "weighted_cascade", "preferential_attachment" or "communities"

`instance.samples` is a tuple of pre-sampled live-edge graphs. Sample `r` is a tuple of
`n` tuples: `instance.samples[r][u]` lists the nodes `u` activates in that sample. Your
score is the mean, over those samples, of the number of nodes reachable from your seed
set. That is the whole objective, it is fully visible to you, and it does not change
between runs — do not run your own Monte Carlo and hope it matches.

What you return
---------------
At most `instance.k` distinct node indices, as a list or 1-D array. Fewer is allowed
(and always worse). Duplicates, out-of-range indices, more than `k` seeds, or anything
non-integer are rejected outright.

Higher is better.

Where to go from here
---------------------
The objective is monotone and submodular over a fixed sample set, so plain greedy gets
within `1 - 1/e` of optimal — and because the samples are fixed, greedy on them is exact
rather than noisy. The published accelerations are CELF (Leskovec et al., 2007), CELF++
(Goyal, Lu & Lakshmanan, 2011) and reverse-reachable sketches such as TIM/IMM (Tang,
Xiao & Shi, 2014). The real competition is doing that within the time limit.
"""

from __future__ import annotations

import numpy as np


def solve(instance) -> np.ndarray:
    """DegreeDiscount (Chen, Wang & Yang, 2009).

    Pick the highest out-degree node, then discount every node it points at by the part
    of its degree that the chosen seed already covers, and repeat.
    """
    n, k = instance.n, instance.k
    out_degree = np.array([nb.size for nb in instance.out_neighbours], dtype=np.float64)
    mean_p = np.array(
        [float(pr.mean()) if pr.size else 0.0 for pr in instance.out_probs], dtype=np.float64
    )

    discounted = out_degree.copy()
    covered = np.zeros(n, dtype=np.float64)
    taken = np.zeros(n, dtype=bool)
    chosen: list[int] = []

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
