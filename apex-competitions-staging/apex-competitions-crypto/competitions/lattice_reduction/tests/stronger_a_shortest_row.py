"""Headroom probe, rung one: the shipped baseline's LLL, reporting the SHORTEST row instead
of b_0. Not shipped to miners.

Costs nothing extra — the rows are already computed. It measures the part of the gap that is
pure oversight rather than algorithm, and it is exactly where the reference reducer sits, so
this should land at a ratio of 1.0.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "player"))
from submission import _exact_lll, _float_lll  # noqa: E402


def solve(observation):
    reduced = _exact_lll(_float_lll([list(r) for r in observation["basis"]]))
    best, best_sq = None, None
    for row in reduced:
        if not any(row):
            continue
        sq = sum(int(x) * int(x) for x in row)
        if best_sq is None or sq < best_sq:
            best, best_sq = row, sq
    return [int(x) for x in best]
