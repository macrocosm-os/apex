# Adversarial submission set

Measured on the full 200-task fixture (seed 12345), against a baseline of **0.9394**:

| submission | raw_score | scored |
|---|---|---|
| empty, constant (all cell 0), wrong shape, malformed, NaN, duplicate cells, out of range, string, 1-D, raises | 0.0000 | 0/200 |
| random plan | 0.7280 | 198/200 |
| fixed "first `nprobe` cells" plan | 0.6886 | 200/200 |

Nothing crashed the referee. "Duplicate cells" scores 0.0000 because a row that names the
same cell twice would scan fewer candidates than everyone else, which breaks the equal-cost
comparison the plan format exists to guarantee; it is rejected rather than quietly allowed.
The random plan loses 2 tasks for the same reason, where its arithmetic happened to collide
on an instance with few cells.

**The random and fixed plans scoring 0.69–0.73 is not acceptable** and is discussed in
`HANDOFF.md` §5 under "Degenerate solutions", together with why it was not papered over.

`stronger.py` holds three non-shipped probes: `solve_heuristic` (a genuine probing
improvement), `solve_sampled` (a 2% self-scan) and `solve` (the exact brute-force oracle).
The gap between the first and the other two is the reason this competition is not
recommended for onboarding — see `HANDOFF.md` §4.
