# Adversarial submission set

Every submission driven by `tests/run_local.py` other than the baseline and the headroom
probe must score ~0 before this competition is onboarded, and none may crash the referee.

Measured on the full 200-task fixture (seed 12345), against a baseline of **0.4615**:

| submission | raw_score |
|---|---|
| empty, constant (all part 0), all part 1, short, malformed, NaN, out-of-range, string, 2-D, raises | 0.0000 |
| random balanced labels | 0.0063 |
| round-robin labels | 0.0063 |

"All part 0" and "all part 1" score 0.0000 because they breach the balance limit and are
rejected, which is what stops the trivial zero-cut answer. Random and round-robin labels are
balanced and valid; they score ~0.006 because the objective is reported below the
random-partition floor, which is exactly what they achieve.

`stronger.py` is the headroom probe — multi-start BFS with refinement to convergence. It is
**not** shipped to miners and is not in the player image.
