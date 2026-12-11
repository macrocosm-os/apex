"""Turning raw objective values into an Apex score.

`energy_arbitrage` sets the convention this follows: quality is the submission's
objective measured against the competition's own baseline on the same instance, so a
round whose instances happen to be easy does not inflate every score.

    quality = (mine - baseline) / (|baseline| + eps)

Two details that are easy to get wrong and expensive to get wrong:

* **Minimisation.** On a problem where lower wins, the sign flips. Handling that here
  once beats asking fifteen competition authors to remember it.
* **Clamping.** Quality is clamped to +/-10 before averaging. Without it, one instance
  whose baseline lands near zero produces an enormous ratio that dominates the mean,
  and a miner who finds such an instance can win the round on that instance alone.

`normalise` maps mean quality into 0-1 for `score_scale: normalized_0_1`. A submission
that merely ties the baseline scores 0.5, so the burn mechanism still reads a tie as
distinct from a failure. Competitions onboarded through the spec path may instead report
mean quality unchanged under `score_scale: raw`.
"""

from __future__ import annotations

import math

EPS = 1e-9
QUALITY_CLAMP = 10.0


def quality(mine: float, baseline: float, higher_is_better: bool = True) -> float:
    """Relative improvement of one solution over the baseline on one instance."""
    for label, value in (("mine", mine), ("baseline", baseline)):
        if not math.isfinite(value):
            raise ValueError(f"{label} must be finite, got {value!r}")
    delta = (mine - baseline) if higher_is_better else (baseline - mine)
    raw = delta / (abs(baseline) + EPS)
    return max(-QUALITY_CLAMP, min(QUALITY_CLAMP, raw))


def mean_quality(qualities: list[float]) -> float:
    """Average quality across a round's instances.

    A plain mean, deliberately. A median would blunt exactly the signal the competition
    is paying for — a submission that is dramatically better on the hard instances and
    level on the easy ones is the result worth rewarding, and the clamp above already
    removes the unbounded-outlier failure that usually motivates a median.
    """
    if not qualities:
        raise ValueError("no instance qualities to average")
    return sum(qualities) / len(qualities)


def normalise(mean_q: float) -> float:
    """Map mean quality to 0-1 for competitions reporting `normalized_0_1`.

    Baseline parity sits at 0.5; a 100% improvement reaches 1.0. The curve is linear
    between, then saturates, which keeps the common range legible on the dashboard
    instead of compressing every realistic result into the bottom of the axis.
    """
    if not math.isfinite(mean_q):
        return 0.0
    return max(0.0, min(1.0, 0.5 + mean_q / 2.0))


def infeasible_score() -> float:
    """Score for a submission that failed verification.

    Zero, not a negative number. Apex takes the top score, so anything below the
    baseline is equivalent in effect, and a negative score would render as an outlier
    on the dashboard while carrying no extra information.
    """
    return 0.0
