"""Scoring a LoRA adapter across environments, with a retention gate.

The scoring shape follows `aurelius_steering`, which already solved the hard part for
base-model-plus-artifact competitions: normalise against a freshly measured baseline so
scores are comparable across rounds, and gate the headline metric on a second check that
closes the obvious degenerate strategy.

What that degenerate strategy is differs by competition, and getting the analogy right
is the whole design:

* In steering, a miner can push `alpha` so hard the model emits on-concept gibberish.
  The detector fires, the output is worthless. Aurelius closes it with a **coherence
  gate**.
* In adapter training, a miner can overfit so hard to the target environment that the
  model is destroyed everywhere else. The target metric rises, the model is worthless.
  We close it with a **retention gate**.

Catastrophic forgetting is not a hypothetical here, it is the cheapest path to the top
of the board. A miner optimising a single environment reward with no constraint will
find it. So retention is measured on a held-out control set the miner never sees, and an
adapter that drops general capability below the floor scores zero on the specialisation
it bought — exactly as an incoherent completion scores zero however on-concept it is.

The second design decision is the **Pareto gate** across environments. Mean reward alone
lets a miner sacrifice three environments to spike one, which is the multi-environment
analogue of the same exploit. Requiring that no environment regress below its own floor
forces the adapter to hold capability across the set, which is the regime where adapter
rank stops being free — published work finds LoRA matches full fine-tuning at rank 1 for
single-task RL, so a single-environment competition would be decided by rollout budget
rather than by research.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class EnvironmentScore:
    """One environment's measurement for one adapter."""

    name: str
    raw: float
    baseline: float
    ceiling: float = 1.0
    held_out: bool = False

    @property
    def headroom_captured(self) -> float:
        """Fraction of the available improvement this adapter captured.

        Normalising by remaining headroom rather than by the raw number is what makes a
        hard environment (high baseline) and an easy one (low baseline) comparable: both
        ask what share of what was left the adapter actually took.
        """
        available = self.ceiling - self.baseline
        if available <= 0:
            return 0.0
        return max(0.0, min(1.0, (self.raw - self.baseline) / available))

    @property
    def regression(self) -> float:
        """How far below baseline this environment fell. Zero if it did not."""
        return max(0.0, self.baseline - self.raw)


@dataclass
class RetentionScore:
    """General capability measured on a control set the miner never sees."""

    raw: float
    baseline: float
    floor_fraction: float = 0.90

    @property
    def retained(self) -> float:
        if self.baseline <= 0:
            return 1.0
        return self.raw / self.baseline

    @property
    def passed(self) -> bool:
        return self.retained >= self.floor_fraction


@dataclass
class AdapterResult:
    score: float
    mean_headroom: float
    environments: list[EnvironmentScore]
    retention: RetentionScore
    gated: bool
    gate_reason: str = ""
    details: dict = field(default_factory=dict)


def score_adapter(
    environments: list[EnvironmentScore],
    retention: RetentionScore,
    max_regression: float = 0.05,
) -> AdapterResult:
    """Combine environment scores into one Apex score, applying both gates.

    `max_regression` is how far any single environment may fall below its baseline
    before the Pareto gate fires. A small tolerance rather than zero, because rollout
    scoring is noisy and a hard zero-regression rule would fail adapters for sampling
    variance rather than for genuine damage.
    """
    if not environments:
        raise ValueError("no environments scored")

    mean_headroom = sum(e.headroom_captured for e in environments) / len(environments)

    if not retention.passed:
        return AdapterResult(
            score=0.0,
            mean_headroom=mean_headroom,
            environments=environments,
            retention=retention,
            gated=True,
            gate_reason=(
                f"retention gate: general capability fell to {retention.retained:.1%} of "
                f"baseline, below the {retention.floor_fraction:.0%} floor. The adapter "
                f"traded away general ability for task performance."
            ),
        )

    regressed = [e for e in environments if e.regression > max_regression]
    if regressed:
        worst = max(regressed, key=lambda e: e.regression)
        return AdapterResult(
            score=0.0,
            mean_headroom=mean_headroom,
            environments=environments,
            retention=retention,
            gated=True,
            gate_reason=(
                f"Pareto gate: {worst.name} regressed {worst.regression:.3f} below its "
                f"baseline (tolerance {max_regression:.3f}). An adapter must hold every "
                f"environment, not trade some away for others."
            ),
        )

    return AdapterResult(
        score=mean_headroom,
        mean_headroom=mean_headroom,
        environments=environments,
        retention=retention,
        gated=False,
        details={
            "held_out_environments": [e.name for e in environments if e.held_out],
            "retention_ratio": retention.retained,
            "weakest_environment": min(environments, key=lambda e: e.headroom_captured).name,
        },
    )


def to_eval_metadata(result: AdapterResult, competition: str, provenance: str) -> dict:
    """Build a `StandardEvalMetadata`-shaped dict from an adapter result."""
    units, metrics = [], []
    for index, env in enumerate(result.environments):
        unit_id = f"env-{env.name}"
        units.append(
            {
                "id": unit_id,
                "type": "task",
                "index": index,
                "label": env.name,
                "category": "held-out" if env.held_out else "seen",
                "outcome": "regressed" if env.regression > 0 else "improved",
                "details": {"raw": env.raw, "baseline": env.baseline, "ceiling": env.ceiling},
            }
        )
        metrics.append(
            {
                "key": "headroom_captured",
                "label": "Headroom captured",
                "value": env.headroom_captured,
                "format": "percent",
                "direction": "higher_is_better",
                "baseline_value": 0.0,
                "unit_id": unit_id,
            }
        )

    return {
        "schema_version": 1,
        "score": result.score,
        "raw_score": result.mean_headroom,
        "baseline": 0.0,
        "summary": [
            {
                "key": "mean_headroom",
                "label": "Mean headroom captured",
                "value": result.mean_headroom,
                "format": "percent",
                "direction": "higher_is_better",
                "baseline_value": 0.0,
            },
            {
                "key": "retention",
                "label": "General capability retained",
                "value": result.retention.retained,
                "format": "percent",
                "direction": "higher_is_better",
            },
            {
                "key": "gated",
                "label": "Gate outcome",
                "value": result.gate_reason or "passed",
                "format": "text",
                "direction": "neutral",
            },
        ],
        "metrics": metrics,
        "units": units,
        "capabilities": {
            "score_distribution": True,
            "baseline_comparison": True,
            "outcome_breakdown": True,
            "category_breakdown": True,
        },
        "details": {"competition": competition, "provenance": provenance, **result.details},
    }
