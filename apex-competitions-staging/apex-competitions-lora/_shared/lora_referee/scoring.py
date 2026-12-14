"""Scoring a LoRA adapter across environments, with a retention gate and a Pareto gate.

PORTED from `apex/shared/competition/src/competition/lora_adapter/scoring.py`. The two
gates below — the retention floor and the per-environment regression tolerance — are
carried over unchanged, including their defaults (0.90 and 0.05). They are the
anti-exploit core of a base-model-plus-adapter competition and they are not redesigned
here.

**One deliberate change from the ported original:** the original headline number is the
*mean* headroom captured across environments. Here it is the *minimum*. The mean and the
per-environment detail are still computed and reported, as diagnostics. The reason for
the change is in the competition's `HANDOFF.md`; it is not restated in this file, which
ships in the referee image but is also the clearest place for a maintainer to be
misled by a stale comment.

Both gates resolve to a score of exactly 0.0, never to an exception and never to a
dropped environment. Every environment counts in the aggregate; an environment that
failed to produce any gradable output counts as 0.0 rather than disappearing from the
denominator, because an aggregate that lets a failure vanish pays for selective failure.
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
    min_headroom: float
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

    headrooms = [e.headroom_captured for e in environments]
    mean_headroom = sum(headrooms) / len(headrooms)
    min_headroom = min(headrooms)

    if not retention.passed:
        return AdapterResult(
            score=0.0,
            min_headroom=min_headroom,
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
            min_headroom=min_headroom,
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
        score=min_headroom,
        min_headroom=min_headroom,
        mean_headroom=mean_headroom,
        environments=environments,
        retention=retention,
        gated=False,
        details={
            "held_out_environments": [e.name for e in environments if e.held_out],
            "retention_ratio": retention.retained,
            "weakest_environment": min(environments, key=lambda e: e.headroom_captured).name,
            "spread": max(headrooms) - min_headroom,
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
        "raw_score": result.min_headroom,
        "baseline": 0.0,
        "summary": [
            {
                "key": "min_headroom",
                "label": "Weakest environment, headroom captured",
                "value": result.min_headroom,
                "format": "percent",
                "direction": "higher_is_better",
                "baseline_value": 0.0,
            },
            {
                "key": "mean_headroom",
                "label": "Mean headroom captured (diagnostic)",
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
