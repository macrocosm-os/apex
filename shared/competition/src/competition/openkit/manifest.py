"""Onboarding manifests: what the orchestrator needs to create a competition.

The orchestrator and its competition metadata live outside this repository, so a
competition package cannot register itself. What it can do is emit, from the same
`Challenge` object the referee runs, exactly the fields a competition row needs — one
per track — so onboarding is a scripted pass over a directory rather than fifteen
hand-written database rows.

`provenance` is a required field rather than a courtesy. These competitions are ports of
other people's published problems; recording where each came from in the artifact the
competition is created from means attribution cannot quietly drift away from the code,
and a miner reading the competition can see the lineage.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any

from .challenge import Challenge


@dataclass
class CompetitionManifest:
    """One Apex competition, corresponding to one track of one challenge."""

    name: str
    pkg: str
    track: str
    description: str
    provenance: str
    score_scale: str
    score_direction: str
    instances_per_round: int
    time_limit_seconds: float
    round_length_in_days: float
    submission_fee_usd: str
    entrypoints: dict[str, str]
    track_params: dict[str, Any]
    #: Populated from the audit report, so onboarding can refuse what did not pass.
    deploy_ready: bool = False
    audit_warnings: list[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.audit_warnings is None:
            self.audit_warnings = []


def build_manifests(
    challenge: Challenge,
    instances_per_round: int = 10,
    time_limit_seconds: float = 30.0,
    round_length_in_days: float = 1.0,
    submission_fee_usd: str = "1.00",
    deploy_ready: bool = False,
    audit_warnings: list[str] | None = None,
) -> list[CompetitionManifest]:
    """Emit one manifest per track.

    The fee defaults low. These land as freebie competitions with no emissions behind
    them at first, and a high fee on an unproven competition asks miners to pay for the
    privilege of finding our calibration mistakes.
    """
    return [
        CompetitionManifest(
            name=f"{challenge.summary} ({track.name})" if len(challenge.tracks) > 1 else challenge.summary,
            pkg=challenge.name,
            track=track.name,
            description=track.description or challenge.summary,
            provenance=challenge.provenance,
            score_scale="normalized_0_1",
            score_direction="higher_is_better",
            instances_per_round=instances_per_round,
            time_limit_seconds=time_limit_seconds,
            round_length_in_days=round_length_in_days,
            submission_fee_usd=submission_fee_usd,
            entrypoints={
                "generate_round": f"python -m competition.{challenge.name}.harness generate --track {track.name}",
                "evaluate": f"python -m competition.{challenge.name}.harness evaluate --track {track.name}",
            },
            track_params=dict(track.params),
            deploy_ready=deploy_ready,
            audit_warnings=list(audit_warnings or []),
        )
        for track in challenge.tracks
    ]


def manifests_to_json(manifests: list[CompetitionManifest]) -> str:
    return json.dumps([asdict(m) for m in manifests], indent=2, default=str)
