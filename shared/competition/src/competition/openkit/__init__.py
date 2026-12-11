"""openkit — shared machinery for open-research competitions ported onto Apex.

Apex already hosts competitions as packages under
`shared/competition/src/competition/<name>/`, so this is a library beside them rather
than a new repository. A port supplies a `Challenge` subclass; the kit supplies seeding,
scoring, the referee, the well-posedness audit, and the onboarding manifest.

The contract a port implements:

    from competition.openkit import Challenge, Track, Verdict

    class Knapsack(Challenge):
        name = "quadratic_knapsack"
        summary = "Quadratic knapsack"
        provenance = "Ported from TIG challenge c004 (tig-foundation/tig-monorepo, MIT)."

        @property
        def tracks(self): ...
        def generate_instance(self, seed, track): ...
        def verify(self, instance, solution): ...
        def score(self, instance, solution): ...
        def baseline(self, instance): ...

Then `python -m competition.<name>.harness audit` prints a deployment verdict, and
`... manifest` prints the rows needed to create the competition.
"""

from .audit import AuditReport, Check, audit
from .challenge import Challenge, Track, Verdict
from .manifest import CompetitionManifest, build_manifests, manifests_to_json
from .referee import InstanceResult, RoundResult, run_round, take_master_seed, to_eval_metadata
from .rng import derive, generator, instance_seed
from .scoring import mean_quality, normalise, quality

__all__ = [
    "AuditReport",
    "Challenge",
    "Check",
    "CompetitionManifest",
    "InstanceResult",
    "RoundResult",
    "Track",
    "Verdict",
    "audit",
    "build_manifests",
    "derive",
    "generator",
    "instance_seed",
    "manifests_to_json",
    "mean_quality",
    "normalise",
    "quality",
    "run_round",
    "take_master_seed",
    "to_eval_metadata",
]
