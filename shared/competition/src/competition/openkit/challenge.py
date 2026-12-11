"""The `Challenge` contract every ported competition implements.

The shape follows `energy_arbitrage`, which already works on Apex: an instance is
generated from a seed and a track, a submission produces a solution, the referee
verifies the solution before scoring it, and the score is quality relative to a
reference baseline the competition ships itself.

Keeping verification separate from scoring is the load-bearing decision. On a search or
optimisation problem a submission can nearly always emit something that *looks* like a
solution; only an explicit feasibility check stops a miner from topping the board with
an infeasible answer. `verify` returns a reason on failure so the audit harness and the
miner both learn why, rather than seeing a silent zero.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

Instance = TypeVar("Instance")
Solution = TypeVar("Solution")


@dataclass(frozen=True)
class Track:
    """One difficulty tier of a competition.

    A track is a separate leaderboard on Apex, so tracks are how a single ported problem
    becomes several competitions. `params` carries the size knobs the generator reads —
    variable count, node count, round count. Keep them small enough that an instance
    solves within the sandbox's CPU budget, and verify that with the audit harness
    rather than by intuition: the sandbox is 2 cores, which is far less than the machine
    this is authored on.
    """

    name: str
    params: dict[str, Any] = field(default_factory=dict)
    description: str = ""


@dataclass(frozen=True)
class Verdict:
    """Outcome of checking a solution against its instance."""

    feasible: bool
    reason: str = ""

    @staticmethod
    def ok() -> "Verdict":
        return Verdict(True)

    @staticmethod
    def reject(reason: str) -> "Verdict":
        return Verdict(False, reason)


class Challenge(abc.ABC, Generic[Instance, Solution]):
    """A ported open-research problem.

    Subclasses are pure: no network, no clock, no filesystem, no global random state.
    The sandbox denies network access at runtime anyway, but purity matters beyond that
    — the validator regenerates instances independently, and the reigning submission is
    re-scored every round. Anything that varies between two runs of the same seed shows
    up as a leaderboard that reshuffles on its own.
    """

    #: Stable package identifier, matching the directory name.
    name: str
    #: One line, shown in competition listings.
    summary: str
    #: Where the problem came from. Required — see `manifest.py` for why.
    provenance: str
    #: Higher raw score wins unless a subclass flips this.
    higher_is_better: bool = True

    @property
    @abc.abstractmethod
    def tracks(self) -> list[Track]:
        """Difficulty tiers, each becoming its own Apex competition."""

    @abc.abstractmethod
    def generate_instance(self, seed: bytes, track: Track) -> Instance:
        """Build one problem instance. Must be a pure function of its arguments."""

    @abc.abstractmethod
    def verify(self, instance: Instance, solution: Solution) -> Verdict:
        """Check feasibility before scoring. Must never raise on malformed input.

        Submissions are adversarial. Return `Verdict.reject` for anything wrong —
        wrong length, wrong dtype, NaN, duplicate indices, constraint violations —
        rather than letting an exception escape and be read as an infrastructure fault.
        """

    @abc.abstractmethod
    def score(self, instance: Instance, solution: Solution) -> float:
        """Objective value of a solution already shown to be feasible."""

    @abc.abstractmethod
    def baseline(self, instance: Instance) -> Solution:
        """A competent reference solution the competition ships.

        This sets the bar, so its quality decides whether the competition is well-posed.
        Too weak and a trivial submission wins on day one and the board stalls; too
        strong and nobody clears the 1% improvement threshold and the competition looks
        dead. `audit.py` measures both failure modes instead of leaving it to judgement.
        """

    def describe_instance(self, instance: Instance) -> dict:
        """Optional per-instance facts for eval metadata. Keep it small and JSON-safe."""
        return {}

    def track_by_name(self, name: str) -> Track:
        for track in self.tracks:
            if track.name == name:
                return track
        available = ", ".join(t.name for t in self.tracks)
        raise KeyError(f"{self.name}: unknown track {name!r}; available: {available}")
