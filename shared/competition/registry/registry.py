"""The competition registry: one queryable record of every competition and candidate.

At a handful of competitions you can hold the pipeline in your head. At several hundred
you cannot, and the things that get lost first are the ones that cost most to rediscover:
which exploit a competition is vulnerable to and what closes it, which platform feature
a blocked competition is waiting on, and where a problem came from.

So the registry stores analysis, not just status. The `exploits` field on each entry is
the part that earns its keep — an exploit discovered on competition 12 should never have
to be rediscovered on competition 400, and an archetype's shared weaknesses should be
visible before anyone starts building the next instance of it.

    python registry.py status                 # pipeline by status
    python registry.py ready                  # what can ship now
    python registry.py blocked                # what is waiting, and on what
    python registry.py deps                   # platform features ranked by what they unblock
    python registry.py archetypes             # coverage and shared exploit surface
    python registry.py exploits               # every known exploit and its mitigation
    python registry.py show <id>              # one entry in full
    python registry.py validate               # schema check; non-zero exit on error
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import yaml

CATALOGUE = Path(__file__).resolve().parent / "catalogue.yaml"

#: Pipeline stages, in order. `audited` means it passed audit_all.py; `onboarded` means
#: a competition row exists. Nothing reaches `onboarded` without passing through
#: `audited` — that ordering is the point of having the field.
STATUSES = ["idea", "designed", "built", "audited", "onboarded", "rejected"]

#: How faithful a port is to its source. Recorded per entry because claiming fidelity we
#: do not have is the one reputational mistake in this programme that cannot be undone.
FIDELITIES = ["faithful-port", "standard-formulation", "inspired-by", "original"]

#: Rough cost per evaluation. Drives sequencing: cpu-cheap competitions can run wide,
#: gpu-batch ones compete for a scarce lane.
COSTS = ["cpu-cheap", "cpu-heavy", "gpu-small", "gpu-batch"]


@dataclass
class Entry:
    id: str
    title: str
    archetype: str
    status: str
    eval_cost: str
    source: dict
    tracks: int = 1
    platform_deps: list[str] = field(default_factory=list)
    exploits: list[dict] = field(default_factory=list)
    notes: str = ""

    @property
    def apex_competitions(self) -> int:
        """Tracks are separate leaderboards, so a 3-track port is 3 Apex competitions."""
        return self.tracks

    def validate(self) -> list[str]:
        errors = []
        if self.status not in STATUSES:
            errors.append(f"{self.id}: status {self.status!r} not in {STATUSES}")
        if self.eval_cost not in COSTS:
            errors.append(f"{self.id}: eval_cost {self.eval_cost!r} not in {COSTS}")
        fidelity = self.source.get("fidelity")
        if fidelity not in FIDELITIES:
            errors.append(f"{self.id}: source.fidelity {fidelity!r} not in {FIDELITIES}")
        if not self.source.get("name"):
            errors.append(f"{self.id}: source.name is required — provenance is not optional")
        if self.tracks < 1:
            errors.append(f"{self.id}: tracks must be >= 1")
        # An onboarded competition that never passed audit is the failure this registry
        # exists to make impossible to miss.
        if self.status == "onboarded" and not self.exploits:
            errors.append(f"{self.id}: onboarded with no recorded exploit analysis")
        for exploit in self.exploits:
            if not exploit.get("mitigation"):
                errors.append(f"{self.id}: exploit {exploit.get('risk')!r} has no mitigation")
        return errors


def load(path: Path = CATALOGUE) -> list[Entry]:
    raw = yaml.safe_load(path.read_text())
    return [Entry(**item) for item in raw["competitions"]]


def _bar(n: int, width: int = 28) -> str:
    return "#" * min(n, width)


def cmd_status(entries: list[Entry]) -> int:
    counts = Counter(e.status for e in entries)
    total_tracks = sum(e.apex_competitions for e in entries)
    print("Pipeline by status\n")
    for status in STATUSES:
        n = counts.get(status, 0)
        if n:
            tracks = sum(e.apex_competitions for e in entries if e.status == status)
            print(f"  {status:<11} {n:>3} entries  {tracks:>4} Apex competitions  {_bar(tracks)}")
    print(f"\n  {len(entries)} entries, {total_tracks} Apex competitions if all shipped")
    return 0


def cmd_ready(entries: list[Entry]) -> int:
    ready = [e for e in entries if e.status == "audited"]
    if not ready:
        print("Nothing has passed audit yet.")
        return 0
    print(f"Passed audit, not yet onboarded ({sum(e.apex_competitions for e in ready)} competitions)\n")
    for e in sorted(ready, key=lambda x: -x.apex_competitions):
        print(f"  {e.id:<32} {e.tracks} tracks  {e.eval_cost:<10} {e.source['name']}")
    return 0


def cmd_blocked(entries: list[Entry]) -> int:
    blocked = [e for e in entries if e.platform_deps and e.status != "onboarded"]
    if not blocked:
        print("Nothing is blocked on a platform feature.")
        return 0
    by_dep = defaultdict(list)
    for e in blocked:
        for dep in e.platform_deps:
            by_dep[dep].append(e)
    print("Blocked, by platform dependency\n")
    for dep, group in sorted(by_dep.items(), key=lambda kv: -sum(e.apex_competitions for e in kv[1])):
        tracks = sum(e.apex_competitions for e in group)
        print(f"  {dep}  —  {len(group)} entries, {tracks} competitions")
        for e in group:
            print(f"      {e.id:<30} ({e.status})")
    return 0


def cmd_deps(entries: list[Entry]) -> int:
    """Rank platform work by how many competitions it unblocks.

    This is the view that should drive roadmap arguments: one feature that releases
    thirty competitions outranks thirty competitions that each need their own.
    """
    unblocks: dict[str, int] = defaultdict(int)
    entry_count: dict[str, int] = defaultdict(int)
    for e in entries:
        if e.status == "onboarded":
            continue
        for dep in e.platform_deps:
            unblocks[dep] += e.apex_competitions
            entry_count[dep] += 1
    if not unblocks:
        print("No outstanding platform dependencies.")
        return 0
    print("Platform work, ranked by competitions unblocked\n")
    for dep, tracks in sorted(unblocks.items(), key=lambda kv: -kv[1]):
        print(f"  {tracks:>4} competitions  ({entry_count[dep]:>2} entries)  {dep}  {_bar(tracks)}")
    return 0


def cmd_archetypes(entries: list[Entry]) -> int:
    by_arch = defaultdict(list)
    for e in entries:
        by_arch[e.archetype].append(e)
    print("Archetype coverage\n")
    for arch, group in sorted(by_arch.items(), key=lambda kv: -len(kv[1])):
        tracks = sum(e.apex_competitions for e in group)
        risks = {x["risk"] for e in group for x in e.exploits}
        print(f"  {arch:<28} {len(group):>2} entries  {tracks:>3} competitions")
        for risk in sorted(risks):
            print(f"      shared risk: {risk}")
    return 0


def cmd_exploits(entries: list[Entry]) -> int:
    """Every known exploit and what closes it, grouped by archetype.

    Read this before designing a new competition in an existing archetype. Most of these
    were found the expensive way.
    """
    by_arch = defaultdict(list)
    for e in entries:
        for exploit in e.exploits:
            by_arch[e.archetype].append((e.id, exploit))
    for arch, items in sorted(by_arch.items()):
        print(f"\n{arch}")
        seen = set()
        for comp_id, exploit in items:
            key = exploit["risk"]
            if key in seen:
                continue
            seen.add(key)
            print(f"  risk      {exploit['risk']}")
            print(f"  closed by {exploit['mitigation']}")
            print(f"  first in  {comp_id}\n")
    return 0


def cmd_show(entries: list[Entry], target: str) -> int:
    for e in entries:
        if e.id == target:
            print(json.dumps(e.__dict__, indent=2, default=str))
            return 0
    print(f"no entry {target!r}", file=sys.stderr)
    return 1


def cmd_validate(entries: list[Entry]) -> int:
    ids = [e.id for e in entries]
    errors = [f"duplicate id: {i}" for i, n in Counter(ids).items() if n > 1]
    for e in entries:
        errors.extend(e.validate())
    if errors:
        for error in errors:
            print(f"ERROR {error}", file=sys.stderr)
        return 1
    print(f"{len(entries)} entries valid")
    return 0


def main() -> int:
    entries = load()
    verb = sys.argv[1] if len(sys.argv) > 1 else "status"
    if verb == "show":
        return cmd_show(entries, sys.argv[2])
    dispatch = {
        "status": cmd_status,
        "ready": cmd_ready,
        "blocked": cmd_blocked,
        "deps": cmd_deps,
        "archetypes": cmd_archetypes,
        "exploits": cmd_exploits,
        "validate": cmd_validate,
    }
    if verb not in dispatch:
        print(f"unknown verb {verb!r}; try: {', '.join(dispatch)}, show", file=sys.stderr)
        return 1
    return dispatch[verb](entries)


if __name__ == "__main__":
    raise SystemExit(main())
