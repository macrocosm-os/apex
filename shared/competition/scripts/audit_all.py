"""Audit every openkit competition and emit a combined deployment report.

This is the gate for bulk onboarding. Competitions in this family are reviewed by agents
rather than read one by one, so something has to decide, on evidence, which ones may be
created. That decision is made here and nowhere else.

    python shared/competition/scripts/audit_all.py                  # table to stderr, JSON to stdout
    python shared/competition/scripts/audit_all.py --manifests      # onboarding rows for ready ones
    python shared/competition/scripts/audit_all.py --only max_cut   # one competition

Exit code is 0 only when every competition discovered passes its blocking checks, so
this drops into CI unchanged.

A competition that fails is reported with the failing check and its evidence rather than
being quietly dropped: a competition missing from staging with no explanation is worse
than one listed as blocked for a stated reason.
"""

from __future__ import annotations

import argparse
import importlib
import json
import pkgutil
import sys
import traceback
from dataclasses import asdict
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from competition.openkit import audit, build_manifests  # noqa: E402
from competition.openkit.challenge import Challenge  # noqa: E402

#: Packages in the competition namespace that are not openkit competitions.
NOT_COMPETITIONS = {"openkit", "lora_adapter", "aurelius_steering", "energy_arbitrage", "text_clustering"}


def discover() -> list[str]:
    import competition

    return sorted(
        module.name
        for module in pkgutil.iter_modules(competition.__path__)
        if module.ispkg and module.name not in NOT_COMPETITIONS
    )


def load_challenge(name: str) -> tuple[Challenge | None, object | None, str]:
    """Import a competition and find its Challenge subclass and stronger solver.

    Discovery is by inspection rather than by a registry: a registry is one more thing a
    new competition must remember to update, and forgetting it would silently exclude a
    competition from the audit — the exact failure this script exists to prevent.
    """
    try:
        module = importlib.import_module(f"competition.{name}.challenge")
    except Exception:  # noqa: BLE001
        return None, None, f"import failed:\n{traceback.format_exc(limit=4)}"

    found = [
        obj
        for obj in vars(module).values()
        if isinstance(obj, type) and issubclass(obj, Challenge) and obj is not Challenge
    ]
    if not found:
        return None, None, "no Challenge subclass found in challenge.py"
    if len(found) > 1:
        names = ", ".join(c.__name__ for c in found)
        return None, None, f"ambiguous: several Challenge subclasses ({names})"

    try:
        challenge = found[0]()
    except Exception:  # noqa: BLE001
        return None, None, f"could not instantiate:\n{traceback.format_exc(limit=3)}"

    return challenge, getattr(module, "stronger_solver", None), ""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default=None, help="audit a single competition")
    parser.add_argument("--manifests", action="store_true", help="emit onboarding rows for ready ones")
    parser.add_argument("--time-limit", type=float, default=30.0)
    args = parser.parse_args()

    names = [args.only] if args.only else discover()
    reports, manifests, broken = [], [], []

    for name in names:
        challenge, stronger, error = load_challenge(name)
        if challenge is None:
            broken.append({"competition": name, "error": error})
            print(f"[BROKEN] {name}: {error.splitlines()[0]}", file=sys.stderr)
            continue

        try:
            report = audit(challenge, stronger_solver=stronger, time_limit_seconds=args.time_limit)
        except Exception:  # noqa: BLE001
            detail = traceback.format_exc(limit=4)
            broken.append({"competition": name, "error": f"audit raised:\n{detail}"})
            print(f"[BROKEN] {name}: audit raised", file=sys.stderr)
            continue

        reports.append(report)
        print(report.summary_line(), file=sys.stderr)
        for warning in report.warnings:
            print(f"         warning: {warning}", file=sys.stderr)

        if report.deploy_ready:
            manifests.extend(
                build_manifests(
                    challenge,
                    time_limit_seconds=args.time_limit,
                    deploy_ready=True,
                    audit_warnings=report.warnings,
                )
            )

    ready = [r for r in reports if r.deploy_ready]
    blocked = [r for r in reports if not r.deploy_ready]
    tracks = sum(len(r.tracks) for r in ready)

    print(
        f"\n{len(ready)} ready ({tracks} tracks / Apex competitions), "
        f"{len(blocked)} blocked, {len(broken)} broken",
        file=sys.stderr,
    )

    if args.manifests:
        print(json.dumps([asdict(m) for m in manifests], indent=2, default=str))
    else:
        print(
            json.dumps(
                {
                    "ready": [asdict(r) for r in ready],
                    "blocked": [asdict(r) for r in blocked],
                    "broken": broken,
                    "totals": {
                        "competitions_ready": len(ready),
                        "apex_competitions_ready": tracks,
                        "blocked": len(blocked),
                        "broken": len(broken),
                    },
                },
                indent=2,
                default=str,
            )
        )

    return 0 if not blocked and not broken else 1


if __name__ == "__main__":
    raise SystemExit(main())
