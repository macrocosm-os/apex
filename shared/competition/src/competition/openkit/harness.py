"""Shared CLI so each competition's `harness.py` is a few lines.

Four verbs, matching what the orchestrator and an onboarding script need:

    generate   emit a round's instance descriptors as JSON
    evaluate   score a submission over a round, printing a StandardEvalMetadata envelope
    audit      run the well-posedness battery and print a deployment verdict
    manifest   print the competition rows this package would create, one per track

A competition's harness module is then:

    from competition.openkit.harness import main
    from .challenge import MyChallenge, stronger_solver

    if __name__ == "__main__":
        main(MyChallenge(), stronger_solver=stronger_solver)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Callable

from .audit import audit
from .challenge import Challenge
from .manifest import build_manifests, manifests_to_json
from .referee import run_round, take_master_seed, to_eval_metadata
from .rng import instance_seed


def _load_solver(path: str) -> Callable[[Any], Any]:
    """Import a submission file and return its `solve` callable.

    Loaded by path rather than by package import: the submission is an arbitrary file
    the miner uploaded, and it must not be importable as part of the competition
    package or be able to shadow a module the referee relies on.
    """
    module_path = Path(path).resolve()
    if not module_path.is_file():
        raise SystemExit(f"submission not found: {module_path}")
    spec = importlib.util.spec_from_file_location("apex_submission", module_path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load submission: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    solver = getattr(module, "solve", None)
    if not callable(solver):
        raise SystemExit(f"{module_path} defines no callable `solve`")
    return solver


def main(
    challenge: Challenge,
    stronger_solver: Callable[[Any], Any] | None = None,
    default_instances: int = 10,
    default_time_limit: float = 30.0,
) -> None:
    parser = argparse.ArgumentParser(prog=f"competition.{challenge.name}.harness")
    parser.add_argument("verb", choices=["generate", "evaluate", "audit", "manifest"])
    parser.add_argument("--track", default=None, help="track name; defaults to the first track")
    parser.add_argument("--submission", default=None, help="path to a miner submission for `evaluate`")
    parser.add_argument("--num-instances", type=int, default=default_instances)
    parser.add_argument("--time-limit", type=float, default=default_time_limit)
    parser.add_argument("--seed", type=int, default=None, help="overrides MASTER_SEED; for local testing")
    args = parser.parse_args()

    track = challenge.track_by_name(args.track) if args.track else challenge.tracks[0]

    if args.verb == "generate":
        # Seeds only. The instances themselves are rebuilt in the eval sandbox from the
        # seed, so a round's payload stays small no matter how large its instances are.
        master = args.seed if args.seed is not None else take_master_seed()
        print(
            json.dumps(
                {
                    "competition": challenge.name,
                    "track": track.name,
                    "num_instances": args.num_instances,
                    "seeds": [
                        instance_seed(master, track.name, n).hex() for n in range(args.num_instances)
                    ],
                },
                indent=2,
            )
        )
        return

    if args.verb == "evaluate":
        if not args.submission:
            raise SystemExit("evaluate requires --submission")
        # Read and strip the seed before any submission code is imported.
        master = args.seed if args.seed is not None else take_master_seed()
        solver = _load_solver(args.submission)
        result = run_round(
            challenge,
            track,
            solver,
            master_seed=master,
            num_instances=args.num_instances,
            time_limit_seconds=args.time_limit,
        )
        print(json.dumps(to_eval_metadata(challenge, track, result), indent=2))
        return

    if args.verb == "audit":
        report = audit(challenge, stronger_solver=stronger_solver, time_limit_seconds=args.time_limit)
        print(report.to_json())
        print(report.summary_line(), file=sys.stderr)
        raise SystemExit(0 if report.deploy_ready else 1)

    report = audit(challenge, stronger_solver=stronger_solver, time_limit_seconds=args.time_limit)
    print(
        manifests_to_json(
            build_manifests(
                challenge,
                instances_per_round=args.num_instances,
                time_limit_seconds=args.time_limit,
                deploy_ready=report.deploy_ready,
                audit_warnings=report.warnings,
            )
        )
    )
