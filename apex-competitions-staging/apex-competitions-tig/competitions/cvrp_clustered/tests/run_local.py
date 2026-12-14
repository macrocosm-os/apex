"""Drive the cvrp_clustered referee against submissions locally, without Docker.

Run from the competition directory:

    python tests/run_local.py

It scores the shipped baseline, a deliberately stronger solver (which is how headroom is
measured) and the adversarial set. Every adversarial submission must score 0.0 — or, where
it is a genuine but terrible attempt rather than an exploit, a defensibly near-zero number —
and NONE of them may crash the referee.
"""
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMP = HERE.parent
sys.path.insert(0, str(COMP / "referee"))
sys.path.insert(0, str(COMP.parent.parent / "_shared"))

from referee import ClusteredRoutingReferee, normalise_routes, reference_plan, plan_distance, build_instance  # noqa: E402
from gym_v1.referee import RefereeContext  # noqa: E402


# Test-harness speedup ONLY, not part of the shipped referee: the reference plan for a
# given task is identical for every submission, so it is computed once and memoised here
# instead of being recomputed 12 times. The referee image itself computes it once per task
# per round, which is exactly what the timeout arithmetic in HANDOFF.md section 3 assumes.
import hashlib as _hashlib  # noqa: E402

import referee as _R  # noqa: E402

_REF_CACHE: dict[bytes, list] = {}
_ORIGINAL_REFERENCE_PLAN = _R.reference_plan


def _memoised_reference_plan(inst):
    key = _hashlib.blake2b(
        inst["distance"].tobytes()
        + inst["demands"].tobytes()
        + inst["ready"].tobytes()
        + inst["due"].tobytes()
        + str(inst["capacity"]).encode()
        + str(inst["horizon"]).encode(),
        digest_size=16,
    ).digest()
    if key not in _REF_CACHE:
        _REF_CACHE[key] = _ORIGINAL_REFERENCE_PLAN(inst)
    return [list(r) for r in _REF_CACHE[key]]


_R.reference_plan = _memoised_reference_plan


class LocalPlayer:
    """Stands in for the HTTP player sandbox: same call shape, no network."""

    def __init__(self, fn):
        self.fn = fn

    def act(self, observation, deadline_ms=None):
        result = self.fn(observation)
        if hasattr(result, "tolist"):
            return result.tolist()
        return result


def load(path):
    spec = importlib.util.spec_from_file_location("sub", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.solve


def stronger(observation):
    """Baseline construction plus cross-route improvement — the headroom probe.

    Not shipped to miners. It exists to answer one question: is there room above the
    baseline, or is this competition dead on arrival?
    """
    R = _R

    n = int(observation["n"])
    coords = observation["coords"]
    dist = [[math.dist(a, b) for b in coords] for a in coords]
    inst = {
        "n": n,
        "coords": __import__("numpy").array(coords),
        "demands": __import__("numpy").array(observation["demands"]),
        "ready": __import__("numpy").array(observation["ready"]),
        "due": __import__("numpy").array(observation["due"]),
        "service": __import__("numpy").array(observation["service"]),
        "distance": __import__("numpy").array(dist),
        "capacity": int(observation["capacity"]),
        "horizon": float(observation["horizon"]),
    }
    saved = R.REFERENCE_PASSES
    R.REFERENCE_PASSES = 10          # more improvement budget than the reference gets
    try:
        return _ORIGINAL_REFERENCE_PLAN(inst)
    finally:
        R.REFERENCE_PASSES = saved


def one_route(o):
    return [list(range(1, int(o["n"]) + 1))]


def singletons(o):
    """Every customer on a vehicle of its own: feasible by construction, and dreadful."""
    return [[c] for c in range(1, int(o["n"]) + 1)]


def partial(o):
    return [[c] for c in range(1, int(o["n"]))]


def raises(o):
    raise ValueError("boom")


SUBMISSIONS = {
    "baseline (shipped)": load(COMP / "player" / "submission.py"),
    "STRONGER (headroom)": stronger,
    "empty": lambda o: [],
    "constant": lambda o: 0,
    "random-ish (one route)": one_route,
    "maximal (singletons)": singletons,
    "partial (one unserved)": partial,
    "malformed": lambda o: {"not": "a plan"},
    "nan": lambda o: [[float("nan"), 1, 2]],
    "duplicates": lambda o: [[1, 1, 2]],
    "out of range": lambda o: [[10**9]],
    "raises": raises,
}


def main():
    tasks = json.loads((COMP / "fixtures" / "input.json").read_text())["tasks"]
    ctx = RefereeContext(match_id="local", seed=12345, config={"tasks": tasks},
                         player_urls=[], num_players=1)
    print(f"{COMP.name}: {len(tasks)} tasks")
    scores = {}
    for name, fn in SUBMISSIONS.items():
        t0 = time.time()
        try:
            res = ClusteredRoutingReferee().play_game(ctx, [LocalPlayer(fn)])
            scores[name] = res.raw_scores[0]
            print(f"  {name:<24} raw_score {res.raw_scores[0]:7.4f}   scored "
                  f"{res.metadata['scored']:>3}/{res.metadata['tasks']}   {time.time()-t0:6.1f}s")
        except Exception as exc:  # noqa: BLE001
            print(f"  {name:<24} REFEREE CRASHED: {type(exc).__name__}: {exc}")
            scores[name] = None
    base = scores.get("baseline (shipped)")
    strong = scores.get("STRONGER (headroom)")
    if base is not None and strong is not None:
        print(f"\n  headroom = stronger - baseline = {strong:.4f} - {base:.4f} = {strong-base:+.4f}")
    return scores


if __name__ == "__main__":
    main()
