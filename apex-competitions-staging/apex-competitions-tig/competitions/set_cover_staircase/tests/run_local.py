"""Drive the set_cover_staircase referee against submissions locally, without Docker.

Run from the competition directory:

    python tests/run_local.py

It scores the shipped baseline, a deliberately stronger solver (which is how headroom is
measured) and the adversarial set. Every adversarial submission must score 0.0 — or, where
it is a genuine but terrible attempt rather than an exploit, a defensibly near-zero number —
and NONE of them may crash the referee.
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
COMP = HERE.parent
sys.path.insert(0, str(COMP / "referee"))
sys.path.insert(0, str(COMP.parent.parent / "_shared"))

import referee as R  # noqa: E402
from referee import StaircaseSetCoverReferee  # noqa: E402
from gym_v1.referee import RefereeContext  # noqa: E402


# Test-harness speedup ONLY, not part of the shipped referee: the reference cover for a
# given task is identical for every submission, so it is computed once and memoised here
# instead of being recomputed 11 times. The referee image itself computes it once per task
# per round, which is exactly what the timeout arithmetic in HANDOFF.md section 3 assumes.
import hashlib as _hashlib  # noqa: E402

_REF_CACHE: dict[bytes, object] = {}
_ORIGINAL_REFERENCE_COVER = R.reference_cover


def _memoised_reference_cover(inst):
    key = _hashlib.blake2b(
        inst["weights"].tobytes() + inst["sets_ptr"].tobytes() + inst["sets_elems"].tobytes(),
        digest_size=16,
    ).digest()
    if key not in _REF_CACHE:
        _REF_CACHE[key] = _ORIGINAL_REFERENCE_COVER(inst)
    return _REF_CACHE[key]


R.reference_cover = _memoised_reference_cover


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


def _instance_from(observation):
    sets = [np.asarray(s, dtype=np.int64) for s in observation["sets"]]
    ptr = np.zeros(len(sets) + 1, dtype=np.int64)
    np.cumsum(np.array([s.size for s in sets], dtype=np.int64), out=ptr[1:])
    return {
        "num_elements": int(observation["num_elements"]),
        "num_sets": len(sets),
        "weights": np.asarray(observation["weights"], dtype=np.int64),
        "sets_ptr": ptr,
        "sets_elems": np.concatenate(sets).astype(np.int64),
    }


def stronger(observation):
    """Greedy plus remove-and-repair at a bigger budget than the reference gets.

    Not shipped to miners. It exists to answer one question: is there room above the
    baseline, or is this competition dead on arrival?
    """
    inst = _instance_from(observation)
    saved = (R.REFERENCE_MAX_PASSES, R.REFERENCE_MAX_REMOVALS_PER_PASS, R.REFERENCE_ALPHAS)
    R.REFERENCE_MAX_PASSES = 10
    R.REFERENCE_MAX_REMOVALS_PER_PASS = 240
    R.REFERENCE_ALPHAS = (1.0, 0.85, 0.9, 1.15, 1.3)
    try:
        return _ORIGINAL_REFERENCE_COVER(inst).tolist()
    finally:
        R.REFERENCE_MAX_PASSES, R.REFERENCE_MAX_REMOVALS_PER_PASS, R.REFERENCE_ALPHAS = saved


def everything(o):
    """Take every set: a complete cover, and a maximally wasteful one."""
    return list(range(len(o["sets"])))


def every_third(o):
    return list(range(0, len(o["sets"]), 3))


def raises(o):
    raise ValueError("boom")


SUBMISSIONS = {
    "baseline (shipped)": load(COMP / "player" / "submission.py"),
    "STRONGER (headroom)": stronger,
    "empty": lambda o: [],
    "constant": lambda o: 0,
    "random-ish (every 3rd)": every_third,
    "maximal (all sets)": everything,
    "malformed": lambda o: {"not": "a cover"},
    "nan": lambda o: [float("nan"), 1, 2],
    "duplicates": lambda o: [0, 0, 0, 1],
    "out of range": lambda o: [10**9],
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
            res = StaircaseSetCoverReferee().play_game(ctx, [LocalPlayer(fn)])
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
