"""Automated well-posedness audit for a ported competition.

A competition that reaches staging without a human reading it needs its claims checked
by something. This module is that something: it runs a fixed battery against a
`Challenge` and returns a machine-readable verdict, so bulk onboarding can gate on
evidence rather than on an author's confidence.

The battery targets the ways a ported competition actually fails, which are mostly not
code bugs:

``determinism``
    The same seed must rebuild the same instance. A generator that reads global random
    state or iterates a set passes every unit test and still reshuffles the leaderboard
    between the validator's run and the miner's.

``baseline_feasible``
    The shipped baseline must pass the competition's own verifier. If it does not, the
    board opens with a score nobody can interpret.

``headroom``
    A stronger reference solver must beat the baseline by a clear margin. Without
    headroom nobody clears Apex's 1% improvement threshold, the competition looks dead
    on arrival, and emissions burn against an unchallenged leader.

``not_trivially_beatable``
    A degenerate submission — constant, random, or empty — must *not* beat the baseline.
    This is the single most common failure in a hastily ported optimisation problem and
    the one that most damages credibility, because it is what an outside observer tries
    first.

``verifier_rejects_garbage``
    The verifier must reject malformed solutions without raising. A verifier that throws
    turns a hostile submission into what looks like a platform fault.

``within_time_budget``
    The baseline must solve an instance well inside the sandbox's per-instance limit,
    measured here rather than assumed. The sandbox has 2 cores; authoring machines do not.

``tracks_differentiated``
    Tracks must actually differ in difficulty, or they are duplicate competitions
    competing for the same emissions.

A competition is `deploy_ready` only when every blocking check passes. `headroom` and
`tracks_differentiated` are advisory: both are judgement calls about calibration that a
reviewer may reasonably override, and failing them makes a competition weak rather than
broken.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import numpy as np

from .challenge import Challenge, Track
from .referee import run_round
from .rng import generator, instance_seed

#: Checks that must pass before a competition may be deployed.
BLOCKING = {
    "determinism",
    "baseline_feasible",
    "not_trivially_beatable",
    "verifier_rejects_garbage",
    "within_time_budget",
}


@dataclass
class Check:
    name: str
    passed: bool
    detail: str
    blocking: bool
    evidence: dict = field(default_factory=dict)


@dataclass
class AuditReport:
    competition: str
    provenance: str
    tracks: list[str]
    checks: list[Check]
    deploy_ready: bool
    warnings: list[str]

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=str)

    def summary_line(self) -> str:
        failed = [c.name for c in self.checks if not c.passed]
        status = "READY" if self.deploy_ready else "BLOCKED"
        tail = f" (failed: {', '.join(failed)})" if failed else ""
        return f"[{status}] {self.competition}{tail}"


def _equal(a: Any, b: Any) -> bool:
    """Structural equality that copes with numpy arrays nested in containers."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        try:
            return bool(np.array_equal(np.asarray(a), np.asarray(b)))
        except Exception:  # noqa: BLE001 - ragged or object arrays
            return False
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    if hasattr(a, "__dict__") and hasattr(b, "__dict__") and type(a) is type(b):
        return _equal(vars(a), vars(b))
    try:
        return bool(a == b)
    except Exception:  # noqa: BLE001
        return False


def _check_determinism(challenge: Challenge, track: Track, seed_base: int) -> Check:
    mismatches = []
    for nonce in range(3):
        seed = instance_seed(seed_base, track.name, nonce)
        first = challenge.generate_instance(seed, track)
        second = challenge.generate_instance(seed, track)
        if not _equal(first, second):
            mismatches.append(nonce)
    return Check(
        name="determinism",
        passed=not mismatches,
        detail=(
            "same seed rebuilds an identical instance"
            if not mismatches
            else f"instances differ across regeneration at nonces {mismatches}"
        ),
        blocking=True,
        evidence={"nonces_tested": 3, "mismatched": mismatches},
    )


def _check_baseline_feasible(challenge: Challenge, track: Track, seed_base: int) -> Check:
    failures = []
    for nonce in range(3):
        seed = instance_seed(seed_base, track.name, nonce)
        instance = challenge.generate_instance(seed, track)
        try:
            verdict = challenge.verify(instance, challenge.baseline(instance))
            if not verdict.feasible:
                failures.append({"nonce": nonce, "reason": verdict.reason})
        except Exception as exc:  # noqa: BLE001
            failures.append({"nonce": nonce, "reason": f"raised {type(exc).__name__}: {exc}"})
    return Check(
        name="baseline_feasible",
        passed=not failures,
        detail=(
            "shipped baseline passes its own verifier"
            if not failures
            else f"baseline rejected on {len(failures)} instance(s)"
        ),
        blocking=True,
        evidence={"failures": failures},
    )


def _check_headroom(
    challenge: Challenge,
    track: Track,
    seed_base: int,
    stronger: Callable[[Any], Any] | None,
    min_margin: float,
    time_limit_seconds: float,
) -> Check:
    if stronger is None:
        return Check(
            name="headroom",
            passed=False,
            detail="no stronger reference solver supplied, so headroom is unproven",
            blocking=False,
            evidence={},
        )
    # Bounded by the competition's own per-instance limit rather than a generous fixed
    # ceiling. An unbounded reference solver is the main way an audit run hangs, and a
    # reference solver that cannot demonstrate headroom inside the limit miners will face
    # has not demonstrated headroom miners can reach.
    result = run_round(
        challenge, track, stronger, seed_base, num_instances=5, time_limit_seconds=time_limit_seconds
    )
    passed = result.all_feasible and result.raw_score >= min_margin
    return Check(
        name="headroom",
        passed=passed,
        detail=(
            f"reference solver beats baseline by {result.raw_score:.1%} mean quality"
            if passed
            else f"reference solver only reached {result.raw_score:.1%} mean quality "
            f"(need >= {min_margin:.1%}); miners may not clear the 1% threshold"
        ),
        blocking=False,
        evidence={
            "mean_quality": result.raw_score,
            "feasible": f"{result.feasible_count}/{result.total_count}",
            "required_margin": min_margin,
        },
    )


def _degenerate_solvers(challenge: Challenge, track: Track, seed_base: int) -> dict[str, Callable]:
    """Submissions that encode no problem-solving, used to prove the board is not free.

    `random_baseline` perturbs the shipped baseline rather than inventing a solution
    from nothing: on a constrained problem a blind random answer is usually infeasible
    and would pass this check trivially, telling us nothing. Perturbation stays inside
    the feasible region far more often and so is the stronger adversary.
    """

    def empty(_instance: Any) -> Any:
        return None

    def constant(_instance: Any) -> Any:
        return 0

    def random_baseline(instance: Any) -> Any:
        rng = generator(instance_seed(seed_base + 7919, track.name, 0))
        base = challenge.baseline(instance)
        if isinstance(base, np.ndarray) and base.size:
            shuffled = base.copy()
            rng.shuffle(shuffled)
            return shuffled
        if isinstance(base, list) and base:
            shuffled = list(base)
            rng.shuffle(shuffled)
            return shuffled
        return base

    return {"empty": empty, "constant": constant, "random_baseline": random_baseline}


def _check_not_trivially_beatable(challenge: Challenge, track: Track, seed_base: int) -> Check:
    beat = []
    for label, solver in _degenerate_solvers(challenge, track, seed_base).items():
        result = run_round(challenge, track, solver, seed_base, num_instances=3, time_limit_seconds=30.0)
        if result.feasible_count and result.raw_score > 0.0:
            beat.append({"solver": label, "mean_quality": result.raw_score})
    return Check(
        name="not_trivially_beatable",
        passed=not beat,
        detail=(
            "degenerate submissions do not beat the baseline"
            if not beat
            else f"degenerate submission beats the baseline: {beat}"
        ),
        blocking=True,
        evidence={"beating_solvers": beat},
    )


def _check_verifier_rejects_garbage(challenge: Challenge, track: Track, seed_base: int) -> Check:
    """Malformed solutions must be rejected; degenerate-but-well-formed ones need not be.

    The two are genuinely different and conflating them produces false failures. An
    empty selection is a valid, worthless answer to a knapsack — weight zero, score
    zero — but an empty route is not a valid answer to a vehicle-routing problem, whose
    customers must all be served. Which one applies is the competition's call, expressed
    in its own `verify`.

    So only structurally malformed inputs are required to be rejected here. The empty
    solution is checked more weakly: a competition may accept it, provided it does not
    score above the baseline. If it does, `not_trivially_beatable` is the check that
    fails, and it fails loudly.
    """
    seed = instance_seed(seed_base, track.name, 0)
    instance = challenge.generate_instance(seed, track)

    # Exotic dtypes are in this battery because of a real bug found in three
    # competitions at once. `np.timedelta64` is a subclass of `np.signedinteger`, so a
    # guard written as `np.issubdtype(arr.dtype, np.number)` admits it — and the next
    # line, typically `np.floor` or `astype`, raises. The submission is hostile input
    # but the failure surfaces as an exception escaping the verifier, which reads to the
    # miner as a platform fault rather than a rejected submission.
    #
    # The robust guard is `dtype.kind in "biuf"`, and range-checking before `astype`
    # rather than after, since a uint64 near its maximum wraps silently into range.
    malformed = {
        "none": None,
        "string": "not a solution",
        "nan_array": np.array([np.nan, np.nan]),
        "inf_array": np.array([np.inf, -np.inf]),
        "wrong_shape": np.zeros((3, 3, 3)),
        "zero_dim": np.array(5),
        "negative_ints": [-1, -2, -3],
        "huge_list": list(range(10_000)),
        "dict": {"not": "a solution"},
        "timedelta64": np.array([1, 2, 3], dtype="timedelta64[s]"),
        "datetime64": np.array(["2026-01-01", "2026-01-02"], dtype="datetime64[D]"),
        "complex": np.array([1 + 2j, 3 + 4j]),
        "object_array": np.array([object(), object()], dtype=object),
        "uint64_max": np.array([np.iinfo(np.uint64).max], dtype=np.uint64),
        "ragged": [[1, 2], [3], [4, 5, 6]],
        "generator": (i for i in range(10)),
        "nested_none": [None, None, None],
    }

    raised, accepted = [], []
    for label, payload in malformed.items():
        try:
            verdict = challenge.verify(instance, payload)
        except Exception as exc:  # noqa: BLE001
            raised.append({"input": label, "error": f"{type(exc).__name__}: {exc}"})
            continue
        if verdict.feasible:
            accepted.append(label)

    empty_note = "rejected"
    try:
        empty_verdict = challenge.verify(instance, [])
        if empty_verdict.feasible:
            empty_score = challenge.score(instance, [])
            baseline_score = challenge.score(instance, challenge.baseline(instance))
            better = (
                empty_score > baseline_score
                if challenge.higher_is_better
                else empty_score < baseline_score
            )
            if better:
                accepted.append("empty_list_outscores_baseline")
            empty_note = f"accepted, scores {empty_score} vs baseline {baseline_score}"
    except Exception as exc:  # noqa: BLE001
        raised.append({"input": "empty_list", "error": f"{type(exc).__name__}: {exc}"})

    return Check(
        name="verifier_rejects_garbage",
        passed=not raised and not accepted,
        detail=(
            "verifier rejects malformed solutions cleanly"
            if not raised and not accepted
            else f"verifier raised on {len(raised)} input(s), accepted {len(accepted)} malformed input(s)"
        ),
        blocking=True,
        evidence={"raised": raised, "wrongly_accepted": accepted, "empty_solution": empty_note},
    )


def _check_time_budget(challenge: Challenge, track: Track, seed_base: int, limit: float) -> Check:
    timings = []
    for nonce in range(3):
        seed = instance_seed(seed_base, track.name, nonce)
        started = time.perf_counter()
        instance = challenge.generate_instance(seed, track)
        solution = challenge.baseline(instance)
        challenge.score(instance, solution)
        timings.append(time.perf_counter() - started)
    worst = max(timings)
    # A quarter of the limit, because the sandbox has 2 cores and a miner's solver is
    # expected to be far more expensive than the baseline it is trying to beat.
    budget = limit / 4.0
    return Check(
        name="within_time_budget",
        passed=worst <= budget,
        detail=(
            f"baseline solves in {worst:.2f}s, inside the {budget:.2f}s authoring budget"
            if worst <= budget
            else f"baseline takes {worst:.2f}s, over the {budget:.2f}s budget "
            f"(limit {limit:.0f}s); shrink the track's instance size"
        ),
        blocking=True,
        evidence={"timings_seconds": timings, "budget_seconds": budget, "limit_seconds": limit},
    )


def _check_tracks_differentiated(challenge: Challenge, seed_base: int) -> Check:
    tracks = challenge.tracks
    if len(tracks) < 2:
        return Check(
            name="tracks_differentiated",
            passed=True,
            detail="single track, nothing to differentiate",
            blocking=False,
        )
    signatures = {}
    for track in tracks:
        seed = instance_seed(seed_base, track.name, 0)
        instance = challenge.generate_instance(seed, track)
        started = time.perf_counter()
        challenge.score(instance, challenge.baseline(instance))
        signatures[track.name] = {
            "params": dict(track.params),
            "baseline_seconds": time.perf_counter() - started,
        }
    distinct = {json.dumps(v["params"], sort_keys=True, default=str) for v in signatures.values()}
    passed = len(distinct) == len(tracks)
    return Check(
        name="tracks_differentiated",
        passed=passed,
        detail=(
            f"{len(tracks)} tracks have distinct parameters"
            if passed
            else "two or more tracks share identical parameters and would be duplicate competitions"
        ),
        blocking=False,
        evidence=signatures,
    )


def audit(
    challenge: Challenge,
    stronger_solver: Callable[[Any], Any] | None = None,
    seed_base: int = 20261211,
    time_limit_seconds: float = 30.0,
    min_headroom: float = 0.05,
) -> AuditReport:
    """Run the full battery and return a deployment verdict.

    `stronger_solver` is the competition's own evidence that the problem has room to
    improve — typically a slower, better algorithm than the baseline. Omitting it leaves
    `headroom` failing as advisory, which is the honest default: unproven, not proven
    absent.
    """
    primary = challenge.tracks[0]

    # Verifier behaviour is track-independent: the same `verify` serves every track, so
    # testing it against hostile input once is enough.
    checks = [
        _check_not_trivially_beatable(challenge, primary, seed_base),
        _check_verifier_rejects_garbage(challenge, primary, seed_base),
        _check_tracks_differentiated(challenge, seed_base),
    ]

    # Calibration is NOT track-independent, and auditing only the first track was a real
    # hole: every track is its own Apex competition with its own leaderboard and its own
    # emissions, so a track that was never audited is a competition that was never
    # audited. One competition shipped a reference solver 15x over budget on a
    # non-primary track precisely because the battery never visited it.
    for track in challenge.tracks:
        suffix = "" if len(challenge.tracks) == 1 else f" [{track.name}]"
        for check in (
            _check_determinism(challenge, track, seed_base),
            _check_baseline_feasible(challenge, track, seed_base),
            _check_time_budget(challenge, track, seed_base, time_limit_seconds),
            _check_headroom(
                challenge, track, seed_base, stronger_solver, min_headroom, time_limit_seconds
            ),
        ):
            checks.append(
                Check(
                    name=f"{check.name}{suffix}",
                    passed=check.passed,
                    detail=check.detail,
                    blocking=check.blocking,
                    evidence=check.evidence,
                )
            )
    blocking_failures = [c for c in checks if c.blocking and not c.passed]
    warnings = [f"{c.name}: {c.detail}" for c in checks if not c.blocking and not c.passed]
    return AuditReport(
        competition=challenge.name,
        provenance=challenge.provenance,
        tracks=[t.name for t in challenge.tracks],
        checks=checks,
        deploy_ready=not blocking_failures,
        warnings=warnings,
    )
