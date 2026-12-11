"""The generic referee: run a submission over a round's instances and score it.

One referee serves every competition built on the kit, so a new port ships a
`Challenge` subclass and nothing else. The referee owns the parts that are easy to get
subtly wrong and that must behave identically everywhere: isolating the submission,
timing it, verifying before scoring, and emitting a `StandardEvalMetadata` envelope the
dashboard can render without a per-competition parser.

Isolation notes, because submissions are hostile by assumption:

* The solver is called per instance and its return value is treated as untrusted data.
  Any exception becomes an infeasible instance, never a crashed evaluation — a
  submission must not be able to fail the harness and have that read as an infra fault.
* The master seed is read once and removed from the environment before any submission
  code runs, mirroring what the Rust path in `energy_arbitrage` does. A solver that can
  read the seed can regenerate the instance set and precompute answers offline.
* Per-instance wall-clock is capped. Without a cap one slow instance eats the sandbox
  timeout and the whole evaluation reports nothing, which is indistinguishable to the
  miner from a platform failure.
"""

from __future__ import annotations

import contextlib
import os
import signal
import time
import traceback
from dataclasses import dataclass
from typing import Any, Callable, Iterator

from .challenge import Challenge, Track
from .rng import instance_seed
from .scoring import infeasible_score, mean_quality, normalise, quality

Solver = Callable[[Any], Any]


@dataclass
class InstanceResult:
    """What happened on one instance."""

    nonce: int
    track: str
    feasible: bool
    reason: str
    mine: float | None
    baseline: float
    quality: float
    duration_seconds: float
    timed_out: bool = False
    details: dict = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.details is None:
            self.details = {}


@dataclass
class RoundResult:
    """What happened across a round."""

    raw_score: float
    normalised_score: float
    results: list[InstanceResult]
    feasible_count: int
    total_count: int

    @property
    def all_feasible(self) -> bool:
        return self.feasible_count == self.total_count


class SolverTimeout(Exception):
    """Raised inside a solver that overran its wall-clock budget."""


@contextlib.contextmanager
def time_limit(seconds: float) -> Iterator[None]:
    """Interrupt the enclosed block if it overruns.

    Checking elapsed time *after* a solver returns only catches a solver that is slow.
    It does nothing about one that never returns — an infinite loop, a pathological
    backtracking search, a `while True` — and that submission hangs the whole evaluation,
    which the miner cannot distinguish from a platform failure.

    So the limit is enforced with a real interval timer. `SIGALRM` fires inside the
    solver's own frame and unwinds it as an ordinary exception, which `run_instance`
    already catches and records as an infeasible instance.

    Two honest limitations. This only interrupts code the interpreter can preempt: a
    submission blocked inside a long-running C call in numpy will not take the signal
    until it returns. And signals are delivered on the main thread only. Neither is
    solvable in-process — the sandbox's own container timeout is the real backstop, and
    this is the layer that keeps ordinary runaway submissions from reaching it.
    """
    if seconds <= 0 or not hasattr(signal, "SIGALRM"):
        yield
        return

    def on_alarm(signum, frame):  # noqa: ANN001, ARG001
        raise SolverTimeout(f"solver exceeded its {seconds:.2f}s limit")

    previous = signal.signal(signal.SIGALRM, on_alarm)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def take_master_seed(default: int = 42) -> int:
    """Read `MASTER_SEED` and strip it from the environment.

    Called before loading submission code. Stripping matters more than reading: the
    round's seed is the one secret that makes a round's instances unpredictable, and a
    solver that recovers it can precompute rather than solve.
    """
    raw = os.environ.pop("MASTER_SEED", None)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"MASTER_SEED must be an integer, got {raw!r}") from exc


def run_instance(
    challenge: Challenge,
    track: Track,
    master_seed: int,
    nonce: int,
    solver: Solver,
    time_limit_seconds: float,
) -> InstanceResult:
    """Generate one instance, run the solver against it, verify, and score."""
    seed = instance_seed(master_seed, track.name, nonce)
    instance = challenge.generate_instance(seed, track)
    baseline_solution = challenge.baseline(instance)
    baseline_value = challenge.score(instance, baseline_solution)

    started = time.perf_counter()
    try:
        # A small grace factor so the interrupt fires just past the budget: a solver
        # finishing right on the limit should be judged by the measured duration below,
        # not killed a microsecond early by the timer.
        with time_limit(time_limit_seconds * 1.05):
            solution = solver(instance)
        duration = time.perf_counter() - started
    except SolverTimeout:
        duration = time.perf_counter() - started
        return InstanceResult(
            nonce=nonce,
            track=track.name,
            feasible=False,
            reason=f"exceeded time limit: interrupted after {duration:.2f}s "
            f"(limit {time_limit_seconds:.2f}s)",
            mine=None,
            baseline=baseline_value,
            quality=-1.0,
            duration_seconds=duration,
            timed_out=True,
        )
    except Exception as exc:  # noqa: BLE001 - a hostile solver may raise anything
        duration = time.perf_counter() - started
        return InstanceResult(
            nonce=nonce,
            track=track.name,
            feasible=False,
            reason=f"solver raised {type(exc).__name__}: {exc}",
            mine=None,
            baseline=baseline_value,
            quality=-1.0,
            duration_seconds=duration,
            details={"traceback": traceback.format_exc(limit=5)},
        )

    if duration > time_limit_seconds:
        return InstanceResult(
            nonce=nonce,
            track=track.name,
            feasible=False,
            reason=f"exceeded time limit: {duration:.2f}s > {time_limit_seconds:.2f}s",
            mine=None,
            baseline=baseline_value,
            quality=-1.0,
            duration_seconds=duration,
            timed_out=True,
        )

    try:
        verdict = challenge.verify(instance, solution)
    except Exception as exc:  # noqa: BLE001 - verify should not raise, but never trust it
        return InstanceResult(
            nonce=nonce,
            track=track.name,
            feasible=False,
            reason=f"verification raised {type(exc).__name__}: {exc}",
            mine=None,
            baseline=baseline_value,
            quality=-1.0,
            duration_seconds=duration,
        )

    if not verdict.feasible:
        return InstanceResult(
            nonce=nonce,
            track=track.name,
            feasible=False,
            reason=verdict.reason,
            mine=None,
            baseline=baseline_value,
            quality=-1.0,
            duration_seconds=duration,
        )

    mine = challenge.score(instance, solution)
    q = quality(mine, baseline_value, challenge.higher_is_better)
    return InstanceResult(
        nonce=nonce,
        track=track.name,
        feasible=True,
        reason="",
        mine=mine,
        baseline=baseline_value,
        quality=q,
        duration_seconds=duration,
        details=challenge.describe_instance(instance),
    )


def run_round(
    challenge: Challenge,
    track: Track,
    solver: Solver,
    master_seed: int,
    num_instances: int,
    time_limit_seconds: float = 30.0,
) -> RoundResult:
    """Score a submission over a round's instances.

    An infeasible instance contributes quality -1.0 rather than being dropped. Dropping
    it would let a submission improve its mean by deliberately failing the instances it
    finds hard, which is the cheapest possible exploit of a mean-based score.
    """
    results = [
        run_instance(challenge, track, master_seed, nonce, solver, time_limit_seconds)
        for nonce in range(num_instances)
    ]
    feasible = sum(1 for r in results if r.feasible)
    raw = mean_quality([r.quality for r in results])
    return RoundResult(
        raw_score=raw,
        normalised_score=normalise(raw) if feasible else infeasible_score(),
        results=results,
        feasible_count=feasible,
        total_count=len(results),
    )


def to_eval_metadata(challenge: Challenge, track: Track, round_result: RoundResult) -> dict:
    """Build a `StandardEvalMetadata`-shaped dict from a round result.

    Returned as a plain dict so the competition package does not import the orchestrator's
    pydantic models — the sandbox image carries only the competition's own requirements.
    The orchestrator's `coerce_eval_metadata` validates it at the read boundary; the
    shape here is built to pass that validation rather than be wrapped as legacy.

    Every capability flag is justified by the payload, because the envelope's validator
    rejects a flag it cannot back.
    """
    units = []
    metrics = []
    for r in round_result.results:
        unit_id = f"instance-{r.nonce}"
        units.append(
            {
                "id": unit_id,
                "type": "instance",
                "index": r.nonce,
                "label": f"{track.name} #{r.nonce}",
                "category": track.name,
                "outcome": "feasible" if r.feasible else "infeasible",
                "duration_seconds": r.duration_seconds,
                "details": {"reason": r.reason, **r.details} if r.reason else dict(r.details),
            }
        )
        metrics.append(
            {
                "key": "instance_quality",
                "label": "Quality vs baseline",
                "value": r.quality,
                "format": "number",
                "direction": "higher_is_better",
                "baseline_value": 0.0,
                "unit_id": unit_id,
            }
        )

    return {
        "schema_version": 1,
        "score": round_result.normalised_score,
        "raw_score": round_result.raw_score,
        "baseline": 0.0,
        "summary": [
            {
                "key": "mean_quality",
                "label": "Mean quality vs baseline",
                "value": round_result.raw_score,
                "format": "number",
                "direction": "higher_is_better",
                "baseline_value": 0.0,
            },
            {
                "key": "feasible_instances",
                "label": "Feasible instances",
                "value": round_result.feasible_count,
                "format": "count",
                "direction": "higher_is_better",
            },
            {
                "key": "total_instances",
                "label": "Total instances",
                "value": round_result.total_count,
                "format": "count",
                "direction": "neutral",
            },
        ],
        "metrics": metrics,
        "units": units,
        "capabilities": {
            "score_distribution": True,
            "baseline_comparison": True,
            "runtime_breakdown": True,
            "outcome_breakdown": True,
            "category_breakdown": True,
        },
        "details": {
            "competition": challenge.name,
            "track": track.name,
            "provenance": challenge.provenance,
        },
    }
