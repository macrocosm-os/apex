"""job_shop_scheduling gym_v1 REFEREE (the scorer sandbox, run by convention at /app/referee.py).

Holds everything the submission must not see: instance generation, the reference dispatcher
and the scoring rule. Drives the player over the per-job network and writes /data/result.json
plus one record per task.

The task: a flexible job shop. Each job is an ordered chain of operations; each operation may
run on any one of a subset of the machines and takes a different time depending on which; a
machine runs one operation at a time; an operation may not start before the previous operation
of its job has finished. Finish the whole shop as early as possible.

Two decisions are tangled together and that is what makes it hard: *which* machine each
operation goes to, and *in what order* each machine runs what it was given. Solve either well
in isolation and the other punishes you. Dispatching rules - the standard competent answer,
and what the reference here uses - decide both greedily, one operation at a time, and never
revisit a choice once the clock has moved past it.

Instances are structured, not uniformly random. Uniform flexible job shops with high
flexibility are easy: nearly every assignment works and every reasonable method lands in the
same place. Here a few machines are both the fastest and eligible for most of the work, so
earliest-completion dispatching is drawn straight onto them and then queues behind itself.

Provenance: job shop scheduling with a makespan objective is classical; the complexity result
usually cited is Garey, Johnson & Sethi, "The Complexity of Flowshop and Jobshop Scheduling",
Mathematics of Operations Research 1(2), 1976. The flexible variant follows the standard FJSP
formulation of Brandimarte (1993). Job shop scheduling also appears as a challenge in The
Innovation Game (tig-foundation/tig-monorepo, MIT licensed); this is the standard formulation,
generated and scored our way, and is not a reproduction of TIG's instances or scoring.

Lower is better on the raw objective (a shorter makespan), so the score is inverted: a task
scores the reference makespan divided by the submission's. Higher raw_score is better, which
is what the spec declares.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from gym_v1.client import PlayerClient, PlayerError
from gym_v1.referee import GameResult, Referee, RefereeContext

HISTORY_DIR = Path("/data/history")
RECORD_FORMAT = "job_shop_scheduling/1"

#: Per-task wall clock the player gets to answer. A boundary, not a quantity: it decides
#: whether a response counted at all, never how much it was worth. Nothing in raw_score is
#: measured in wall-clock time, so a throttled host changes nothing about the result.
DEADLINE_MS = 8000

#: The conditions a task carries. These are problem conditions, never seeds: everything
#: random is derived from the platform-injected SEED inside this image.
CONDITION_KEYS = ("num_jobs", "ops_per_job", "num_machines", "flexibility", "bottleneck_machines")

#: Clamp on a single task's ratio, so no one task can carry the mean.
RATIO_CAP = 5.0

#: Largest start time a submission may name. Schedules never need anything near this - the
#: sum of all processing times bounds any sensible makespan - but the cap has to exist so a
#: hostile submission cannot hand the scorer a value that overflows the arithmetic after it.
MAX_START = 1_000_000_000

#: The dispatching rules the reference tries, keeping the best schedule.
REFERENCE_RULES = ("MWKR", "SPT", "LPT")


def _task_rng(seed: int, index: int, label: str) -> np.random.Generator:
    """Deterministic per-task, per-structure randomness.

    Everything derives from the platform's injected SEED and the task index, so the same
    round regenerates identically in the referee no matter where it runs. Separate labels
    keep the work content stable when the eligibility sampling changes.
    """
    payload = f"apex-fjsp-v1|{seed}|{index}|{label}".encode()
    digest = hashlib.blake2b(payload, digest_size=32).digest()
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(int.from_bytes(digest, "little"))))


def build_instance(seed: int, index: int, conditions: dict[str, Any]) -> dict[str, Any]:
    """Build one flexible job shop from the round seed and the task's conditions."""
    num_jobs = int(conditions["num_jobs"])
    ops_per_job = int(conditions["ops_per_job"])
    num_machines = int(conditions["num_machines"])
    flexibility = int(conditions["flexibility"])
    hot = int(conditions["bottleneck_machines"])

    num_ops = num_jobs * ops_per_job
    op_ptr = np.arange(0, num_ops + 1, ops_per_job, dtype=np.int64)
    op_job = np.repeat(np.arange(num_jobs, dtype=np.int64), ops_per_job)

    # Base work content per operation, scaled by a per-machine speed. Correlated rather than
    # independent per (op, machine): a machine that is fast is fast for everything, which is
    # what makes a bottleneck a bottleneck instead of noise.
    base = _task_rng(seed, index, "base").integers(10, 101, size=num_ops).astype(np.float64)
    speed_rng = _task_rng(seed, index, "speeds")
    speed = speed_rng.uniform(0.5, 2.5, size=num_machines)
    # The hot machines are both the fastest and the most widely eligible, so the greedy
    # earliest-completion rule is actively drawn to them. That is the whole mechanism: the
    # schedule it builds is bounded by the load on those machines, and no amount of
    # resequencing moves work off them.
    speed[:hot] = speed_rng.uniform(0.5, 0.6, size=hot)

    elig_rng = _task_rng(seed, index, "eligibility")
    weights = np.ones(num_machines)
    weights[:hot] = 6.0
    weights /= weights.sum()
    eligible = np.zeros((num_ops, num_machines), dtype=bool)
    for op in range(num_ops):
        picks = elig_rng.choice(num_machines, size=flexibility, replace=False, p=weights)
        eligible[op, picks] = True
    # Every operation needs somewhere to run, or the instance has no feasible schedule at all.
    for op in range(num_ops):
        if not eligible[op].any():
            eligible[op, int(elig_rng.integers(0, num_machines))] = True

    durations = np.maximum(1, np.rint(base[:, None] * speed[None, :])).astype(np.int64)
    return {
        "num_jobs": num_jobs,
        "ops_per_job": ops_per_job,
        "num_machines": num_machines,
        "num_ops": num_ops,
        "op_ptr": op_ptr,
        "op_job": op_job,
        "eligible": eligible,
        "durations": durations,
    }


def _predecessor(instance: dict[str, Any], op: int) -> int:
    """The operation that must finish before `op` starts, or -1 if `op` is first in its job."""
    job = int(instance["op_job"][op])
    return op - 1 if op > int(instance["op_ptr"][job]) else -1


def normalise_schedule(instance: dict[str, Any], action: Any) -> tuple[np.ndarray, np.ndarray] | str:
    """Turn a player response into (machine per op, start per op), or a rejection reason.

    Every response is attacker-controlled input. Anything malformed - wrong shape, wrong
    dtype, an ineligible machine, a negative or absurd start time - resolves to a reason
    string the caller turns into a deliberate zero, never an exception and never a default
    that carries credit.
    """
    num_ops = instance["num_ops"]
    if action is None:
        return "no action returned"
    if isinstance(action, (str, bytes, bytearray, int, float, bool, complex)):
        return f"action must be a sequence, got {type(action).__name__}"
    if isinstance(action, (dict, set, frozenset)):
        return f"action must be a sequence, got {type(action).__name__}"
    try:
        array = np.asarray(action)
    except Exception:  # noqa: BLE001 - ragged or exotic input raises from numpy itself
        return "action could not be read as an array"

    # dtype.kind, not issubdtype(..., np.number): timedelta64 subclasses signedinteger,
    # passes that test, then raises on np.floor below.
    if array.dtype.kind not in "biuf":
        return f"action must be numeric, got dtype {array.dtype}"
    if array.ndim != 2 or array.shape != (num_ops, 2):
        return (
            f"action must have shape ({num_ops}, 2) - a machine and a start time per "
            f"operation - got shape {array.shape}"
        )
    if array.dtype.kind == "f":
        if not np.all(np.isfinite(array)):
            return "action contains NaN or infinity"
        if not np.all(array == np.floor(array)):
            return "machine indices and start times must be whole numbers"
    # Range-checked before astype: a uint64 near its maximum wraps silently into a plausible
    # int64, and a start time large enough to overflow the end-time arithmetic downstream
    # would never be caught at all.
    if np.any(array < 0):
        return "machine indices and start times must be non-negative"
    if np.any(array > MAX_START):
        return f"values must not exceed {MAX_START}"

    schedule = array.astype(np.int64)
    machines, starts = schedule[:, 0], schedule[:, 1]
    if int(machines.max()) >= instance["num_machines"]:
        return f"machine index outside [0, {instance['num_machines']})"
    bad = np.flatnonzero(~instance["eligible"][np.arange(num_ops), machines])
    if bad.size:
        op = int(bad[0])
        return f"operation {op} is not eligible to run on machine {int(machines[op])}"
    return machines, starts


def infeasible_reason(instance: dict[str, Any], machines: np.ndarray, starts: np.ndarray) -> str:
    """Return a reason string if precedence or machine capacity is violated, else empty."""
    num_ops = instance["num_ops"]
    durations = instance["durations"][np.arange(num_ops), machines]
    ends = starts + durations

    for op in range(num_ops):
        prev = _predecessor(instance, op)
        if prev >= 0 and int(starts[op]) < int(ends[prev]):
            return (
                f"operation {op} starts at {int(starts[op])} but operation {prev} of the "
                f"same job runs until {int(ends[prev])}"
            )

    # One operation at a time per machine. Sorting by start makes the check linear, and only
    # adjacent pairs can overlap once sorted.
    for machine in range(instance["num_machines"]):
        on_machine = np.flatnonzero(machines == machine)
        if on_machine.size < 2:
            continue
        ordered = on_machine[np.argsort(starts[on_machine], kind="stable")]
        overlap = np.flatnonzero(starts[ordered][1:] < ends[ordered][:-1])
        if overlap.size:
            first = int(overlap[0])
            return (
                f"machine {machine} runs operations {int(ordered[first])} and "
                f"{int(ordered[first + 1])} at the same time"
            )
    return ""


def objective(instance: dict[str, Any], machines: np.ndarray, starts: np.ndarray) -> int:
    """The quantity being minimised: when the last operation finishes."""
    durations = instance["durations"][np.arange(instance["num_ops"]), machines]
    return int((starts + durations).max())


def _dispatch(instance: dict[str, Any], rule: str) -> np.ndarray:
    """Build a schedule one operation at a time under a priority rule.

    At each step every job offers its next unscheduled operation; the placement goes to the
    eligible machine that would finish it soonest. Operations are taken in time order with
    the priority rule as the tie-break among those that could start earliest - letting the
    rule select outright leaves machines idle waiting for one particular job, which costs
    far more than any rule choice gains. This is the classical non-delay dispatching
    heuristic.
    """
    num_jobs, num_ops = instance["num_jobs"], instance["num_ops"]
    durations, eligible, op_ptr = instance["durations"], instance["eligible"], instance["op_ptr"]

    machine_free = np.zeros(instance["num_machines"], dtype=np.int64)
    job_ready = np.zeros(num_jobs, dtype=np.int64)
    next_op = op_ptr[:-1].copy()

    fastest = np.where(eligible, durations, np.iinfo(np.int64).max).min(axis=1)
    remaining = np.array(
        [int(fastest[int(op_ptr[j]) : int(op_ptr[j + 1])].sum()) for j in range(num_jobs)],
        dtype=np.int64,
    )

    schedule = np.zeros((num_ops, 2), dtype=np.int64)
    for _ in range(num_ops):
        ready = [j for j in range(num_jobs) if next_op[j] < op_ptr[j + 1]]
        if not ready:
            break

        offers = {}
        for j in ready:
            op = int(next_op[j])
            candidates = np.flatnonzero(eligible[op])
            completion = np.maximum(machine_free[candidates], job_ready[j]) + durations[op, candidates]
            machine = int(candidates[int(np.argmin(completion))])
            offers[j] = (machine, int(max(int(machine_free[machine]), int(job_ready[j]))))

        floor = min(start for _, start in offers.values())
        startable = [j for j in ready if offers[j][1] <= floor]

        if rule == "MWKR":  # most work remaining first
            job = max(startable, key=lambda j: (int(remaining[j]), -j))
        elif rule == "SPT":  # shortest processing time first
            job = min(startable, key=lambda j: (int(fastest[int(next_op[j])]), j))
        elif rule == "LPT":  # longest processing time first
            job = max(startable, key=lambda j: (int(fastest[int(next_op[j])]), -j))
        else:  # pragma: no cover - guarded by REFERENCE_RULES
            raise ValueError(f"unknown dispatching rule {rule!r}")

        op = int(next_op[job])
        machine, start = offers[job]
        schedule[op] = (machine, start)
        end = start + int(durations[op, machine])
        machine_free[machine] = end
        job_ready[job] = end
        remaining[job] -= int(fastest[op])
        next_op[job] += 1
    return schedule


def reference_schedule(instance: dict[str, Any]) -> np.ndarray:
    """Earliest-completion dispatching under three priority rules, best of the three.

    This is the yardstick every task is scored against, not a bar to clear. It is what a
    practitioner reaches for first on a flexible job shop, and it is not a straw man: a
    submission that merely schedules operations in job order loses to it badly. What it
    cannot do is revisit a choice, and that is the headroom a miner is paid for.
    """
    best, best_makespan = None, None
    for rule in REFERENCE_RULES:
        schedule = _dispatch(instance, rule)
        makespan = objective(instance, schedule[:, 0], schedule[:, 1])
        if best_makespan is None or makespan < best_makespan:
            best, best_makespan = schedule, makespan
    return best  # type: ignore[return-value]


def observation_for(instance: dict[str, Any]) -> dict[str, Any]:
    """What the player is given: the shop, and nothing else about the round.

    Built field by field rather than by handing over the instance, so nothing the referee
    keeps - the conditions, the machine speeds, the seed - can leak by accident.
    """
    return {
        "num_jobs": int(instance["num_jobs"]),
        "num_machines": int(instance["num_machines"]),
        "num_ops": int(instance["num_ops"]),
        "op_ptr": instance["op_ptr"].tolist(),
        "op_job": instance["op_job"].tolist(),
        "eligible": instance["eligible"].astype(np.int64).tolist(),
        "durations": instance["durations"].tolist(),
    }


def write_record(index: int, record: dict[str, Any]) -> None:
    """Persist one task's record. Best-effort: a failed write never changes a score."""
    try:
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        (HISTORY_DIR / f"task-{index:04d}.json").write_text(json.dumps(record, indent=2))
    except Exception as exc:  # noqa: BLE001
        print(f"record write failed for task {index}: {exc}", file=sys.stderr)


class JobShopReferee(Referee):
    def play_game(self, ctx: RefereeContext, players: list[PlayerClient]) -> GameResult:
        started = time.monotonic()
        config = ctx.config or {}
        tasks = config.get("tasks", [])
        player = players[0]

        ratios: list[float] = []
        summary: list[dict[str, Any]] = []
        solved = 0

        for index, task in enumerate(tasks):
            conditions = {k: task[k] for k in CONDITION_KEYS}
            instance = build_instance(ctx.seed, index, conditions)
            reference_sched = reference_schedule(instance)
            reference = objective(instance, reference_sched[:, 0], reference_sched[:, 1])

            try:
                action = player.act(observation=observation_for(instance), deadline_ms=DEADLINE_MS)
                fault = ""
            except PlayerError as exc:
                action, fault = None, f"player fault: {exc}"
            except Exception as exc:  # noqa: BLE001
                # Anything the transport can raise - a malformed body, a reset connection, a
                # decode failure - resolves to a scored zero for this task. An exception
                # escaping here would be a referee failure charged to the competition rather
                # than to the submission, which would make crashing the scorer pay better
                # than answering badly.
                action, fault = None, f"player fault: {type(exc).__name__}"

            outcome = fault if fault else normalise_schedule(instance, action)
            if isinstance(outcome, str):
                reason, makespan, ratio = outcome, 0, 0.0
            else:
                machines, starts = outcome
                bad = infeasible_reason(instance, machines, starts)
                if bad:
                    reason, makespan, ratio = bad, 0, 0.0
                else:
                    reason = "scored"
                    makespan = objective(instance, machines, starts)
                    # A shorter makespan is better, so the ratio is inverted. Bounded above
                    # so one task cannot carry the mean, and every task is required: a
                    # rejected task contributes 0.0 rather than dropping out of the
                    # denominator.
                    ratio = min(RATIO_CAP, reference / makespan) if makespan > 0 else 0.0
                    solved += 1

            ratios.append(ratio)
            row = {
                "format": RECORD_FORMAT,
                "task": task.get("task_name", f"task-{index}"),
                "conditions": conditions,
                "terminal_reason": reason,
                "reference_makespan": reference,
                "submitted_makespan": makespan,
                "ratio": ratio,
            }
            summary.append(row)
            write_record(index, row)

        raw = sum(ratios) / len(ratios) if ratios else 0.0
        return GameResult(
            raw_scores=[raw],
            winner=0 if solved else -1,
            terminal_reason="scored",
            steps=len(tasks),
            metadata={
                "format": RECORD_FORMAT,
                "tasks": len(tasks),
                "scored": solved,
                "mean_ratio_to_reference": raw,
                "per_task": summary,
                "eval_time_in_seconds": time.monotonic() - started,
            },
        )


if __name__ == "__main__":
    JobShopReferee().run()
