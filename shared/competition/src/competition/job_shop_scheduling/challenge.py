"""Flexible job shop scheduling — minimise the makespan.

Each job is an ordered chain of operations. Each operation may run on any one of a
subset of the machines, and takes a different amount of time depending on which. A
machine runs one operation at a time. An operation may not start until the previous
operation of its job has finished. Finish everything as early as possible.
**Lower is better.**

Two decisions are tangled together and that is what makes the problem hard: *which*
machine each operation goes to (assignment) and *in what order* each machine runs the
operations it was given (sequencing). Solve either one well in isolation and the other
punishes you. Dispatching rules — the standard competent answer, and what this
competition ships as its baseline — decide both greedily, one operation at a time,
and never revisit a choice once the clock has moved past it.

Instances are structured, not uniformly random. Uniform flexible job shops with high
flexibility are easy: nearly every assignment works and every reasonable method lands in
the same place. The three families here each concentrate contention somewhere — low
flexibility, a bottleneck machine group, or a staged flow — because that is where the
distance between a greedy schedule and a good one lives.

Provenance: job shop scheduling with a makespan objective is classical and the
complexity result usually cited is M. R. Garey, D. S. Johnson & R. Sethi, "The
Complexity of Flowshop and Jobshop Scheduling", Mathematics of Operations Research 1(2),
1976. The flexible variant (operations with machine-dependent processing times over an
eligible subset) follows the standard FJSP formulation of Brandimarte 1993. Job shop
scheduling also appears as a challenge in The Innovation Game (tig-foundation/
tig-monorepo, MIT licensed); this is the standard formulation, generated and scored our
way, and is **not** a faithful reproduction of TIG's instances or scoring.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..openkit import Challenge, Track, Verdict
from ..openkit.rng import SEED_BYTES, derive, generator

#: Largest start time a submission may name. Schedules never need anything near this —
#: the sum of all processing times is a trivial upper bound on any sensible makespan —
#: but the cap has to exist so that a hostile submission cannot hand the verifier a
#: value that overflows the arithmetic downstream of it.
MAX_START = 1_000_000_000

#: Hard caps on the reference solver's search. An unbounded reference solver is the main
#: way an audit run hangs, and these are what the audit's timings were measured against.
STRONGER_MAX_ITERATIONS = 600
STRONGER_MAX_MOVES_PER_ITERATION = 120
#: Cap on the workload-rebalancing phase that runs before the local search.
STRONGER_MAX_BALANCE_MOVES = 400
#: Iterated-local-search budget: how many perturb-and-descend rounds each starting
#: schedule gets, and how many random critical swaps one perturbation applies.
STRONGER_MAX_RESTARTS = 8
STRONGER_PERTURBATION_SIZE = 4

#: The baseline's search budget: the dispatching rules it tries, keeping the best
#: schedule. This is the knob to scale when re-measuring headroom at 2-3x baseline
#: budget.
BASELINE_RULES = ("MWKR", "SPT", "LPT")


@dataclass(frozen=True)
class FJSPInstance:
    num_machines: int
    op_ptr: np.ndarray  # (num_jobs + 1,) int64; job j owns ops op_ptr[j]:op_ptr[j+1]
    op_job: np.ndarray  # (num_ops,) int64, the job each operation belongs to
    eligible: np.ndarray  # (num_ops, num_machines) bool
    durations: np.ndarray  # (num_ops, num_machines) int64; meaningless where ineligible

    @property
    def num_ops(self) -> int:
        return int(self.op_job.shape[0])

    @property
    def num_jobs(self) -> int:
        return int(self.op_ptr.shape[0] - 1)

    def machines_for(self, op: int) -> np.ndarray:
        """The machines operation `op` may run on, as an int64 array."""
        return np.flatnonzero(self.eligible[op]).astype(np.int64)

    def predecessor(self, op: int) -> int:
        """The operation that must finish before `op` starts, or -1 if `op` is first."""
        job = int(self.op_job[op])
        return op - 1 if op > int(self.op_ptr[job]) else -1


class JobShopScheduling(Challenge):
    name = "job_shop_scheduling"
    summary = "Flexible job shop scheduling (makespan)"
    provenance = (
        "Job shop scheduling with a makespan objective; complexity from Garey, Johnson "
        "& Sethi 1976. Flexible variant per the standard FJSP formulation (Brandimarte "
        "1993). Also a challenge lineage in The Innovation Game (tig-foundation/"
        "tig-monorepo, MIT). Standard formulation, instances and scoring ours — not a "
        "faithful reproduction of TIG's instances or scoring."
    )
    higher_is_better = False

    @property
    def tracks(self) -> list[Track]:
        return [
            Track(
                name="bottleneck-15x8",
                params={
                    "num_jobs": 15,
                    "ops_per_job": 8,
                    "num_machines": 8,
                    "flexibility": 2,
                    "bottleneck_machines": 2,
                    "speed_min": 0.5,
                    "speed_max": 2.5,
                },
                description=(
                    "15 jobs of 8 operations over 8 machines. Each operation may run on "
                    "only 2 of them, and 2 machines are both the fastest and eligible for "
                    "most of the work. Earliest-completion dispatching is drawn straight "
                    "onto those two and then queues behind itself. The warm-up tier."
                ),
            ),
            Track(
                name="bottleneck-15x10",
                params={
                    "num_jobs": 15,
                    "ops_per_job": 10,
                    "num_machines": 10,
                    "flexibility": 3,
                    "bottleneck_machines": 3,
                    "speed_min": 0.5,
                    "speed_max": 2.5,
                },
                description=(
                    "15 jobs of 10 operations over 10 machines, with 3 hot machines and "
                    "one more eligible machine per operation. The extra choice is not a "
                    "relief: it gives the greedy rule more ways to overload the hot three "
                    "and the contention is spread over a wider shop, so the work has to "
                    "be moved further to be balanced."
                ),
            ),
            Track(
                name="bottleneck-24x10",
                params={
                    "num_jobs": 24,
                    "ops_per_job": 10,
                    "num_machines": 10,
                    "flexibility": 2,
                    "bottleneck_machines": 2,
                    "speed_min": 0.5,
                    "speed_max": 2.5,
                },
                description=(
                    "24 jobs of 10 operations over 10 machines, 2 of them hot, each "
                    "operation eligible on only 2. The hard tier: 240 operations, the "
                    "tightest eligibility of the three, and enough jobs that the damage "
                    "a greedy early assignment does is paid many stages later."
                ),
            ),
        ]

    # ---------------------------------------------------------------- generation ----

    def generate_instance(self, seed: bytes, track: Track) -> FJSPInstance:
        num_jobs = int(track.params["num_jobs"])
        ops_per_job = int(track.params["ops_per_job"])
        num_machines = int(track.params["num_machines"])

        base_rng = generator(derive(seed, "base_durations"))
        speed_rng = generator(derive(seed, "machine_speeds"))
        elig_rng = generator(derive(seed, "eligibility"))

        num_ops = num_jobs * ops_per_job
        op_ptr = np.arange(0, num_ops + 1, ops_per_job, dtype=np.int64)
        op_job = np.repeat(np.arange(num_jobs, dtype=np.int64), ops_per_job)

        # Base work content per operation, scaled by a per-machine speed. Correlated
        # rather than independent per (op, machine): a machine that is fast is fast for
        # everything, which is what makes a bottleneck a bottleneck instead of noise.
        base = base_rng.integers(10, 101, size=num_ops).astype(np.float64)
        spread_lo = float(track.params.get("speed_min", 0.75))
        spread_hi = float(track.params.get("speed_max", 1.45))
        speed = speed_rng.uniform(spread_lo, spread_hi, size=num_machines)

        eligible = np.zeros((num_ops, num_machines), dtype=bool)
        k = int(track.params["flexibility"])
        hot = int(track.params["bottleneck_machines"])
        # The hot machines are both the most widely eligible and the fastest, so the
        # greedy earliest-completion rule is actively drawn to them. That is the whole
        # mechanism: the schedule it builds is bounded by the load on those machines,
        # and no amount of resequencing moves work off them.
        speed[:hot] = speed_rng.uniform(spread_lo, spread_lo * 1.2, size=hot)
        weights = np.ones(num_machines)
        weights[:hot] = 6.0
        weights /= weights.sum()
        for op in range(num_ops):
            picks = elig_rng.choice(num_machines, size=k, replace=False, p=weights)
            eligible[op, picks] = True

        # Every operation needs somewhere to run, or the instance has no feasible
        # schedule at all and the whole track is dead.
        for op in range(num_ops):
            if not eligible[op].any():
                eligible[op, int(elig_rng.integers(0, num_machines))] = True

        durations = np.maximum(1, np.rint(base[:, None] * speed[None, :])).astype(np.int64)
        return FJSPInstance(
            num_machines=num_machines,
            op_ptr=op_ptr,
            op_job=op_job,
            eligible=eligible,
            durations=durations,
        )

    # -------------------------------------------------------------------- verify ----

    def verify(self, instance: FJSPInstance, solution) -> Verdict:
        """Check eligibility, precedence and machine capacity. Never raises.

        Submissions are hostile by assumption. Everything malformed comes back as a
        rejection with a reason rather than as an exception, because an exception
        escaping a verifier reads to a miner as a platform fault.
        """
        try:
            machines, starts = self._as_schedule(instance, solution)
        except ValueError as exc:
            return Verdict.reject(str(exc))

        durations = instance.durations[np.arange(instance.num_ops), machines]
        ends = starts + durations

        # Precedence: an operation may not start before its job's previous one is done.
        for op in range(instance.num_ops):
            prev = instance.predecessor(op)
            if prev >= 0 and starts[op] < ends[prev]:
                return Verdict.reject(
                    f"operation {op} starts at {int(starts[op])} but operation {prev} of "
                    f"the same job runs until {int(ends[prev])}"
                )

        # Machine capacity: one operation at a time. Sorting by start time makes the
        # check linear per machine, and only adjacent pairs can overlap once sorted.
        for machine in range(instance.num_machines):
            on_machine = np.flatnonzero(machines == machine)
            if on_machine.size < 2:
                continue
            ordered = on_machine[np.argsort(starts[on_machine], kind="stable")]
            overlap = np.flatnonzero(starts[ordered][1:] < ends[ordered][:-1])
            if overlap.size:
                first = int(overlap[0])
                return Verdict.reject(
                    f"machine {machine} runs operations {int(ordered[first])} and "
                    f"{int(ordered[first + 1])} at the same time"
                )
        return Verdict.ok()

    def score(self, instance: FJSPInstance, solution) -> float:
        machines, starts = self._as_schedule(instance, solution)
        durations = instance.durations[np.arange(instance.num_ops), machines]
        return float((starts + durations).max())

    # ------------------------------------------------------------------ baseline ----

    def baseline(self, instance: FJSPInstance) -> np.ndarray:
        """Earliest-completion dispatching under three priority rules, best of three.

        This is the standard competent answer to a flexible job shop and is what a
        practitioner reaches for first: repeatedly pick a ready operation by a priority
        rule, put it on whichever eligible machine finishes it soonest, and never look
        back. Not a straw man — a submission that merely schedules operations in job
        order loses to it badly.
        """
        best: np.ndarray | None = None
        best_makespan = np.inf
        for rule in BASELINE_RULES:
            schedule = _dispatch(instance, rule)
            makespan = self.score(instance, schedule)
            if makespan < best_makespan:
                best, best_makespan = schedule, makespan
        assert best is not None
        return best

    def describe_instance(self, instance: FJSPInstance) -> dict:
        # The two standard lower bounds on makespan: no job can finish faster than its
        # own chain of fastest options, and no machine can do less than its fair share.
        fastest = np.where(instance.eligible, instance.durations, np.iinfo(np.int64).max).min(axis=1)
        job_bound = max(
            int(fastest[int(instance.op_ptr[j]) : int(instance.op_ptr[j + 1])].sum())
            for j in range(instance.num_jobs)
        )
        return {
            "jobs": instance.num_jobs,
            "operations": instance.num_ops,
            "machines": instance.num_machines,
            "mean_flexibility": float(instance.eligible.sum(axis=1).mean()),
            "job_chain_lower_bound": job_bound,
        }

    # ------------------------------------------------------------------- helpers ----

    @staticmethod
    def _as_schedule(instance: FJSPInstance, solution) -> tuple[np.ndarray, np.ndarray]:
        """Normalise a submission into (machine per operation, start per operation)."""
        if solution is None:
            raise ValueError("solution is None")
        if isinstance(solution, (str, bytes, bytearray, int, float, bool, complex)):
            raise ValueError(f"solution must be a sequence, got {type(solution).__name__}")
        if isinstance(solution, (dict, set, frozenset)):
            raise ValueError(f"solution must be a sequence, got {type(solution).__name__}")

        try:
            array = np.asarray(solution)
        except Exception as exc:  # noqa: BLE001 - attacker-controlled input
            raise ValueError(f"solution could not be read as an array: {exc}") from None

        # dtype.kind, not np.issubdtype(..., np.number): timedelta64 is a subclass of
        # signedinteger and would pass that test, then raise on the arithmetic below.
        if array.dtype.kind not in "biuf":
            raise ValueError(f"solution must be numeric, got dtype {array.dtype}")
        if array.ndim != 2 or array.shape != (instance.num_ops, 2):
            raise ValueError(
                f"solution must have shape ({instance.num_ops}, 2) — a machine and a "
                f"start time per operation — got shape {array.shape}"
            )
        if array.dtype.kind == "f" and not np.all(np.isfinite(array)):
            raise ValueError("solution contains NaN or infinity")
        if not np.all(array == np.floor(array)):
            raise ValueError("machine indices and start times must be integers")
        # Range-checked before the cast: a uint64 near its maximum wraps silently into a
        # plausible int64 value if it is cast first, and a start time large enough to
        # overflow the end-time arithmetic would never be caught at all.
        if array.min() < 0:
            raise ValueError("machine indices and start times must be non-negative")
        if array.max() > MAX_START:
            raise ValueError(f"start time exceeds the maximum of {MAX_START}")

        schedule = array.astype(np.int64)
        machines, starts = schedule[:, 0], schedule[:, 1]
        if machines.max() >= instance.num_machines:
            raise ValueError(f"machine index out of range [0, {instance.num_machines})")
        bad = np.flatnonzero(~instance.eligible[np.arange(instance.num_ops), machines])
        if bad.size:
            op = int(bad[0])
            raise ValueError(
                f"operation {op} cannot run on machine {int(machines[op])}; eligible "
                f"machines are {instance.machines_for(op).tolist()}"
            )
        return machines, starts


# --------------------------------------------------------------------- solvers ----


def _dispatch(instance: FJSPInstance, rule: str) -> np.ndarray:
    """Build a schedule one operation at a time under a priority rule.

    At each step every job offers its next unscheduled operation. The rule picks which
    of those to place; the placement always goes to the eligible machine that would
    finish it soonest. This is the classical non-delay dispatching heuristic.
    """
    num_jobs, num_ops = instance.num_jobs, instance.num_ops
    durations, eligible = instance.durations, instance.eligible
    op_ptr = instance.op_ptr

    machine_free = np.zeros(instance.num_machines, dtype=np.int64)
    job_ready = np.zeros(num_jobs, dtype=np.int64)
    next_op = op_ptr[:-1].copy()

    # Remaining work per job, for MWKR: the fastest option for each operation still to
    # come. Recomputed incrementally as operations are placed.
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

        # Each ready job's best offer: the eligible machine that would finish its next
        # operation soonest, and when that would be.
        offers = {}
        for j in ready:
            op = int(next_op[j])
            candidates = np.flatnonzero(eligible[op])
            completion = (
                np.maximum(machine_free[candidates], job_ready[j]) + durations[op, candidates]
            )
            index = int(np.argmin(completion))
            machine = int(candidates[index])
            offers[j] = (machine, int(max(int(machine_free[machine]), int(job_ready[j]))))

        # Scheduled in time order, with the priority rule as the tie-break among the
        # operations that could start earliest. Letting the rule select outright instead
        # leaves machines idle waiting for one particular job, which costs far more than
        # any rule choice gains.
        floor = min(start for _, start in offers.values())
        startable = [j for j in ready if offers[j][1] <= floor]

        if rule == "MWKR":  # most work remaining first
            job = max(startable, key=lambda j: (int(remaining[j]), -j))
        elif rule == "SPT":  # shortest processing time first
            job = min(startable, key=lambda j: (int(fastest[int(next_op[j])]), j))
        elif rule == "LPT":  # longest processing time first
            job = max(startable, key=lambda j: (int(fastest[int(next_op[j])]), -j))
        else:  # pragma: no cover - guarded by BASELINE_RULES
            raise ValueError(f"unknown dispatching rule {rule!r}")

        op = int(next_op[job])
        pick, start = offers[job]
        schedule[op] = (pick, start)
        end = start + int(durations[op, pick])
        machine_free[pick] = end
        job_ready[job] = end
        remaining[job] -= int(fastest[op])
        next_op[job] += 1
    return schedule


def _machine_orders(instance: FJSPInstance, schedule: np.ndarray) -> list[list[int]]:
    """The operation sequence each machine runs, read off a schedule's start times."""
    machines, starts = schedule[:, 0], schedule[:, 1]
    orders: list[list[int]] = []
    for machine in range(instance.num_machines):
        on_machine = np.flatnonzero(machines == machine)
        ordered = on_machine[np.argsort(starts[on_machine], kind="stable")]
        orders.append([int(o) for o in ordered])
    return orders


def _decode(
    instance: FJSPInstance, assignment: np.ndarray, orders: list[list[int]]
) -> np.ndarray | None:
    """Turn an assignment plus per-machine sequences into the earliest schedule they allow.

    This is the longest-path computation on the disjunctive graph: precedence edges
    within a job, sequence edges along each machine. Returns None when the two sets of
    edges contradict each other and form a cycle, which a reassignment move can easily
    produce and which is not a schedule at all.
    """
    num_ops = instance.num_ops
    preds: list[list[int]] = [[] for _ in range(num_ops)]
    indegree = np.zeros(num_ops, dtype=np.int64)
    for op in range(num_ops):
        prev = instance.predecessor(op)
        if prev >= 0:
            preds[op].append(prev)
            indegree[op] += 1
    for sequence in orders:
        for earlier, later in zip(sequence, sequence[1:]):
            preds[later].append(earlier)
            indegree[later] += 1

    durations = instance.durations[np.arange(num_ops), assignment]
    start = np.zeros(num_ops, dtype=np.int64)
    queue = [op for op in range(num_ops) if indegree[op] == 0]
    successors: list[list[int]] = [[] for _ in range(num_ops)]
    for op in range(num_ops):
        for p in preds[op]:
            successors[p].append(op)

    seen = 0
    while queue:
        op = queue.pop()
        seen += 1
        end = int(start[op]) + int(durations[op])
        for nxt in successors[op]:
            if end > start[nxt]:
                start[nxt] = end
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)
    if seen != num_ops:
        return None  # cycle: these sequences and this assignment are incompatible

    schedule = np.empty((num_ops, 2), dtype=np.int64)
    schedule[:, 0] = assignment
    schedule[:, 1] = start
    return schedule


def _makespan(instance: FJSPInstance, schedule: np.ndarray) -> int:
    durations = instance.durations[np.arange(instance.num_ops), schedule[:, 0]]
    return int((schedule[:, 1] + durations).max())


def _critical_ops(instance: FJSPInstance, schedule: np.ndarray) -> list[int]:
    """Operations on a longest path: the only ones whose move can shorten the schedule.

    Walked backwards from whichever operation finishes last, stepping to whichever
    predecessor — job or machine — ends exactly when this one starts. Moving anything
    off the critical path cannot change the makespan, so a local search that does not
    restrict itself to these wastes nearly all of its budget.
    """
    durations = instance.durations[np.arange(instance.num_ops), schedule[:, 0]]
    starts = schedule[:, 1]
    ends = starts + durations
    orders = _machine_orders(instance, schedule)
    machine_prev = {}
    for sequence in orders:
        for earlier, later in zip(sequence, sequence[1:]):
            machine_prev[later] = earlier

    op = int(np.argmax(ends))
    path = [op]
    while True:
        prev_job = instance.predecessor(op)
        prev_machine = machine_prev.get(op, -1)
        step = -1
        for candidate in (prev_job, prev_machine):
            if candidate >= 0 and int(ends[candidate]) == int(starts[op]):
                step = candidate
                break
        if step < 0:
            break
        path.append(step)
        op = step
    return path


def _dispatch_fixed(instance: FJSPInstance, assignment: np.ndarray, rule: str) -> np.ndarray:
    """Dispatch with the machine for every operation already decided.

    The baseline's dispatcher chooses the machine as it goes, which is exactly the
    decision the rebalancing phase wants to take away from it. Here the assignment is an
    input and only the sequencing is left to the rule.
    """
    num_jobs, num_ops = instance.num_jobs, instance.num_ops
    durations, eligible = instance.durations, instance.eligible
    op_ptr = instance.op_ptr

    machine_free = np.zeros(instance.num_machines, dtype=np.int64)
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

        # Scheduled in time order, not in priority order. Picking by priority alone and
        # then starting the chosen operation at max(machine free, job ready) leaves a
        # machine standing idle while it waits for one particular job, which is how the
        # first version of this threw away everything the rebalancing had won. The
        # priority rule is the tie-break, not the selector.
        def earliest(j: int) -> int:
            op = int(next_op[j])
            return int(max(int(machine_free[int(assignment[op])]), int(job_ready[j])))

        floor = min(earliest(j) for j in ready)
        startable = [j for j in ready if earliest(j) <= floor]
        if rule == "LPT":
            job = max(startable, key=lambda j: (int(fastest[int(next_op[j])]), -j))
        elif rule == "ECT":
            job = min(
                startable,
                key=lambda j: (int(durations[int(next_op[j]), int(assignment[int(next_op[j])])]), j),
            )
        else:  # MWKR
            job = max(startable, key=lambda j: (int(remaining[j]), -j))

        op = int(next_op[job])
        machine = int(assignment[op])
        start = int(max(int(machine_free[machine]), int(job_ready[job])))
        schedule[op] = (machine, start)
        end = start + int(durations[op, machine])
        machine_free[machine] = end
        job_ready[job] = end
        remaining[job] -= int(fastest[op])
        next_op[job] += 1
    return schedule


def _balance_assignment(instance: FJSPInstance, assignment: np.ndarray) -> np.ndarray:
    """Shift work off the most loaded machines until the heaviest load stops falling.

    This is the move the baseline cannot make and the reason its bottleneck schedules
    stall. Earliest-completion dispatching sends each operation wherever it finishes
    soonest, which on a shop with a few fast, widely eligible machines means piling
    nearly all the work onto them; the makespan then equals the load on those machines
    and no amount of resequencing touches it. Every single reassignment *adds* total
    work, because the alternative machine is slower, so a search that only accepts a
    shorter makespan sits on a plateau. Balancing on machine load instead of on makespan
    is what gets off it.
    """
    durations = instance.durations
    assignment = assignment.copy()
    ops_on = [list(np.flatnonzero(assignment == m)) for m in range(instance.num_machines)]
    load = np.array(
        [int(sum(int(durations[o, m]) for o in ops_on[m])) for m in range(instance.num_machines)],
        dtype=np.int64,
    )

    for _ in range(STRONGER_MAX_BALANCE_MOVES):
        heaviest = int(np.argmax(load))
        best_move, best_peak = None, int(load.max())
        for op in ops_on[heaviest]:
            for machine in instance.machines_for(op):
                machine = int(machine)
                if machine == heaviest:
                    continue
                trial = load.copy()
                trial[heaviest] -= int(durations[op, heaviest])
                trial[machine] += int(durations[op, machine])
                peak = int(trial.max())
                if peak < best_peak:
                    best_move, best_peak = (int(op), machine), peak
        if best_move is None:
            break
        op, machine = best_move
        ops_on[heaviest].remove(op)
        ops_on[machine].append(op)
        load[heaviest] -= int(durations[op, heaviest])
        load[machine] += int(durations[op, machine])
        assignment[op] = machine
    return assignment


def _apply_reassign(
    instance: FJSPInstance, best: np.ndarray, orders: list[list[int]], op: int, machine: int
) -> np.ndarray | None:
    """Move one operation to another eligible machine, inserting it by start time."""
    assignment = best[:, 0].copy()
    assignment[op] = machine
    trial = [[o for o in sequence if o != op] for sequence in orders]
    position = len(trial[machine])
    for index, other in enumerate(trial[machine]):
        if int(best[other, 1]) > int(best[op, 1]):
            position = index
            break
    trial[machine].insert(position, op)
    return _decode(instance, assignment, trial)


def _apply_swap(
    instance: FJSPInstance, best: np.ndarray, orders: list[list[int]], earlier: int, later: int
) -> np.ndarray | None:
    """Reverse two consecutive operations on one machine — the classical N1 move."""
    machine = int(best[earlier, 0])
    sequence = list(orders[machine])
    try:
        i, j = sequence.index(earlier), sequence.index(later)
    except ValueError:  # pragma: no cover - the pair came from this machine's own order
        return None
    if j != i + 1:
        return None
    sequence[i], sequence[j] = sequence[j], sequence[i]
    trial = list(orders)
    trial[machine] = sequence
    return _decode(instance, best[:, 0].copy(), trial)


def stronger_solver(instance: FJSPInstance) -> np.ndarray:
    """Dispatching, then critical-path local search — the competition's proof of headroom.

    Not shipped to miners. The baseline decides assignment and sequence together,
    greedily, in one forward pass, and the cost of an early choice only becomes visible
    much later. This solver keeps the schedule as an explicit disjunctive graph and
    repairs it, using the two moves a forward dispatcher structurally cannot make:

    * **Critical-block reversal.** Two operations adjacent on the same machine and both
      on the critical path get their order swapped. This is the classical N1
      neighbourhood from the job-shop literature, and it is the move that does most of
      the work — reversing a critical machine arc is the only way to shorten the
      longest path without touching assignment at all.
    * **Critical reassignment.** An operation on the critical path is moved to another
      machine it is allowed to use. This is the flexible half of the problem, and it is
      what lets a schedule stop feeding a bottleneck.

    Only operations on a longest path are considered: moving anything else cannot change
    the makespan, so a search that does not restrict itself there spends almost all of
    its budget learning nothing.

    Work is capped by STRONGER_MAX_ITERATIONS and STRONGER_MAX_MOVES_PER_ITERATION. An
    unbounded reference solver is how an audit run hangs.
    """
    challenge = JobShopScheduling()

    # Starting points: every dispatching rule the baseline knows, plus the same rules
    # run again under a workload-rebalanced assignment. The rebalanced ones usually
    # begin *worse* and end better, so none of them is judged before its descent.
    starts = [_dispatch(instance, rule) for rule in BASELINE_RULES]
    balanced = _balance_assignment(instance, starts[0][:, 0].copy())
    starts += [_dispatch_fixed(instance, balanced, rule) for rule in ("ECT", "MWKR")]

    # Deterministic perturbation stream. A fixed constant seed through openkit.rng, not
    # a clock and not global numpy state: the reference solver has to give the same
    # answer on every run or the audit's headroom figure is noise.
    rng = generator(derive(bytes(SEED_BYTES), "fjsp-stronger-solver"))

    best, best_makespan = starts[0], _makespan(instance, starts[0])
    for schedule in starts:
        current = _local_search(instance, schedule)
        current_makespan = _makespan(instance, current)
        if current_makespan < best_makespan:
            best, best_makespan = current, current_makespan

        # Iterated local search. A plain descent stops at the first local optimum, and
        # on a job shop that optimum is nowhere near the floor. Kicking the schedule
        # with a few random critical-arc reversals and descending again is the cheapest
        # thing that keeps making progress.
        for _ in range(STRONGER_MAX_RESTARTS):
            kicked = _perturb(instance, current, rng)
            if kicked is None:
                break
            kicked = _local_search(instance, kicked)
            kicked_makespan = _makespan(instance, kicked)
            if kicked_makespan < best_makespan:
                best, best_makespan = kicked, kicked_makespan
            # Walk from the kicked solution whether or not it improved the record, so
            # the search can cross a ridge instead of rattling inside one basin.
            current, current_makespan = kicked, kicked_makespan
    return best


def _perturb(
    instance: FJSPInstance, schedule: np.ndarray, rng: np.random.Generator
) -> np.ndarray | None:
    """Reverse a few random critical machine arcs, accepting the damage."""
    current = schedule
    for _ in range(STRONGER_PERTURBATION_SIZE):
        orders = _machine_orders(instance, current)
        path = _critical_ops(instance, current)
        arcs = [
            (predecessor, successor)
            for successor, predecessor in zip(path, path[1:])
            if int(current[successor, 0]) == int(current[predecessor, 0])
        ]
        if not arcs:
            return None if current is schedule else current
        earlier, later = arcs[int(rng.integers(0, len(arcs)))]
        kicked = _apply_swap(instance, current, orders, earlier, later)
        if kicked is None:
            return None if current is schedule else current
        current = kicked
    return current


def _local_search(instance: FJSPInstance, schedule: np.ndarray) -> np.ndarray:
    """Critical-path descent: block reversals and reassignments, first improvement."""
    best = schedule
    best_makespan = _makespan(instance, best)

    for _ in range(STRONGER_MAX_ITERATIONS):
        orders = _machine_orders(instance, best)
        # The path comes back last-operation-first, so each consecutive pair is
        # (successor, predecessor).
        path = _critical_ops(instance, best)

        moves: list[tuple] = []
        for successor, predecessor in zip(path, path[1:]):
            if int(best[successor, 0]) == int(best[predecessor, 0]):
                moves.append(("swap", predecessor, successor))
        for op in path:
            for machine in instance.machines_for(op):
                if int(machine) != int(best[op, 0]):
                    moves.append(("move", op, int(machine)))

        improved = False
        for kind, first, second in moves[:STRONGER_MAX_MOVES_PER_ITERATION]:
            candidate = (
                _apply_swap(instance, best, orders, first, second)
                if kind == "swap"
                else _apply_reassign(instance, best, orders, first, second)
            )
            if candidate is None:
                continue
            makespan = _makespan(instance, candidate)
            if makespan < best_makespan:
                best, best_makespan = candidate, makespan
                improved = True
                break
        if not improved:
            break
    return best
