"""cvrp_mixed gym_v1 REFEREE (the scorer sandbox, run by convention at /app/referee.py).

Holds everything the submission must not see: instance generation, the time-window
reference solution the generator is built on, feasibility checking, the reference solver
and the scoring rule. Drives the player over the per-job network and writes
/data/result.json plus one record per task.

The task is CVRPTW: a fleet of identical vehicles leaves one depot, serves every customer
exactly once inside its time window and returns before the horizon. Travel time is
Euclidean distance; total distance is the objective and less is better. Capacity wants
geographically compact routes, the windows want routes ordered by the clock, and those two
orders disagree — which is the whole difficulty.

Instance family for this competition: half clustered and half scattered customers (Solomon's RC family) served by a small vehicle. Capacity and the clock bind at once and pull in opposite directions: the compact route the geometry wants is rarely the ordering the windows allow.

Provenance: CVRP is due to Dantzig & Ramser (1959); the time-window variant and the
clustered / random / mixed instance geographies are Solomon (1987). Instances are generated
in the Solomon *style*, not reproductions of his published instances. Vehicle routing also
appears as a challenge on The Innovation Game (tig-foundation/tig-monorepo, MIT).
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from gym_v1.client import PlayerClient, PlayerError
from gym_v1.referee import GameResult, Referee, RefereeContext

HISTORY_DIR = Path("/data/history")
RECORD_FORMAT = "cvrp_mixed/1"

#: Customer geography for this competition. One of Solomon's three families; the other two
#: are separate competitions, because a solver tuned for clusters is not the same solver.
LAYOUT = "mixed"

#: Service duration at every customer. Constant across the family, so it is not a task
#: condition.
SERVICE_TIME = 10.0

#: Slack when comparing floating-point clocks and loads. The windows are laid over a
#: reference solution whose arrival times are themselves floats, so an exact comparison
#: would occasionally reject the very plan that defined the window.
TIME_EPS = 1e-6

#: Per-task wall clock the player gets to answer. A boundary, not a quantity: it decides
#: whether a response counted at all, never how much it was worth. Nothing in raw_score is
#: measured in wall-clock time, so a throttled host changes nothing about the result.
DEADLINE_MS = 2000

#: Bound on the reference solver's improvement search. An unbounded reference solver is the
#: standard way a scoring run stops looking like a check and starts looking like a hang.
REFERENCE_PASSES = 4


def _task_rng(seed: int, index: int, label: str) -> np.random.Generator:
    """Deterministic per-task, per-structure randomness.

    Everything derives from the platform's injected SEED and the task index, so the round
    regenerates identically in the referee wherever it runs, and a miner who cannot see the
    seed cannot precompute the draw. Separate labels keep the coordinates stable when the
    window sampling changes.
    """
    payload = f"apex-cvrp-mixed-v1|{seed}|{index}|{label}".encode()
    digest = hashlib.blake2b(payload, digest_size=32).digest()
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(int.from_bytes(digest, "little"))))


def _layout_points(rng: np.random.Generator, n: int) -> np.ndarray:
    """Solomon-style customer geography: clustered, uniform random, or half of each."""

    def clustered(count: int) -> np.ndarray:
        if count <= 0:
            return np.empty((0, 2), dtype=np.float64)
        n_clusters = max(2, count // 12)
        centres = rng.uniform(10.0, 90.0, size=(n_clusters, 2))
        which = rng.integers(0, n_clusters, size=count)
        return np.clip(centres[which] + rng.normal(0.0, 6.0, size=(count, 2)), 0.0, 100.0)

    def uniform(count: int) -> np.ndarray:
        if count <= 0:
            return np.empty((0, 2), dtype=np.float64)
        return rng.uniform(0.0, 100.0, size=(count, 2))

    if LAYOUT == "clustered":
        return clustered(n)
    if LAYOUT == "random":
        return uniform(n)
    half = n // 2
    return np.vstack([clustered(half), uniform(n - half)])


def _windows(
    rng: np.random.Generator,
    n: int,
    demands: np.ndarray,
    distance: np.ndarray,
    capacity: int,
    tw_width: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Lay time windows over a feasible reference solution.

    Windows drawn independently of the geometry produce instances that are often infeasible
    outright, and an infeasible instance is indistinguishable from a broken verifier when a
    miner hits it. So a random capacity-feasible set of routes is simulated first and each
    window is centred on that route's arrival time. The instance is then feasible by
    construction and the horizon is the reference plan's latest return.

    A useful consequence: every customer is reachable on a route of its own, because the
    reference arrival time is at least the direct depot distance by the triangle inequality.
    Any heuristic therefore has a feasible fallback and can never be left with a customer it
    cannot place.
    """
    ready = np.zeros(n + 1, dtype=np.float64)
    due = np.zeros(n + 1, dtype=np.float64)

    order = [int(c) for c in rng.permutation(n) + 1]
    routes: list[list[int]] = []
    current: list[int] = []
    load = 0
    for cust in order:
        demand = int(demands[cust])
        if current and load + demand > capacity:
            routes.append(current)
            current, load = [], 0
        current.append(cust)
        load += demand
    if current:
        routes.append(current)

    worst_return = 0.0
    for route in routes:
        clock = 0.0
        prev = 0
        for cust in route:
            clock += float(distance[prev][cust])
            arrival = clock
            ready[cust] = max(0.0, arrival - float(rng.uniform(0.0, tw_width)))
            due[cust] = arrival + float(rng.uniform(0.0, tw_width))
            clock = arrival + SERVICE_TIME
            prev = cust
        worst_return = max(worst_return, clock + float(distance[prev][0]))

    horizon = math.ceil(worst_return) + 1.0
    ready[0] = 0.0
    due[0] = horizon
    return ready, due, horizon


def build_instance(seed: int, index: int, conditions: dict[str, Any]) -> dict[str, Any]:
    """Build one routing instance from the round seed and the task's conditions."""
    n = int(conditions["n"])
    capacity = int(conditions["capacity"])
    demand_max = int(conditions["demand_max"])
    tw_width = float(conditions["tw_width"])

    coords = np.empty((n + 1, 2), dtype=np.float64)
    coords[0] = (50.0, 50.0)  # depot, centred
    coords[1:] = _layout_points(_task_rng(seed, index, "coords"), n)

    demands = np.zeros(n + 1, dtype=np.int64)
    demands[1:] = _task_rng(seed, index, "demands").integers(1, demand_max + 1, size=n, dtype=np.int64)

    diff = coords[:, None, :] - coords[None, :, :]
    distance = np.sqrt((diff * diff).sum(axis=-1))

    ready, due, horizon = _windows(
        _task_rng(seed, index, "windows"), n, demands, distance, capacity, tw_width
    )

    service = np.full(n + 1, SERVICE_TIME, dtype=np.float64)
    service[0] = 0.0

    return {
        "n": n,
        "coords": coords,
        "demands": demands,
        "ready": ready,
        "due": due,
        "service": service,
        "distance": distance,
        "capacity": capacity,
        "horizon": horizon,
    }


def observation_for(instance: dict[str, Any]) -> dict[str, Any]:
    """What the player is given: the instance, and nothing else about the round.

    Built field by field rather than by handing over the instance object, so no ground
    truth — the generator's reference plan, the reference solver's answer, the seed — can
    ride along by accident. The distance matrix is omitted and the coordinates given
    instead: it is derivable in one line and a 180x180 float matrix per task is not worth
    the wire.
    """
    return {
        "coords": instance["coords"].tolist(),
        "demands": instance["demands"].tolist(),
        "ready": instance["ready"].tolist(),
        "due": instance["due"].tolist(),
        "service": instance["service"].tolist(),
        "capacity": instance["capacity"],
        "horizon": instance["horizon"],
        "n": instance["n"],
    }


def normalise_routes(instance: dict[str, Any], action: Any) -> list[list[int]] | str:
    """Turn a player response into a list of routes, or return a rejection reason.

    Every response is attacker-controlled input. Anything malformed resolves to a reason
    string the caller turns into a deliberate zero — never an exception, never a default
    that carries credit.

    Accepts a list of routes, a list of arrays, or a 2-D array of equal-length routes padded
    with zeros (the depot index is never a customer, so it is safe padding).
    """
    n = instance["n"]
    if action is None:
        return "no action returned"
    if isinstance(action, (str, bytes, bytearray, int, float, bool, dict, set)):
        return f"solution must be a sequence of routes, got {type(action).__name__}"

    if isinstance(action, np.ndarray):
        if action.ndim != 2:
            return f"array solution must be 2-D (routes x stops), got shape {action.shape}"
        raw_routes: list[Any] = [action[i] for i in range(action.shape[0])]
    else:
        try:
            raw_routes = list(action)
        except TypeError as exc:
            return f"solution is not iterable: {exc}"

    routes: list[list[int]] = []
    seen: set[int] = set()
    for position, raw in enumerate(raw_routes):
        if isinstance(raw, (str, bytes, bytearray, int, float, bool, dict, set)):
            return f"route {position} must be a sequence of customer indices, got {type(raw).__name__}"
        try:
            row = np.asarray(raw)
        except Exception:  # noqa: BLE001
            return f"route {position} could not be read as an array"
        if row.size == 0:
            continue  # an empty route is a vehicle left in the yard: harmless
        # dtype.kind, not issubdtype(..., np.number): timedelta64 subclasses signedinteger,
        # passes that test, then raises on np.floor below.
        if row.dtype.kind not in "biuf":
            return f"route {position} must be numeric, got dtype {row.dtype}"
        if row.ndim != 1:
            return f"route {position} must be 1-D, got shape {row.shape}"
        if row.dtype.kind == "f":
            if not np.all(np.isfinite(row)):
                return f"route {position} contains NaN or infinity"
            if not np.all(row == np.floor(row)):
                return f"route {position} must contain whole-number indices"
        # Converted elementwise from the original array rather than through
        # astype(np.int64): a uint64 near its maximum wraps silently into a plausible
        # index under the cast.
        try:
            stops = [int(x) for x in row if int(x) != 0]
        except (ValueError, OverflowError, TypeError):
            return f"route {position} contains a value that is not an index"
        for cust in stops:
            if cust < 1 or cust > n:
                return f"customer index {cust} outside [1, {n}]"
            if cust in seen:
                return f"customer {cust} appears on more than one route"
            seen.add(cust)
        if stops:
            routes.append(stops)

    if len(seen) != n:
        missing = sorted(set(range(1, n + 1)) - seen)
        return f"{len(missing)} customer(s) unserved, e.g. {missing[:5]}"
    return routes


def check_feasible(instance: dict[str, Any], routes: list[list[int]]) -> str:
    """Return "" if every route respects capacity, windows and the horizon, else a reason."""
    dist = instance["distance"]
    for position, route in enumerate(routes):
        load = int(instance["demands"][route].sum())
        if load > instance["capacity"]:
            return f"route {position} carries {load} > capacity {instance['capacity']}"
        clock = 0.0
        prev = 0
        for cust in route:
            clock += float(dist[prev, cust])
            if clock < float(instance["ready"][cust]):
                clock = float(instance["ready"][cust])
            if clock > float(instance["due"][cust]) + TIME_EPS:
                return (
                    f"customer {cust} served at {clock:.3f}, after its window closes at "
                    f"{float(instance['due'][cust]):.3f}"
                )
            clock += float(instance["service"][cust])
            prev = cust
        clock += float(dist[prev, 0])
        if clock > instance["horizon"] + TIME_EPS:
            return f"route {position} returns at {clock:.3f}, after the horizon {instance['horizon']:.3f}"
    return ""


def plan_distance(instance: dict[str, Any], routes: list[list[int]]) -> float:
    """Total distance driven, rounded to six decimals.

    Rounded deliberately: two plans over the same routes can otherwise differ in the last
    bit purely from the order the legs were summed in, which reads as one beating the other.
    """
    dist = instance["distance"]
    total = 0.0
    for route in routes:
        prev = 0
        for cust in route:
            total += float(dist[prev, cust])
            prev = cust
        total += float(dist[prev, 0])
    return round(total, 6)


# --------------------------------------------------------------------------- solvers


def _timings(
    route: list[int],
    dist: list[list[float]],
    ready: list[float],
    due: list[float],
    service: list[float],
    horizon: float,
) -> tuple[list[float], list[float]]:
    """Earliest service starts, and the latest start each position can still tolerate.

    `latest[i]` is what makes the push-forward test O(1): instead of re-simulating the tail
    after a trial insertion, compare the delayed arrival against this bound.
    """
    start: list[float] = []
    clock = 0.0
    prev = 0
    for cust in route:
        clock += dist[prev][cust]
        if clock < ready[cust]:
            clock = ready[cust]
        start.append(clock)
        clock += service[cust]
        prev = cust

    size = len(route)
    latest = [0.0] * size
    for i in range(size - 1, -1, -1):
        cust = route[i]
        if i == size - 1:
            limit = horizon - service[cust] - dist[cust][0]
        else:
            limit = latest[i + 1] - service[cust] - dist[cust][route[i + 1]]
        latest[i] = min(due[cust], limit)
    return start, latest


def _sequential_insertion(inst: dict[str, Any]) -> list[list[int]]:
    """Solomon I1: open a route on the farthest unrouted customer, then cheapest-insert."""
    dist = inst["distance"].tolist()
    ready = inst["ready"].tolist()
    due = inst["due"].tolist()
    service = inst["service"].tolist()
    demand = [int(d) for d in inst["demands"]]
    capacity = inst["capacity"]
    horizon = inst["horizon"]

    # A list, not a set: set iteration order is an invisible dependency and a reference
    # solver whose answer depends on it does not reproduce.
    unrouted = list(range(1, inst["n"] + 1))
    routes: list[list[int]] = []

    while unrouted:
        seed_customer = max(unrouted, key=lambda c: (dist[0][c], -c))
        unrouted.remove(seed_customer)
        route = [seed_customer]
        load = demand[seed_customer]
        start, latest = _timings(route, dist, ready, due, service, horizon)

        while True:
            best_cost = math.inf
            best_customer = -1
            best_position = -1
            for cust in unrouted:
                if load + demand[cust] > capacity:
                    continue
                for pos in range(len(route) + 1):
                    prev = route[pos - 1] if pos > 0 else 0
                    nxt = route[pos] if pos < len(route) else 0
                    depart_prev = (start[pos - 1] + service[prev]) if pos > 0 else 0.0
                    arrive = depart_prev + dist[prev][cust]
                    begin = arrive if arrive > ready[cust] else ready[cust]
                    if begin > due[cust] + TIME_EPS:
                        continue
                    depart = begin + service[cust]
                    if pos < len(route):
                        arrive_next = depart + dist[cust][nxt]
                        begin_next = arrive_next if arrive_next > ready[nxt] else ready[nxt]
                        if begin_next > latest[pos] + TIME_EPS:
                            continue
                    elif depart + dist[cust][0] > horizon + TIME_EPS:
                        continue
                    cost = dist[prev][cust] + dist[cust][nxt] - dist[prev][nxt]
                    if cost < best_cost:
                        best_cost, best_customer, best_position = cost, cust, pos

            if best_customer < 0:
                break
            route.insert(best_position, best_customer)
            load += demand[best_customer]
            unrouted.remove(best_customer)
            start, latest = _timings(route, dist, ready, due, service, horizon)

        routes.append(route)

    return routes


def _route_feasible(
    route: list[int],
    dist: list[list[float]],
    ready: list[float],
    due: list[float],
    service: list[float],
    demand: list[int],
    capacity: int,
    horizon: float,
) -> bool:
    load = 0
    clock = 0.0
    prev = 0
    for cust in route:
        load += demand[cust]
        if load > capacity:
            return False
        clock += dist[prev][cust]
        if clock < ready[cust]:
            clock = ready[cust]
        if clock > due[cust] + TIME_EPS:
            return False
        clock += service[cust]
        prev = cust
    return clock + dist[prev][0] <= horizon + TIME_EPS


def reference_plan(inst: dict[str, Any]) -> list[list[int]]:
    """I1 construction followed by a bounded, feasibility-preserving local search.

    This is the yardstick every task is scored against. It is a real algorithm rather than a
    straw man: relocate moves one customer anywhere in the plan, or-opt moves a pair
    (forwards or reversed) and 2-opt reverses an intra-route segment.

    Every candidate move is screened by an O(1) distance delta FIRST and only then checked
    for capacity and clock feasibility. That ordering is the whole performance story: an
    earlier revision re-measured whole routes inside the quadruple loop and took over 110
    seconds on a single large instance, which at 200 tasks is a referee that never finishes.
    The deltas are O(1), the passes are capped at REFERENCE_PASSES, and the solver lands in
    tens of milliseconds per instance. Do not "simplify" the deltas back into full
    re-evaluation.
    """
    dist = inst["distance"].tolist()
    ready = inst["ready"].tolist()
    due = inst["due"].tolist()
    service = inst["service"].tolist()
    demand = [int(d) for d in inst["demands"]]
    capacity = inst["capacity"]
    horizon = inst["horizon"]

    def feasible(route: list[int]) -> bool:
        return _route_feasible(route, dist, ready, due, service, demand, capacity, horizon)

    routes = [list(r) for r in _sequential_insertion(inst)]
    loads = [sum(demand[c] for c in r) for r in routes]

    def removal_gain(route: list[int], pos: int, length: int) -> float:
        """Distance saved by lifting `length` customers out of `route` at `pos`. O(1)."""
        prev = route[pos - 1] if pos > 0 else 0
        nxt = route[pos + length] if pos + length < len(route) else 0
        inner = sum(dist[route[i]][route[i + 1]] for i in range(pos, pos + length - 1))
        return dist[prev][route[pos]] + inner + dist[route[pos + length - 1]][nxt] - dist[prev][nxt]

    def insertion_cost(route: list[int], at: int, chain: list[int]) -> float:
        """Extra distance from splicing `chain` into `route` at `at`. O(1)."""
        prev = route[at - 1] if at > 0 else 0
        nxt = route[at] if at < len(route) else 0
        inner = sum(dist[chain[i]][chain[i + 1]] for i in range(len(chain) - 1))
        return dist[prev][chain[0]] + inner + dist[chain[-1]][nxt] - dist[prev][nxt]

    for _ in range(REFERENCE_PASSES):
        improved = False

        # --- relocate / or-opt: move a chain of one or two customers somewhere cheaper
        for chain_len in (1, 2):
            for src_idx in range(len(routes)):
                pos = 0
                while pos + chain_len <= len(routes[src_idx]):
                    src = routes[src_idx]
                    chain = src[pos : pos + chain_len]
                    chain_demand = sum(demand[c] for c in chain)
                    gain = removal_gain(src, pos, chain_len)
                    remainder = src[:pos] + src[pos + chain_len :]
                    if not feasible(remainder):
                        pos += 1
                        continue

                    best_delta = 1e-9
                    best_target = best_insert = -1
                    best_piece: list[int] = chain
                    for dst_idx in range(len(routes)):
                        same = dst_idx == src_idx
                        dst = remainder if same else routes[dst_idx]
                        if not same and loads[dst_idx] + chain_demand > capacity:
                            continue
                        for at in range(len(dst) + 1):
                            for piece in ((chain,) if chain_len == 1 else (chain, chain[::-1])):
                                delta = gain - insertion_cost(dst, at, piece)
                                if delta <= best_delta:
                                    continue
                                candidate = dst[:at] + list(piece) + dst[at:]
                                if feasible(candidate):
                                    best_delta = delta
                                    best_target, best_insert = dst_idx, at
                                    best_piece = list(piece)

                    if best_target < 0:
                        pos += 1
                        continue

                    if best_target == src_idx:
                        routes[src_idx] = remainder[:best_insert] + best_piece + remainder[best_insert:]
                    else:
                        routes[src_idx] = remainder
                        loads[src_idx] -= chain_demand
                        dst = routes[best_target]
                        routes[best_target] = dst[:best_insert] + best_piece + dst[best_insert:]
                        loads[best_target] += chain_demand
                    improved = True
                    pos = 0

        # Drop emptied vehicles, keeping loads aligned with routes.
        kept = [i for i, r in enumerate(routes) if r]
        routes = [routes[i] for i in kept]
        loads = [loads[i] for i in kept]

        # --- 2-opt: reverse an intra-route segment, screened by its O(1) delta
        for idx in range(len(routes)):
            route = routes[idx]
            size = len(route)
            if size < 4:
                continue
            for _sweep in range(3):
                changed = False
                for i in range(size - 1):
                    before = route[i - 1] if i > 0 else 0
                    for j in range(i + 2, size):
                        after = route[j + 1] if j + 1 < size else 0
                        delta = (
                            dist[before][route[j]]
                            + dist[route[i]][after]
                            - dist[before][route[i]]
                            - dist[route[j]][after]
                        )
                        if delta >= -1e-9:
                            continue
                        candidate = route[:i] + route[i : j + 1][::-1] + route[j + 1 :]
                        if feasible(candidate):
                            route = candidate
                            changed = True
                            improved = True
                            break
                    else:
                        continue
                    break
                if not changed:
                    break
            routes[idx] = route

        if not improved:
            break

    return [r for r in routes if r]


def write_record(index: int, record: dict[str, Any]) -> None:
    """Persist one task's record. Best-effort: a failed write never changes a score."""
    try:
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        (HISTORY_DIR / f"task-{index:04d}.json").write_text(json.dumps(record, indent=2))
    except Exception as exc:  # noqa: BLE001
        print(f"record write failed for task {index}: {exc}", file=sys.stderr)


class MixedRoutingReferee(Referee):
    def play_game(self, ctx: RefereeContext, players: list[PlayerClient]) -> GameResult:
        started = time.monotonic()
        config = ctx.config or {}
        tasks = config.get("tasks", [])
        player = players[0]

        ratios: list[float] = []
        summary: list[dict[str, Any]] = []
        solved = 0

        for index, task in enumerate(tasks):
            conditions = {k: task[k] for k in ("n", "capacity", "demand_max", "tw_width")}
            instance = build_instance(ctx.seed, index, conditions)
            reference = plan_distance(instance, reference_plan(instance))

            try:
                action = player.act(observation=observation_for(instance), deadline_ms=DEADLINE_MS)
                fault = ""
            except PlayerError as exc:
                action, fault = None, f"player fault: {exc}"
            except Exception as exc:  # noqa: BLE001
                # Anything the transport can raise — a malformed body, a reset connection, a
                # decode failure — resolves to a scored zero for this task. An exception
                # escaping here would be a referee failure charged to the competition rather
                # than to the submission, which would make crashing the scorer pay better
                # than answering badly.
                action, fault = None, f"player fault: {type(exc).__name__}"

            outcome = normalise_routes(instance, action) if not fault else fault
            if isinstance(outcome, str):
                reason, value, ratio = (fault or outcome), 0.0, 0.0
            else:
                infeasible = check_feasible(instance, outcome)
                if infeasible:
                    reason, value, ratio = infeasible, 0.0, 0.0
                else:
                    value = plan_distance(instance, outcome)
                    if value <= 0.0:
                        reason, ratio = "plan has zero length", 0.0
                    else:
                        reason = "scored"
                        # Lower distance is better, so the ratio is reference/submission:
                        # a plan shorter than the reference scores above 1. Bounded above so
                        # one task cannot carry the mean, and every task is required — a
                        # rejected task contributes 0.0 rather than leaving the denominator.
                        ratio = min(5.0, reference / value)
                        solved += 1

            ratios.append(ratio)
            row = {
                "format": RECORD_FORMAT,
                "task": task.get("task_name", f"task-{index}"),
                "conditions": conditions,
                "terminal_reason": reason,
                "reference_distance": reference,
                "submitted_distance": value,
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
    MixedRoutingReferee().run()
