"""Capacitated vehicle routing with time windows (CVRPTW).

A fleet of identical vehicles leaves a single depot, serves every customer exactly once,
and returns. Each customer has a demand that counts against the vehicle's capacity, a
service duration, and a time window: a vehicle may arrive early and wait, but it may not
begin service after the window closes. Travel time equals Euclidean distance. The
objective is the total distance driven, and lower is better.

What makes this hard is that the two constraints pull against each other. Capacity wants
geographically compact routes; time windows want routes ordered by clock, which is often
the opposite order. A tour that is excellent for pure CVRP is frequently infeasible once
the windows are applied, and the repair is rarely local.

Note that an incomplete answer is not a cheap answer here. Every customer must appear on
exactly one route, so the empty solution is infeasible rather than merely bad — unlike a
knapsack, where selecting nothing is a legal, worthless answer.

Provenance: the Capacitated Vehicle Routing Problem is due to Dantzig & Ramser (1959);
the time-window variant and its canonical benchmark instance families (C/R/RC, clustered,
random and mixed customer geographies) are due to Solomon (1987). Vehicle routing is also
featured as a challenge on The Innovation Game (tig-foundation/tig-monorepo, MIT
licensed). Instances here are generated in the Solomon *style* — clustered, random and
mixed layouts, integer demands, windows laid over a feasible reference solution — rather
than being a reproduction of Solomon's published instances or of TIG's generator. The
scoring is the standard formulation (minimise total distance subject to capacity and
time-window feasibility), not a faithful reproduction of any particular implementation's
objective.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..openkit import Challenge, Track, Verdict
from ..openkit.rng import derive, generator

#: Slack allowed when comparing floating-point times and loads. Instances are generated
#: from a reference solution whose arrival times are themselves floats, so an exact
#: comparison would occasionally reject the very solution that defined the window.
TIME_EPS = 1e-6


@dataclass(frozen=True)
class CVRPTWInstance:
    """One routing instance. Index 0 is the depot; customers are 1..n."""

    coords: np.ndarray  # (n+1, 2) float64
    demands: np.ndarray  # (n+1,) int64, demands[0] == 0
    ready: np.ndarray  # (n+1,) float64, earliest service start
    due: np.ndarray  # (n+1,) float64, latest service start
    service: np.ndarray  # (n+1,) float64
    distance: np.ndarray  # (n+1, n+1) float64, Euclidean
    capacity: int
    horizon: float

    @property
    def n(self) -> int:
        """Number of customers, excluding the depot."""
        return int(self.coords.shape[0]) - 1


def _timings(
    route: list[int],
    dist: list[list[float]],
    ready: list[float],
    due: list[float],
    service: list[float],
    horizon: float,
) -> tuple[list[float], list[float]]:
    """Earliest service starts, and the latest start each position can tolerate.

    `start[i]` is when service actually begins at `route[i]` if the vehicle leaves the
    depot as early as possible. `latest[i]` is the latest service start at `route[i]`
    that still leaves the whole suffix feasible, so an insertion can be tested in O(1):
    push the arrival of the customer after the insertion point and compare it against
    `latest`, instead of re-simulating the tail.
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


class CapacitatedVehicleRouting(Challenge):
    name = "capacitated_vehicle_routing"
    summary = "Vehicle routing with capacities and time windows"
    provenance = (
        "Capacitated Vehicle Routing Problem (Dantzig & Ramser 1959) with time windows "
        "and the clustered/random/mixed instance geography of Solomon (1987); vehicle "
        "routing is also a challenge on The Innovation Game "
        "(tig-foundation/tig-monorepo, MIT). Instances are generated in the Solomon "
        "style rather than reproducing Solomon's published instances or TIG's "
        "generator, and scoring is the standard formulation — minimise total Euclidean "
        "distance subject to capacity and time-window feasibility — not a faithful "
        "reproduction of any one implementation's objective."
    )
    higher_is_better = False

    @property
    def tracks(self) -> list[Track]:
        return [
            Track(
                name="c50-clustered-wide",
                params={
                    "n": 50,
                    "layout": "clustered",
                    "capacity": 200,
                    "demand_max": 30,
                    "service_time": 10.0,
                    "tw_width": 120.0,
                },
                description=(
                    "50 customers in tight geographic clusters with wide time windows. "
                    "Close to pure capacitated routing: the clock rarely binds, so the "
                    "work is in the geometry."
                ),
            ),
            Track(
                name="r100-random-tight",
                params={
                    "n": 100,
                    "layout": "random",
                    "capacity": 150,
                    "demand_max": 25,
                    "service_time": 10.0,
                    "tw_width": 30.0,
                },
                description=(
                    "100 uniformly scattered customers with narrow windows. No cluster "
                    "structure to exploit and the clock binds hard, so routes are "
                    "driven by time order rather than proximity."
                ),
            ),
            Track(
                name="rc150-mixed-squeezed",
                params={
                    "n": 150,
                    "layout": "mixed",
                    "capacity": 90,
                    "demand_max": 30,
                    "service_time": 10.0,
                    "tw_width": 45.0,
                },
                description=(
                    "150 customers, half clustered and half scattered, with a small "
                    "vehicle. Capacity and the clock bind at once and pull in opposite "
                    "directions. The hard tier."
                ),
            ),
        ]

    # ------------------------------------------------------------------ generation

    def generate_instance(self, seed: bytes, track: Track) -> CVRPTWInstance:
        n = int(track.params["n"])
        layout = str(track.params["layout"])
        capacity = int(track.params["capacity"])
        demand_max = int(track.params["demand_max"])
        service_time = float(track.params["service_time"])
        tw_width = float(track.params["tw_width"])

        # Independent sub-seeds per structure: changing how windows are drawn must not
        # also move every historical instance's customer coordinates.
        c_rng = generator(derive(seed, "coords"))
        d_rng = generator(derive(seed, "demands"))
        t_rng = generator(derive(seed, "windows"))

        coords = np.empty((n + 1, 2), dtype=np.float64)
        coords[0] = (50.0, 50.0)  # depot, centred
        coords[1:] = self._layout_points(c_rng, n, layout)

        demands = np.zeros(n + 1, dtype=np.int64)
        demands[1:] = d_rng.integers(1, demand_max + 1, size=n, dtype=np.int64)

        diff = coords[:, None, :] - coords[None, :, :]
        distance = np.sqrt((diff * diff).sum(axis=-1))

        ready, due, horizon = self._windows(
            t_rng, n, demands, distance, capacity, service_time, tw_width
        )

        service = np.full(n + 1, service_time, dtype=np.float64)
        service[0] = 0.0

        return CVRPTWInstance(
            coords=coords,
            demands=demands,
            ready=ready,
            due=due,
            service=service,
            distance=distance,
            capacity=capacity,
            horizon=horizon,
        )

    @staticmethod
    def _layout_points(rng: np.random.Generator, n: int, layout: str) -> np.ndarray:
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

        if layout == "clustered":
            return clustered(n)
        if layout == "random":
            return uniform(n)
        if layout == "mixed":
            half = n // 2
            return np.vstack([clustered(half), uniform(n - half)])
        raise ValueError(f"unknown layout {layout!r}")

    @staticmethod
    def _windows(
        rng: np.random.Generator,
        n: int,
        demands: np.ndarray,
        distance: np.ndarray,
        capacity: int,
        service_time: float,
        tw_width: float,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Lay time windows over a feasible reference solution.

        Windows drawn independently of the geometry produce instances that are often
        infeasible outright, and an infeasible instance is indistinguishable from a
        broken verifier when a miner hits it. So a random capacity-feasible set of routes
        is simulated first and each window is centred on that route's arrival time. The
        instance is then feasible by construction, and the horizon is set to the latest
        return of the reference solution.

        A useful consequence: every customer is reachable on a route of its own, because
        the reference arrival time is at least the direct depot distance by the triangle
        inequality. Any heuristic therefore has a feasible fallback and can never be left
        with a customer it cannot place.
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
                clock = arrival + service_time
                prev = cust
            worst_return = max(worst_return, clock + float(distance[prev][0]))

        horizon = math.ceil(worst_return) + 1.0
        ready[0] = 0.0
        due[0] = horizon
        return ready, due, horizon

    # ---------------------------------------------------------------- verification

    def verify(self, instance: CVRPTWInstance, solution) -> Verdict:
        """Check that the routes form a complete, capacity- and clock-feasible plan.

        Wrapped so that nothing escapes: a submission is hostile by assumption, and a
        verifier that raises turns an attack into what reads as a platform fault.
        """
        try:
            routes = self._as_routes(instance, solution)
        except ValueError as exc:
            return Verdict.reject(str(exc))
        except Exception as exc:  # noqa: BLE001 - arbitrary objects reach this path
            return Verdict.reject(f"unreadable solution: {type(exc).__name__}: {exc}")

        try:
            dist = instance.distance
            for position, route in enumerate(routes):
                load = int(instance.demands[route].sum())
                if load > instance.capacity:
                    return Verdict.reject(
                        f"route {position} carries {load} > capacity {instance.capacity}"
                    )
                clock = 0.0
                prev = 0
                for cust in route:
                    clock += float(dist[prev, cust])
                    ready = float(instance.ready[cust])
                    if clock < ready:
                        clock = ready
                    if clock > float(instance.due[cust]) + TIME_EPS:
                        return Verdict.reject(
                            f"customer {cust} served at {clock:.3f}, after its window "
                            f"closes at {float(instance.due[cust]):.3f}"
                        )
                    clock += float(instance.service[cust])
                    prev = cust
                clock += float(dist[prev, 0])
                if clock > instance.horizon + TIME_EPS:
                    return Verdict.reject(
                        f"route {position} returns at {clock:.3f}, after the horizon "
                        f"{instance.horizon:.3f}"
                    )
        except Exception as exc:  # noqa: BLE001
            return Verdict.reject(f"verification failed: {type(exc).__name__}: {exc}")

        return Verdict.ok()

    def score(self, instance: CVRPTWInstance, solution) -> float:
        """Total distance driven. Lower is better.

        Rounded to six decimals deliberately. Two plans over the same set of routes can
        otherwise differ in the last bit purely from the order the legs were summed in,
        and the audit reads any positive difference as a degenerate submission beating
        the baseline.
        """
        routes = self._as_routes(instance, solution)
        dist = instance.distance
        total = 0.0
        for route in routes:
            prev = 0
            for cust in route:
                total += float(dist[prev, cust])
                prev = cust
            total += float(dist[prev, 0])
        return round(total, 6)

    # -------------------------------------------------------------------- baseline

    def baseline(self, instance: CVRPTWInstance) -> list[list[int]]:
        """Solomon's I1 sequential insertion heuristic.

        The standard constructive heuristic for CVRPTW and a genuinely competent
        algorithm, not a straw man: routes are opened on the customer farthest from the
        depot and grown by repeatedly inserting whichever unrouted customer costs the
        least extra distance at a feasible position, with push-forward checking so a late
        insertion never silently breaks the tail of the route.

        A miner who merely notices that time windows exist does not beat this. Beating it
        takes genuine improvement search.
        """
        return _sequential_insertion(instance)

    def describe_instance(self, instance: CVRPTWInstance) -> dict:
        return {
            "customers": instance.n,
            "capacity": instance.capacity,
            "total_demand": int(instance.demands.sum()),
            "horizon": round(instance.horizon, 3),
            "min_vehicles": int(math.ceil(instance.demands.sum() / instance.capacity)),
        }

    # --------------------------------------------------------------------- parsing

    @staticmethod
    def _as_routes(instance: CVRPTWInstance, solution) -> list[list[int]]:
        """Normalise a submission into a list of routes of customer indices.

        Accepts a list of routes, a list of numpy arrays, or a 2-D array of equal-length
        routes padded with zeros (the depot index, which is never a customer and is
        therefore safe as padding). Every customer must appear exactly once across all
        routes; an empty or partial plan is rejected, because leaving a customer unserved
        is not a worse answer, it is not an answer.
        """
        if solution is None:
            raise ValueError("solution is None")
        if isinstance(solution, (str, bytes, bytearray, int, float, bool, dict, set)):
            raise ValueError(f"solution must be a sequence of routes, got {type(solution).__name__}")

        if isinstance(solution, np.ndarray):
            if solution.ndim != 2:
                raise ValueError(f"array solution must be 2-D (routes x stops), got shape {solution.shape}")
            raw_routes = [solution[i] for i in range(solution.shape[0])]
        else:
            try:
                raw_routes = list(solution)
            except TypeError as exc:
                raise ValueError(f"solution is not iterable: {exc}") from exc

        n = instance.n
        routes: list[list[int]] = []
        seen: set[int] = set()
        for position, raw in enumerate(raw_routes):
            if isinstance(raw, (str, bytes, bytearray, int, float, bool, dict, set)):
                raise ValueError(
                    f"route {position} must be a sequence of customer indices, "
                    f"got {type(raw).__name__}"
                )
            array = np.asarray(raw)
            if array.size == 0:
                continue  # an empty route is a vehicle left in the yard: harmless
            if array.ndim != 1:
                raise ValueError(f"route {position} must be 1-D, got shape {array.shape}")
            # Tested on `dtype.kind` rather than with `np.issubdtype(..., np.number)`:
            # numpy's `timedelta64` is a subclass of `signedinteger`, so the issubdtype
            # test calls it a number and `np.floor` then raises on it. The outer handler
            # would catch that, but "unreadable solution: TypeError" is a worse thing to
            # hand a miner than a sentence naming the dtype.
            if array.dtype.kind not in "biuf":
                raise ValueError(f"route {position} must be numeric, got dtype {array.dtype}")
            if array.dtype.kind == "f":
                if not np.all(np.isfinite(array)):
                    raise ValueError(f"route {position} contains NaN or infinity")
                if not np.all(array == np.floor(array)):
                    raise ValueError(f"route {position} must contain integer indices")
            # Converted elementwise from the original array, not via `astype(np.int64)`:
            # a uint64 index of 2**64-1 wraps to -1 under the cast and would be reported
            # as a negative index rather than as the out-of-range value it is.
            stops = [int(x) for x in array if int(x) != 0]
            for cust in stops:
                if cust < 1 or cust > n:
                    raise ValueError(f"customer index {cust} out of range [1, {n}]")
                if cust in seen:
                    raise ValueError(f"customer {cust} appears on more than one route")
                seen.add(cust)
            if stops:
                routes.append(stops)

        if len(seen) != n:
            missing = sorted(set(range(1, n + 1)) - seen)
            raise ValueError(
                f"{len(missing)} customer(s) unserved, e.g. {missing[:5]}; every customer "
                "must appear on exactly one route"
            )
        return routes


# ---------------------------------------------------------------------- heuristics


def _sequential_insertion(instance: CVRPTWInstance) -> list[list[int]]:
    """Solomon I1: open a route on the farthest unrouted customer, then cheapest-insert."""
    dist = instance.distance.tolist()
    ready = instance.ready.tolist()
    due = instance.due.tolist()
    service = instance.service.tolist()
    demand = [int(d) for d in instance.demands]
    capacity = instance.capacity
    horizon = instance.horizon

    # A list, not a set: set iteration order is an invisible dependency and the kit
    # forbids it for exactly this reason.
    unrouted = list(range(1, instance.n + 1))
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


def _route_distance(route: list[int], dist: list[list[float]]) -> float:
    total = 0.0
    prev = 0
    for cust in route:
        total += dist[prev][cust]
        prev = cust
    return total + dist[prev][0]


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


def stronger_solver(instance: CVRPTWInstance) -> list[list[int]]:
    """Insertion construction followed by a *bounded* feasibility-preserving local search.

    Not shipped to miners. It is the competition's own evidence that the baseline has
    room above it: relocate moves one customer to a cheaper position anywhere in the
    plan, or-opt moves a pair, and 2-opt reverses an intra-route segment. Every move is
    screened by its distance delta first and only then checked for capacity and
    clock feasibility, so the plan never leaves the feasible region.

    Every loop here is explicitly bounded. The audit runs this over five instances, and
    an unbounded improvement search is the standard way an audit run stops looking like
    a check and starts looking like a hang: an earlier version re-measured whole routes
    inside a quadruple loop and took minutes on the smallest track. The deltas below are
    O(1) and the passes are capped, which costs a little solution quality and buys a
    reference solver that finishes in about a second.
    """
    dist = instance.distance.tolist()
    ready = instance.ready.tolist()
    due = instance.due.tolist()
    service = instance.service.tolist()
    demand = [int(d) for d in instance.demands]
    capacity = instance.capacity
    horizon = instance.horizon

    def feasible(route: list[int]) -> bool:
        return _route_feasible(route, dist, ready, due, service, demand, capacity, horizon)

    routes = [list(r) for r in _sequential_insertion(instance)]
    loads = [sum(demand[c] for c in r) for r in routes]

    def removal_gain(route: list[int], pos: int, length: int) -> float:
        """Distance saved by lifting `length` customers out of `route` at `pos`."""
        prev = route[pos - 1] if pos > 0 else 0
        nxt = route[pos + length] if pos + length < len(route) else 0
        inner = sum(dist[route[i]][route[i + 1]] for i in range(pos, pos + length - 1))
        return dist[prev][route[pos]] + inner + dist[route[pos + length - 1]][nxt] - dist[prev][nxt]

    def insertion_cost(route: list[int], at: int, chain: list[int]) -> float:
        """Extra distance from splicing `chain` into `route` at `at`."""
        prev = route[at - 1] if at > 0 else 0
        nxt = route[at] if at < len(route) else 0
        inner = sum(dist[chain[i]][chain[i + 1]] for i in range(len(chain) - 1))
        return dist[prev][chain[0]] + inner + dist[chain[-1]][nxt] - dist[prev][nxt]

    # Bounded: four passes is where the curve flattens on these track sizes, and it keeps
    # the whole solver inside a couple of seconds on the largest track.
    for _ in range(4):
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
                        routes[src_idx] = (
                            remainder[:best_insert] + best_piece + remainder[best_insert:]
                        )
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

        # --- 2-opt: reverse an intra-route segment, screened by its O(1) delta --------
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
