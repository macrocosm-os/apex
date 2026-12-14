"""Baseline submission for cvrp_clustered.

Solomon's I1 sequential insertion: open a route on the customer farthest from the depot,
then repeatedly insert whichever unrouted customer costs the least extra distance at a
feasible position, with push-forward checking so a late insertion never silently breaks the
tail of the route. It is a competent constructive heuristic and a working, scoring
submission — it is not a strong one.

Where the room is:

  * I1 fixes a route completely before opening the next one, so the last route it builds
    picks up whatever nobody else wanted. Improvement moves ACROSS routes — relocate a
    customer, swap a pair, move a short chain — are where most of the gain is.
  * Its insertion criterion is pure extra distance. Solomon's own version weights that
    against how much the insertion delays the rest of the route; a customer whose window is
    nearly closed is worth taking early even at a detour.
  * 2-opt inside a route is cheap, and the windows leave a surprising number of reversals
    still feasible.
  * Check feasibility yourself before returning. A rejected plan scores zero on that task,
    which is strictly worse than a mediocre feasible one.

Copy this file, beat it locally against the fixture, then submit.
"""

from __future__ import annotations

import math

#: Slack when comparing floating-point clocks, matching the referee's own tolerance.
TIME_EPS = 1e-6


def solve(observation: dict) -> list[list[int]]:
    """Plan the routes.

    observation:
        coords    list[list[float]]  (n+1) x 2; index 0 is the depot, customers are 1..n
        demands   list[int]          demands[0] == 0
        ready     list[float]        earliest service start per node
        due       list[float]        latest service start per node
        service   list[float]        service duration per node, service[0] == 0
        capacity  int                per-vehicle load limit
        horizon   float              every vehicle must be back by this time
        n         int                number of customers, excluding the depot

    Travel time between two nodes is the Euclidean distance between their coordinates.

    Returns a list of routes, each a sequence of customer indices in visit order, without
    the depot. **Every customer must appear on exactly one route.** A plan that leaves
    someone unserved is rejected outright, not scored low. Total distance is the objective
    and less is better.
    """
    n = int(observation["n"])
    coords = observation["coords"]
    demand = [int(d) for d in observation["demands"]]
    ready = [float(x) for x in observation["ready"]]
    due = [float(x) for x in observation["due"]]
    service = [float(x) for x in observation["service"]]
    capacity = int(observation["capacity"])
    horizon = float(observation["horizon"])

    dist = [[math.dist(a, b) for b in coords] for a in coords]

    # A list rather than a set: set iteration order is an invisible dependency, and a solver
    # whose answer depends on it will not reproduce on the validator's machine.
    unrouted = list(range(1, n + 1))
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
                        # Push-forward check: inserting here must not break the tail.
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


def _timings(
    route: list[int],
    dist: list[list[float]],
    ready: list[float],
    due: list[float],
    service: list[float],
    horizon: float,
) -> tuple[list[float], list[float]]:
    """Earliest service starts, and the latest start each position can still tolerate.

    `latest[i]` is what makes the push-forward test above O(1): instead of re-simulating the
    tail after a trial insertion, compare the delayed arrival against this bound.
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
