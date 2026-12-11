"""Starter submission for `capacitated_vehicle_routing`.

Copy this file, improve `solve`, submit it. The referee imports your file and calls
`solve(instance)` once per instance, so the module must define a callable named `solve`.

What you get:

    instance.coords     (n+1, 2) float64  index 0 is the depot, customers are 1..n
    instance.demands    (n+1,)   int64    demands[0] == 0
    instance.ready      (n+1,)   float64  earliest service start per customer
    instance.due        (n+1,)   float64  latest service start per customer
    instance.service    (n+1,)   float64  service duration, service[0] == 0
    instance.distance   (n+1,n+1) float64 Euclidean travel time between every pair
    instance.capacity   int               per-vehicle load limit
    instance.horizon    float             every vehicle must be back by this time
    instance.n          int               number of customers, excluding the depot

What you return: a list of routes, each a sequence of customer indices in visit order,
without the depot. **Every customer must appear on exactly one route.** A plan that
leaves someone unserved is rejected outright, not scored low — unlike a knapsack, where
taking nothing is a legal, worthless answer. Total distance is the score and lower wins.

This starter is the shipped baseline: Solomon's I1 sequential insertion. It is the
number you have to beat, so read it before you replace it. Where the room is:

  * I1 fixes a route completely before opening the next one, so the last route it builds
    picks up whatever nobody else wanted. Improvement moves across routes — relocate a
    customer, swap a pair, move a short chain — are where most of the gain is.
  * Its insertion criterion is pure extra distance. Solomon's own version weights that
    against how much the insertion delays the rest of the route; customers whose windows
    are nearly closed are worth taking early even at a detour.
  * 2-opt inside a route is cheap and the time windows make a surprising number of
    reversals still feasible.
  * Check feasibility yourself before returning. A rejected answer counts as a loss on
    that instance, which is worse than a mediocre feasible one.

Whatever you write must finish inside the per-instance time limit on the competition
page; an answer that arrives late scores the same as no answer at all.
"""

from __future__ import annotations

import math

#: Slack when comparing floating-point times, matching the referee's own tolerance.
TIME_EPS = 1e-6


def solve(instance) -> list[list[int]]:
    """Solomon I1: open a route on the farthest unrouted customer, then cheapest-insert."""
    dist = instance.distance.tolist()
    ready = instance.ready.tolist()
    due = instance.due.tolist()
    service = instance.service.tolist()
    demand = [int(d) for d in instance.demands]
    capacity = instance.capacity
    horizon = instance.horizon

    # A list rather than a set: set iteration order is an invisible dependency, and a
    # solver whose answer depends on it will not reproduce on the validator's machine.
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

    `latest[i]` is what makes the push-forward test above O(1): instead of re-simulating
    the tail after a trial insertion, compare the delayed arrival against this bound.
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
