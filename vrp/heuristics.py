"""Constructive heuristics: build a good solution quickly, with simple rules.
They are fast but usually not optimal. We use them as baselines and as the
starting point for simulated annealing.
"""
from __future__ import annotations

from .instance import Instance
from .solution import Routes


def nearest_neighbor(inst: Instance) -> Routes:
    """Greedy rule: from where the truck is, drive to the closest customer that
    still fits in the truck. When nothing fits, go back to the depot and start
    a new truck."""
    unvisited = set(range(1, inst.n_customers + 1))
    routes: Routes = []
    while unvisited:
        route, load, here = [], 0, 0
        while True:
            fits = [c for c in unvisited if load + inst.demand[c] <= inst.capacity]
            if not fits:
                break
            nxt = min(fits, key=lambda c: inst.dist[here, c])
            route.append(nxt)
            load += inst.demand[nxt]
            unvisited.remove(nxt)
            here = nxt
        routes.append(route)
    return routes


def clarke_wright(inst: Instance) -> Routes:
    """Clarke & Wright savings algorithm (1964), a classic in logistics.

    Start with one truck per customer (depot -> i -> depot). Joining the routes
    of i and j into depot -> ... i -> j ... -> depot saves
        saving(i, j) = d(0, i) + d(0, j) - d(i, j)  kilometers.
    Try the biggest savings first and merge routes whenever the truck capacity
    allows it and i and j are at the ends of their routes.
    """
    d, n = inst.dist, inst.n_customers
    routes = {i: [i] for i in range(1, n + 1)}       # route id -> customers in order
    load = {i: int(inst.demand[i]) for i in range(1, n + 1)}
    route_id = {i: i for i in range(1, n + 1)}        # customer -> id of its route

    savings = [(d[0, i] + d[0, j] - d[i, j], i, j)
               for i in range(1, n + 1) for j in range(i + 1, n + 1)]
    savings.sort(reverse=True)

    for s, i, j in savings:
        if s <= 0:
            break
        a, b = route_id[i], route_id[j]
        if a == b:
            continue                                  # already in the same route
        new_load = load[a] + load[b]
        if new_load > inst.capacity:
            continue
        ri, rj = routes[a], routes[b]
        # i and j must be at an end of their route to be linked directly.
        if ri[-1] == i and rj[0] == j:
            merged = ri + rj
        elif rj[-1] == j and ri[0] == i:
            merged = rj + ri
        elif ri[-1] == i and rj[-1] == j:
            merged = ri + rj[::-1]
        elif ri[0] == i and rj[0] == j:
            merged = ri[::-1] + rj
        else:
            continue                                  # i or j is in the middle
        # Keep the merged route under id a and delete route b.
        routes[a], load[a] = merged, new_load
        del routes[b], load[b]
        for c in merged:
            route_id[c] = a

    return list(routes.values())
