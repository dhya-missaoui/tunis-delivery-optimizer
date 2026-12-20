"""Exact solver with dynamic programming. It GUARANTEES the optimal solution,
but its running time grows exponentially, so it only works for small problems
(about 12-13 customers). We use it to measure how far the heuristics are from
the true optimum (the "optimality gap").

Two steps, both classic dynamic programming:

1. Best route for every group of customers (Held-Karp algorithm, 1962).
   A group is stored as a bitmask: bit i = 1 means customer i+1 is in it.
   path[mask][j] = shortest path that leaves the depot, visits exactly the
   customers in mask, and stops at customer j.
       path[mask][j] = min over k in mask-{j} of path[mask-{j}][k] + d(k, j)
   The best closed route for the group = min over j of path[mask][j] + d(j, depot).

2. Best way to split all customers into groups (set partitioning).
   best[mask] = cheapest way to serve exactly the customers in mask.
       best[mask] = min over groups g inside mask that fit in one truck of
                    route[g] + best[mask - g]
   To avoid counting the same split twice, g must contain the lowest customer of mask.
"""
from __future__ import annotations

import math

from .instance import Instance
from .solution import Routes

MAX_CUSTOMERS = 13


def solve_exact(inst: Instance) -> tuple[Routes, float]:
    n = inst.n_customers
    if n > MAX_CUSTOMERS:
        raise ValueError(f"Exact DP is limited to {MAX_CUSTOMERS} customers (got {n})")
    d, dem, cap = inst.dist, inst.demand, inst.capacity
    full = (1 << n) - 1
    INF = math.inf

    # Total demand of every group.
    load = [0] * (1 << n)
    for mask in range(1, 1 << n):
        low = (mask & -mask).bit_length() - 1
        load[mask] = load[mask & (mask - 1)] + int(dem[low + 1])

    # Step 1: Held-Karp, only for groups that fit in one truck.
    path = [[INF] * n for _ in range(1 << n)]
    prev = [[-1] * n for _ in range(1 << n)]
    for j in range(n):
        path[1 << j][j] = d[0, j + 1]
    for mask in range(1, 1 << n):
        if load[mask] > cap:
            continue
        for j in range(n):
            if not (mask >> j) & 1 or path[mask][j] == INF:
                continue
            base = path[mask][j]
            for k in range(n):
                if (mask >> k) & 1:
                    continue
                nm = mask | (1 << k)
                if load[nm] > cap:
                    continue
                cand = base + d[j + 1, k + 1]
                if cand < path[nm][k]:
                    path[nm][k] = cand
                    prev[nm][k] = j

    route_cost = [INF] * (1 << n)
    route_end = [-1] * (1 << n)
    for mask in range(1, 1 << n):
        if load[mask] <= cap:
            for j in range(n):
                c = path[mask][j] + d[j + 1, 0]
                if c < route_cost[mask]:
                    route_cost[mask], route_end[mask] = c, j

    # Step 2: set partitioning.
    best = [INF] * (1 << n)
    choice = [0] * (1 << n)
    best[0] = 0.0
    for mask in range(1, 1 << n):
        low = mask & -mask
        rest = mask ^ low
        sub = rest
        while True:                       # every sub-group of `rest`
            g = sub | low
            if route_cost[g] < INF:
                c = route_cost[g] + best[mask ^ g]
                if c < best[mask]:
                    best[mask], choice[mask] = c, g
            if sub == 0:
                break
            sub = (sub - 1) & rest

    # Rebuild the routes from the stored choices.
    routes: Routes = []
    mask = full
    while mask:
        g = choice[mask]
        order, m, j = [], g, route_end[g]
        while j != -1:
            order.append(j + 1)
            pj = prev[m][j]
            m ^= 1 << j
            j = pj
        routes.append(order[::-1])
        mask ^= g
    return routes, best[full]
