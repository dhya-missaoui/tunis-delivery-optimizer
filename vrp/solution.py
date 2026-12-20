"""How a solution looks and how we measure it.

A solution is a list of routes. Each route is the list of customers one truck
visits, in order. The truck always starts and ends at the depot (index 0), so
the depot is NOT written inside the route.

Example: [[3, 1], [2, 5, 4]] means
    truck 1: depot -> 3 -> 1 -> depot
    truck 2: depot -> 2 -> 5 -> 4 -> depot
"""
from __future__ import annotations

import numpy as np

from .instance import Instance

Routes = list[list[int]]


def route_distance(route: list[int], dist: np.ndarray) -> float:
    """Length of one route, including leaving and returning to the depot."""
    if not route:
        return 0.0
    total = dist[0, route[0]] + dist[route[-1], 0]
    for a, b in zip(route, route[1:]):
        total += dist[a, b]
    return float(total)


def total_distance(routes: Routes, dist: np.ndarray) -> float:
    """The objective we minimize: total km driven by all trucks."""
    return sum(route_distance(r, dist) for r in routes)


def route_load(route: list[int], demand: np.ndarray) -> int:
    return int(sum(demand[c] for c in route))


def check_solution(routes: Routes, inst: Instance) -> list[str]:
    """Return a list of problems. An empty list means the solution is valid."""
    problems = []
    visited = [c for r in routes for c in r]
    expected = set(range(1, inst.n_customers + 1))
    if sorted(visited) != sorted(expected):
        missing = expected - set(visited)
        doubles = {c for c in visited if visited.count(c) > 1}
        problems.append(f"each customer must be visited once (missing={missing}, twice={doubles})")
    for k, r in enumerate(routes):
        load = route_load(r, inst.demand)
        if load > inst.capacity:
            problems.append(f"route {k} carries {load} > capacity {inst.capacity}")
    return problems


def describe(routes: Routes, inst: Instance) -> str:
    """Human-readable text of a solution."""
    lines = []
    for k, r in enumerate(routes, 1):
        stops = " -> ".join(inst.names[c] for c in r)
        lines.append(f"  Truck {k}: Depot -> {stops} -> Depot  "
                     f"({route_distance(r, inst.dist):.1f} km, load {route_load(r, inst.demand)}/{inst.capacity})")
    lines.append(f"  Total: {total_distance(routes, inst.dist):.1f} km with {len(routes)} trucks")
    return "\n".join(lines)
