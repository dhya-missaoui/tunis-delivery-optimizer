"""Simulated annealing: a metaheuristic that improves a solution step by step.

Idea (from metallurgy): at each step make a small random change ("move").
- If the move makes the solution shorter, keep it.
- If it makes it longer by `delta` km, still keep it with probability
  exp(-delta / T). T is the "temperature".
T starts high (we accept many bad moves, so we explore and escape local
optima) and slowly cools down (we accept almost only improvements at the end).

Moves used here:
- relocate: move a customer next to one of its close neighbors
- swap:     exchange a customer with a close neighbor in another truck
- 2-opt*:   two trucks exchange the ends of their routes, so c and m become
            neighbors (good when routes cross each other)
- 2-opt:    reverse a piece of one route (removes crossing lines)
"""
from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass, field

from .instance import Instance
from .solution import Routes, route_distance, route_load, total_distance


@dataclass
class SAResult:
    routes: Routes
    distance: float
    history: list[float] = field(default_factory=list)   # best distance over time
    iterations: int = 0


NEIGHBORS = 10   # a customer may only move next to one of its 10 closest customers


def nearest_neighbors(inst: Instance, k: int = NEIGHBORS) -> dict[int, list[int]]:
    """For each customer, the list of its k closest other customers."""
    n = inst.n_customers
    return {c: sorted((o for o in range(1, n + 1) if o != c),
                      key=lambda o: inst.dist[c, o])[:k]
            for c in range(1, n + 1)}


def _random_move(routes: Routes, where: dict[int, int], near: dict[int, list[int]],
                 inst: Instance, rng: random.Random):
    """Propose one random move between a random customer c and one of its close
    neighbors m. Moving customers next to far-away customers is almost always
    bad, so this makes the search much more efficient.

    Returns (changed route indexes, new versions of those routes), or None if
    the move is not allowed (e.g. the truck would be too full)."""
    c = rng.randrange(1, inst.n_customers + 1)
    m = rng.choice(near[c])
    a, b = where[c], where[m]
    kind = rng.random()

    if kind < 0.5:                                    # relocate c next to m
        if a != b and route_load(routes[b], inst.demand) + inst.demand[c] > inst.capacity:
            return None
        ra = routes[a][:]
        ra.remove(c)
        rb = ra if a == b else routes[b][:]
        pos = rb.index(m) + (1 if rng.random() < 0.5 else 0)   # after or before m
        rb.insert(pos, c)
        return ([a], [rb]) if a == b else ([a, b], [ra, rb])

    if kind < 0.7:                                    # swap c and m (two trucks)
        if a == b:
            return None
        ra, rb = routes[a][:], routes[b][:]
        i, j = ra.index(c), rb.index(m)
        ra[i], rb[j] = m, c
        if (route_load(ra, inst.demand) > inst.capacity
                or route_load(rb, inst.demand) > inst.capacity):
            return None
        return [a, b], [ra, rb]

    if kind < 0.85:                                   # 2-opt*: exchange route tails
        if a == b:
            return None
        ra, rb = routes[a], routes[b]
        i, j = ra.index(c), rb.index(m)
        # truck a: ... c -> m ... (end of truck b)   truck b: ... (end of truck a)
        new_a = ra[:i + 1] + rb[j:]
        new_b = rb[:j] + ra[i + 1:]
        if (route_load(new_a, inst.demand) > inst.capacity
                or route_load(new_b, inst.demand) > inst.capacity):
            return None
        return [a, b], [new_a, new_b]

    # 2-opt: reverse the piece of route between c and m so they become adjacent
    if a != b:
        return None
    ra = routes[a][:]
    i, j = sorted((ra.index(c), ra.index(m)))
    ra[i + 1:j + 1] = reversed(ra[i + 1:j + 1])
    return [a], [ra]


def _delta(routes: Routes, idx: list[int], new: list[list[int]], inst: Instance) -> float:
    old = sum(route_distance(routes[k], inst.dist) for k in idx)
    return sum(route_distance(r, inst.dist) for r in new) - old


def simulated_annealing(inst: Instance, initial: Routes, iterations: int = 100000,
                        seed: int = 0) -> SAResult:
    rng = random.Random(seed)
    near = nearest_neighbors(inst)
    current = copy.deepcopy(initial)
    where = {c: k for k, r in enumerate(current) for c in r}   # customer -> its truck
    current_cost = total_distance(current, inst.dist)
    best, best_cost = copy.deepcopy(current), current_cost

    # Choose the starting temperature automatically: look at the size of some
    # random bad moves and pick T so that an average bad move is accepted 10%
    # of the time at the start. The end temperature is 1000x smaller.
    bad = []
    for _ in range(300):
        mv = _random_move(current, where, near, inst, rng)
        if mv:
            dlt = _delta(current, mv[0], mv[1], inst)
            if dlt > 0:
                bad.append(dlt)
    t_start = (sum(bad) / len(bad)) / math.log(10) if bad else 1.0
    t_end = t_start / 1000
    cooling = (t_end / t_start) ** (1 / iterations)   # geometric cooling

    history, t = [best_cost], t_start
    for it in range(iterations):
        mv = _random_move(current, where, near, inst, rng)
        if mv:
            idx, new = mv
            dlt = _delta(current, idx, new, inst)
            if dlt < 0 or rng.random() < math.exp(-dlt / t):
                for k, r in zip(idx, new):
                    current[k] = r
                    for cust in r:
                        where[cust] = k
                current_cost += dlt
                if current_cost < best_cost - 1e-9:
                    best = [r[:] for r in current if r]
                    best_cost = current_cost
        t *= cooling
        if it % 100 == 0:
            history.append(best_cost)

    # Final polish: try every possible move and keep improving until no move helps.
    best = local_search([r for r in best if r], inst)
    history.append(total_distance(best, inst.dist))
    return SAResult(best, total_distance(best, inst.dist), history, iterations)


def local_search(routes: Routes, inst: Instance) -> Routes:
    """Steepest-descent polish: check ALL relocate / swap / 2-opt moves and apply
    any that shortens the total distance. Repeat until none does. The result is
    a "local optimum": no single small move can improve it."""
    routes = [r[:] for r in routes]
    d, dem, cap = inst.dist, inst.demand, inst.capacity
    improved = True
    while improved:
        improved = False
        loads = [route_load(r, dem) for r in routes]
        # relocate one customer (to any position of any truck)
        for a in range(len(routes)):
            for i in range(len(routes[a])):
                c = routes[a][i]
                ra = routes[a][:i] + routes[a][i + 1:]
                for b in range(len(routes)):
                    if b != a and loads[b] + dem[c] > cap:
                        continue
                    base = ra if b == a else routes[b]
                    for p in range(len(base) + 1):
                        rb = base[:p] + [c] + base[p:]
                        if b == a:
                            gain = route_distance(routes[a], d) - route_distance(rb, d)
                        else:
                            gain = (route_distance(routes[a], d) + route_distance(routes[b], d)
                                    - route_distance(ra, d) - route_distance(rb, d))
                        if gain > 1e-9:
                            if b == a:
                                routes[a] = rb
                            else:
                                routes[a], routes[b] = ra, rb
                            improved = True
                            break
                    if improved:
                        break
                if improved:
                    break
            if improved:
                break
        if improved:
            routes = [r for r in routes if r]
            continue
        # swap two customers of different trucks
        for a in range(len(routes)):
            for b in range(a + 1, len(routes)):
                for i in range(len(routes[a])):
                    for j in range(len(routes[b])):
                        ca, cb = routes[a][i], routes[b][j]
                        if (loads[a] - dem[ca] + dem[cb] > cap
                                or loads[b] - dem[cb] + dem[ca] > cap):
                            continue
                        ra, rb = routes[a][:], routes[b][:]
                        ra[i], rb[j] = cb, ca
                        gain = (route_distance(routes[a], d) + route_distance(routes[b], d)
                                - route_distance(ra, d) - route_distance(rb, d))
                        if gain > 1e-9:
                            routes[a], routes[b] = ra, rb
                            improved = True
                            break
                    if improved:
                        break
                if improved:
                    break
            if improved:
                break
        if improved:
            continue
        # 2-opt inside each route
        for a in range(len(routes)):
            r = routes[a]
            for i in range(len(r) - 1):
                for j in range(i + 1, len(r)):
                    new = r[:i] + r[i:j + 1][::-1] + r[j + 1:]
                    if route_distance(r, d) - route_distance(new, d) > 1e-9:
                        routes[a] = new
                        improved = True
                        break
                if improved:
                    break
            if improved:
                break
    return routes
