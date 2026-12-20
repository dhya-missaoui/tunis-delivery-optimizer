"""Automatic checks. Run:  pytest"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import itertools

import pytest

from vrp import (check_solution, clarke_wright, load_csv, nearest_neighbor, random_instance,
                 simulated_annealing, solve_exact, total_distance)
from vrp.solution import route_distance

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "data", "tunis_customers.csv")


def brute_force(inst):
    """Try every possible solution (only possible for tiny problems)."""
    customers = list(range(1, inst.n_customers + 1))
    best = float("inf")

    def partitions(items):
        if not items:
            yield []
            return
        first, rest = items[0], items[1:]
        for p in partitions(rest):
            for k in range(len(p)):
                yield p[:k] + [[first] + p[k]] + p[k + 1:]
            yield [[first]] + p

    for groups in partitions(customers):
        if any(sum(inst.demand[c] for c in g) > inst.capacity for g in groups):
            continue
        cost = sum(min(route_distance(list(o), inst.dist) for o in itertools.permutations(g))
                   for g in groups)
        best = min(best, cost)
    return best


def test_distance_is_symmetric_and_zero_on_diagonal():
    inst = random_instance(10, seed=0)
    assert (inst.dist == inst.dist.T).all()
    assert (inst.dist.diagonal() == 0).all()


def test_tunis_data_loads():
    inst = load_csv(DATA, capacity=30)
    assert inst.n_customers == 26
    assert inst.demand[0] == 0


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_all_methods_give_valid_solutions(seed):
    inst = random_instance(25, seed=seed)
    for routes in [nearest_neighbor(inst), clarke_wright(inst),
                   simulated_annealing(inst, clarke_wright(inst), iterations=5000).routes]:
        assert check_solution(routes, inst) == []


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_exact_matches_brute_force(seed):
    inst = random_instance(6, capacity=15, seed=seed)
    routes, cost = solve_exact(inst)
    assert check_solution(routes, inst) == []
    assert cost == pytest.approx(total_distance(routes, inst.dist))
    assert cost == pytest.approx(brute_force(inst))


def test_heuristics_never_beat_the_optimum():
    inst = random_instance(10, seed=5)
    _, opt = solve_exact(inst)
    for routes in [nearest_neighbor(inst), clarke_wright(inst),
                   simulated_annealing(inst, clarke_wright(inst), iterations=5000).routes]:
        assert total_distance(routes, inst.dist) >= opt - 1e-9


def test_annealing_does_not_get_worse_than_its_start():
    inst = random_instance(40, seed=3)
    start = clarke_wright(inst)
    result = simulated_annealing(inst, start, iterations=5000)
    assert result.distance <= total_distance(start, inst.dist) + 1e-9
