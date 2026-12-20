"""Demo: plan deliveries from a warehouse in Charguia to 26 places in Greater Tunis.

Run:  python main.py
"""
import time

from vrp import (check_solution, clarke_wright, describe, load_csv, nearest_neighbor,
                 simulated_annealing, solve_exact, subset, total_distance)
from vrp.plotting import plot_comparison, plot_convergence, plot_routes

CAPACITY = 30   # each truck carries at most 30 crates


def run(fn):
    """Call fn() and also measure how many seconds it took."""
    start = time.perf_counter()
    routes = fn()
    seconds = time.perf_counter() - start
    return routes, seconds


def main():
    inst = load_csv("data/tunis_customers.csv", CAPACITY, name="Greater Tunis")
    print(f"{inst.name}: {inst.n_customers} customers, total demand "
          f"{inst.demand.sum()} crates, truck capacity {inst.capacity}\n")

    nn, t_nn = run(lambda: nearest_neighbor(inst))
    cw, t_cw = run(lambda: clarke_wright(inst))
    # Simulated annealing is random: run it 5 times (seeds 1-5) and keep the best.
    runs, t_sa = run(lambda: [simulated_annealing(inst, cw, seed=s)
                              for s in range(1, 6)])
    dists = [r.distance for r in runs]
    sa_res = min(runs, key=lambda r: r.distance)
    sa = sa_res.routes
    print(f"Simulated annealing, 5 runs: best {min(dists):.1f} km, "
          f"average {sum(dists) / len(dists):.1f} km, worst {max(dists):.1f} km\n")

    results = {}
    for name, routes, secs in [("Nearest neighbor", nn, t_nn),
                               ("Clarke-Wright", cw, t_cw),
                               ("Simulated annealing (best of 5)", sa, t_sa)]:
        problems = check_solution(routes, inst)
        assert not problems, problems
        results[name] = total_distance(routes, inst.dist)
        print(f"== {name} ({secs:.2f} s)")
        print(describe(routes, inst), "\n")

    plot_routes(inst, nn, "Nearest neighbor", "results/tunis_nearest_neighbor.png")
    plot_routes(inst, cw, "Clarke-Wright savings", "results/tunis_clarke_wright.png")
    plot_routes(inst, sa, "Simulated annealing", "results/tunis_simulated_annealing.png")
    plot_convergence(sa_res.history, "results/tunis_sa_convergence.png",
                     "Simulated annealing on Greater Tunis")
    plot_comparison({k.replace(" (best of 5)", ""): v for k, v in results.items()}, "results/tunis_comparison.png", "Greater Tunis: total distance by method")

    # The full problem is too big for the exact method, so we check the
    # heuristics on the 12 customers closest to the depot, where we CAN
    # compute the true optimum.
    closest = sorted(range(1, inst.n_customers + 1), key=lambda c: inst.dist[0, c])[:12]
    small = subset(inst, closest, "Tunis - 12 closest customers")
    start = time.perf_counter()
    opt_routes, opt = solve_exact(small)
    t_opt = time.perf_counter() - start
    sa_small = simulated_annealing(small, clarke_wright(small), seed=1)
    print(f"== Optimality check on {small.name}")
    print(f"  Exact optimum:       {opt:.2f} km ({t_opt:.1f} s)")
    print(f"  Simulated annealing: {sa_small.distance:.2f} km "
          f"(gap {100 * (sa_small.distance - opt) / opt:.2f}%)")
    plot_routes(small, opt_routes, "Exact optimum (12 closest customers)", "results/tunis12_exact.png")
    print("\nCharts saved in the results/ folder.")


if __name__ == "__main__":
    main()
