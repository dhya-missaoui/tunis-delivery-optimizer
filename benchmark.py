"""Benchmark: compare all methods on many random instances.

Small instances (8-12 customers): we know the true optimum (exact DP), so we
measure each method's optimality gap = (distance - optimum) / optimum.
Large instances (30-100 customers): exact is impossible, so we measure how much
each method improves on the Clarke-Wright baseline.

Run:  python benchmark.py      (takes about 1-2 minutes)
"""
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from vrp import (check_solution, clarke_wright, nearest_neighbor, random_instance,
                 simulated_annealing, solve_exact, total_distance)

SEEDS = [1, 2, 3]


def timed(fn):
    start = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - start


def solve_all(inst, with_exact):
    rows = {}
    nn, t = timed(lambda: nearest_neighbor(inst))
    rows["Nearest neighbor"] = (nn, t)
    cw, t = timed(lambda: clarke_wright(inst))
    rows["Clarke-Wright"] = (cw, t)
    sa, t = timed(lambda: simulated_annealing(inst, cw, seed=1).routes)
    rows["Simulated annealing"] = (sa, t)
    if with_exact:
        (ex, _), t = timed(lambda: solve_exact(inst))
        rows["Exact (DP)"] = (ex, t)
    out = []
    for method, (routes, secs) in rows.items():
        assert not check_solution(routes, inst), (method, check_solution(routes, inst))
        out.append({"instance": inst.name, "customers": inst.n_customers, "method": method,
                    "distance_km": round(total_distance(routes, inst.dist), 2),
                    "trucks": len(routes), "seconds": round(secs, 3)})
    return out


def main():
    records = []
    for n in [8, 10, 12, 13]:
        for seed in SEEDS:
            records += solve_all(random_instance(n, seed=seed), with_exact=True)
            print(f"done n={n} seed={seed}")
    for n in [30, 60, 100]:
        for seed in SEEDS:
            records += solve_all(random_instance(n, seed=seed), with_exact=False)
            print(f"done n={n} seed={seed}")
    df = pd.DataFrame(records)

    # Gap to the reference: the exact optimum (small) or Clarke-Wright (large).
    def reference(g):
        ref_method = "Exact (DP)" if (g["method"] == "Exact (DP)").any() else "Clarke-Wright"
        ref = g.loc[g["method"] == ref_method, "distance_km"].iloc[0]
        g = g.copy()
        g["gap_pct"] = ((g["distance_km"] - ref) / ref * 100).round(2)
        g["reference"] = ref_method
        return g

    df = pd.concat([reference(g) for _, g in df.groupby("instance", sort=False)])
    df.to_csv("results/benchmark.csv", index=False)

    summary = (df.groupby(["customers", "method"], sort=False)
                 .agg(avg_gap_pct=("gap_pct", "mean"), avg_seconds=("seconds", "mean"),
                      reference=("reference", "first"))
                 .round(2).reset_index())
    summary.to_csv("results/benchmark_summary.csv", index=False)
    print("\n", summary.to_string(index=False))

    # Chart: average gap to optimum on small instances.
    small = summary[(summary["customers"] <= 13) & (summary["method"] != "Exact (DP)")]
    pivot = small.pivot(index="customers", columns="method", values="avg_gap_pct")
    pivot = pivot[["Nearest neighbor", "Clarke-Wright", "Simulated annealing"]]
    ax = pivot.plot(kind="bar", figsize=(7, 4), color=["#c23b3b", "#e07b39", "#2a78c2"], rot=0)
    for container in ax.containers:           # write the value on each bar (0% = optimal)
        ax.bar_label(container, fmt="%.1f%%", fontsize=7)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False)
    ax.set_ylabel("Average gap to optimum (%)")
    ax.set_xlabel("Number of customers")
    ax.set_title("How far from the true optimum? (3 random instances each)")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/benchmark_gap_small.png", dpi=130)
    plt.close()

    # Chart: running time of the exact method grows fast.
    ex = summary[summary["method"] == "Exact (DP)"]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(ex["customers"], ex["avg_seconds"], "-o", color="#8a5cc2", lw=2)
    ax.set_xlabel("Number of customers")
    ax.set_ylabel("Seconds")
    ax.set_title("Exact DP running time grows exponentially")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("results/benchmark_exact_time.png", dpi=130)
    plt.close(fig)
    print("\nSaved results/benchmark.csv, benchmark_summary.csv and charts.")


if __name__ == "__main__":
    main()
