"""Charts for the README: route maps, convergence curve, method comparison."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")            # draw to files, no window needed
import matplotlib.pyplot as plt

from .instance import Instance
from .solution import Routes, total_distance

COLORS = ["#2a78c2", "#e07b39", "#3a9a5b", "#c23b3b", "#8a5cc2",
          "#b8860b", "#1b9aaa", "#d4589a", "#5d6d7e", "#7fb800"]


def plot_routes(inst: Instance, routes: Routes, title: str, path: str,
                labels: bool = True) -> None:
    fig, ax = plt.subplots(figsize=(8, 7))
    for k, r in enumerate(routes):
        stops = [0] + r + [0]
        ax.plot(inst.lon[stops], inst.lat[stops], "-o", color=COLORS[k % len(COLORS)],
                lw=2, ms=5, label=f"Truck {k + 1}")
    ax.plot(inst.lon[0], inst.lat[0], "s", color="black", ms=12, label="Depot")
    if labels:
        for i in range(1, inst.n_customers + 1):
            ax.annotate(inst.names[i], (inst.lon[i], inst.lat[i]), fontsize=7,
                        xytext=(3, 3), textcoords="offset points")
    ax.set_title(f"{title}\n{total_distance(routes, inst.dist):.1f} km, {len(routes)} trucks")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend(fontsize=7, loc="best")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_convergence(history: list[float], path: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([i * 100 for i in range(len(history))], history, color=COLORS[0], lw=2)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Best total distance (km)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_comparison(results: dict[str, float], path: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    names, values = list(results), list(results.values())
    bars = ax.bar(names, values, color=COLORS[:len(names)])
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom")
    ax.set_ylabel("Total distance (km)")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
