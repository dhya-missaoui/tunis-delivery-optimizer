# Tunis Delivery Optimizer

**Planning delivery-truck routes in Greater Tunis with exact optimization, classic heuristics and simulated annealing.**

A company has one warehouse in Charguia and 26 customers across Greater Tunis. Each truck carries at most 30 crates. **Which truck should visit which customers, in what order, so the total distance driven is as short as possible?**

This is the **Capacitated Vehicle Routing Problem (CVRP)**, one of the most studied problems in operations research. Logistics, delivery and e-commerce companies solve it every day.

![Simulated annealing routes](results/tunis_simulated_annealing.png)

## Results

### Greater Tunis (26 customers, 147 crates, trucks of 30 crates)

| Method | Total distance | vs. nearest neighbor |
| --- | --- | --- |
| Nearest neighbor (greedy) | 285.0 km | — |
| Clarke-Wright savings | 206.2 km | −27.6% |
| **Simulated annealing (best of 5 runs)** | **198.4 km** | **−30.4%** |

Across 5 runs with different random seeds, simulated annealing gave 198.4–203.6 km (average 199.9 km). Every run beat Clarke-Wright.

### How close to the true optimum?

For small problems I also compute the **proven optimal solution** with an exact dynamic-programming algorithm, so I can measure each heuristic's **optimality gap**.

![Gap to optimum](results/benchmark_gap_small.png)

| Customers | Nearest neighbor | Clarke-Wright | Simulated annealing |
| --- | --- | --- | --- |
| 8 | 21.7% | 0.0% | **0.0%** |
| 10 | 27.0% | 0.3% | **0.0%** |
| 12 | 13.7% | 2.9% | **0.0%** |
| 13 | 25.4% | 3.9% | **0.0%** |

*(average over 3 random instances per size)*

**Simulated annealing found the exact optimum on all 12 small instances.** On the 12 Tunis customers closest to the depot, it also matched the optimum: 68.22 km.

### Large instances (exact method impossible)

| Customers | Simulated annealing vs. Clarke-Wright |
| --- | --- |
| 30 | −3.9% distance |
| 60 | −1.6% distance |
| 100 | −1.8% distance |

Simulated annealing needs under 1 second per run for 100 customers. The exact method's running time grows exponentially, which is why metaheuristics are used in practice:

![Exact running time](results/benchmark_exact_time.png)

## Methods

| Method | Type | Idea | File |
| --- | --- | --- | --- |
| Nearest neighbor | Constructive heuristic | Always drive to the closest customer that still fits | [`vrp/heuristics.py`](vrp/heuristics.py) |
| Clarke-Wright savings (1964) | Constructive heuristic | Merge routes in order of the kilometers the merge saves | [`vrp/heuristics.py`](vrp/heuristics.py) |
| Simulated annealing | Metaheuristic | Random neighbor-based moves (relocate, swap, 2-opt, 2-opt\*), accepting worse moves with probability e^(−Δ/T), then a local-search polish | [`vrp/annealing.py`](vrp/annealing.py) |
| Exact dynamic programming | Exact method | Held-Karp for the best route of every customer group + set-partitioning DP | [`vrp/exact.py`](vrp/exact.py) |

Implementation notes:

- **Neighbor-based moves:** a customer only moves next to one of its 10 nearest customers. My first version with fully random moves never improved on Clarke-Wright on 100 customers. Restricting moves to near neighbors fixed that.
- **Automatic temperature:** the starting temperature is chosen from the size of sampled bad moves. An average bad move is accepted 10% of the time at the start, with geometric cooling to 1/1000 of that.
- **Distances:** haversine distance × 1.3 road factor (a common approximation of real road distance). Customer coordinates are approximate neighborhood centers.
- **Tests:** the exact solver is checked against brute force (trying every possible solution). All methods are checked for feasibility: every customer visited once, no truck over capacity.

## Run it

```bash
pip install -r requirements.txt
python main.py        # Greater Tunis demo: prints the routes, saves the charts in results/
python benchmark.py   # compares all methods on 21 instances (about 10-30 seconds)
pytest                # runs the automatic tests
```

Only `numpy`, `pandas` and `matplotlib` are needed. All the algorithms are written from scratch.

## Project structure

```
data/tunis_customers.csv   depot + 26 customers (name, lat, lon, demand)
vrp/instance.py            problem data and distance matrix
vrp/solution.py            solution format, total distance, feasibility check
vrp/heuristics.py          nearest neighbor, Clarke-Wright
vrp/annealing.py           simulated annealing + local search
vrp/exact.py               exact dynamic programming solver
vrp/plotting.py            charts
main.py                    Greater Tunis demo
benchmark.py               benchmark on random instances
tests/test_vrp.py          automatic tests
```

## Possible extensions

- Time windows (customers available only at certain hours): the VRPTW problem
- Multi-objective version: minimize distance **and** number of trucks, and plot the Pareto front
- Real road distances from OpenStreetMap (OSRM)
- Comparison with Google OR-Tools
- Interactive web demo with Streamlit

## Author

**Dhya Elhak Missaoui**. Research Master in Decision & Intelligent Computing, Optimization and Intelligent Systems track (ISAMM, joint programme with ESCT, University of Manouba). Licence in Embedded Systems & IoT (ISMAIK).

[LinkedIn](https://www.linkedin.com/in/dhya-missaoui-733b02203) · dhyatry@gmail.com
