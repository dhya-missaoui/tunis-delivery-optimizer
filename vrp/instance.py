"""Problem data: where the depot and customers are, what they order, truck capacity.

An *instance* is one concrete problem to solve. Index 0 is always the depot
(the warehouse); indexes 1..n are customers.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Roads are not straight lines. Multiplying the straight-line distance by ~1.3
# is a common rough estimate of real driving distance in cities.
ROAD_FACTOR = 1.3
EARTH_RADIUS_KM = 6371.0


@dataclass
class Instance:
    name: str
    names: list[str]      # names[0] is the depot
    lat: np.ndarray
    lon: np.ndarray
    demand: np.ndarray    # demand[0] = 0 (the depot orders nothing)
    capacity: int         # how much one truck can carry
    dist: np.ndarray      # dist[i][j] = road distance in km from i to j

    @property
    def n_customers(self) -> int:
        return len(self.names) - 1


def distance_matrix(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Great-circle (haversine) distance between every pair of points, in km,
    multiplied by ROAD_FACTOR to approximate driving distance."""
    lat_r = np.radians(lat)[:, None]
    lon_r = np.radians(lon)[:, None]
    dlat = lat_r - lat_r.T
    dlon = lon_r - lon_r.T
    a = np.sin(dlat / 2) ** 2 + np.cos(lat_r) * np.cos(lat_r.T) * np.sin(dlon / 2) ** 2
    straight = 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))
    return straight * ROAD_FACTOR


def load_csv(path: str, capacity: int, name: str | None = None) -> Instance:
    """Read a CSV with columns name,lat,lon,demand. The first row is the depot."""
    df = pd.read_csv(path)
    lat = df["lat"].to_numpy(float)
    lon = df["lon"].to_numpy(float)
    demand = df["demand"].to_numpy(int)
    if demand[0] != 0:
        raise ValueError("The first row must be the depot with demand 0")
    if demand.max() > capacity:
        raise ValueError("A customer orders more than one truck can carry")
    return Instance(name or path, df["name"].tolist(), lat, lon, demand, capacity,
                    distance_matrix(lat, lon))


def random_instance(n: int, capacity: int = 30, seed: int = 0) -> Instance:
    """Create n random customers around Greater Tunis (for testing and benchmarks).
    The same seed always gives the same instance, so results are reproducible."""
    rng = np.random.default_rng(seed)
    lat = np.concatenate([[36.8390], rng.uniform(36.72, 36.93, n)])
    lon = np.concatenate([[10.2050], rng.uniform(10.09, 10.34, n)])
    demand = np.concatenate([[0], rng.integers(1, 11, n)])
    names = ["Depot"] + [f"C{i}" for i in range(1, n + 1)]
    return Instance(f"random-n{n}-s{seed}", names, lat, lon, demand, capacity,
                    distance_matrix(lat, lon))


def subset(inst: Instance, customers: list[int], name: str) -> Instance:
    """A smaller instance with the depot and only the chosen customers."""
    idx = [0] + list(customers)
    return Instance(name, [inst.names[i] for i in idx], inst.lat[idx], inst.lon[idx],
                    inst.demand[idx], inst.capacity, inst.dist[np.ix_(idx, idx)])
