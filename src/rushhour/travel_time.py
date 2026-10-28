"""Candidate destinations and the travel-time model tau(origin, destination, hour, day type).

tau = detour(origin, destination) * distance / speed(hour, day type). The speed is the median
centroid-to-centroid speed of trips between candidate pairs in that hour and day type; the
detour is each pair's median ratio of observed to speed-predicted time. Both are trip-level
medians, so no minimum-count threshold is needed. A pair with no trip gets the median detour.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from rushhour.config import Config
from rushhour.data import register_calendar


def travel_time_file(cfg: Config) -> Path:
    return cfg.data_dir("processed") / "candidate_travel_time.parquet"


def candidate_table(zones: pd.DataFrame, k: int) -> pd.DataFrame:
    """Stay (rank 0) plus the k nearest zones by centroid distance; ties go to the lower zone id."""
    zones = zones.sort_values("zone_id").reset_index(drop=True)
    xy = zones[["centroid_x_km", "centroid_y_km"]].to_numpy()
    dist = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    np.fill_diagonal(dist, -1.0)  # the origin itself always comes first
    order = np.argsort(dist, axis=1, kind="stable")[:, : k + 1]
    ids = zones["zone_id"].to_numpy()
    rows = [
        (ids[o], rank, ids[j], max(dist[o, j], 0.0))
        for o in range(len(ids))
        for rank, j in enumerate(order[o])
    ]
    return pd.DataFrame(rows, columns=["origin", "rank", "dest", "dist_km"])


def fit_window(cfg: Config) -> tuple:
    """[start, end) of the partitions the travel-time model is fitted on."""
    parts = [cfg.period(name) for name in cfg["travel_time"]["fit_partitions"]]
    return min(p.start for p in parts), max(p.end for p in parts) + timedelta(days=1)


def fit_travel_time(
    con: duckdb.DuckDBPyConnection, cfg: Config, candidates: pd.DataFrame, source: str = "trips"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit speed(hour, workday) and detour(origin, dest) on trips between candidate pairs."""
    register_calendar(con, cfg)
    start, end = fit_window(cfg)
    con.register("candidate_pairs", candidates[candidates["rank"] > 0])
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE pair_trips AS
        SELECT c.origin, c.dest, c.dist_km, hour(t.pickup_datetime) AS hour,
               is_workday(t.pickup_datetime) AS workday, t.trip_time / 60.0 AS minutes
        FROM {source} t JOIN candidate_pairs c ON t.pu_zone = c.origin AND t.do_zone = c.dest
        WHERE t.pickup_datetime >= TIMESTAMP '{start}' AND t.dropoff_datetime < TIMESTAMP '{end}'
        """
    )
    speed = con.sql(
        "SELECT hour, workday, median(dist_km / minutes) AS km_per_min, count(*) AS trips "
        "FROM pair_trips GROUP BY ALL ORDER BY workday, hour"
    ).df()
    if len(speed) != 48:
        raise ValueError(f"speed needs all 24 hours x 2 day types, got {len(speed)} cells")
    con.register("speed", speed)
    detour = con.sql(
        "SELECT origin, dest, median(minutes * s.km_per_min / dist_km) AS detour, count(*) AS trips "
        "FROM pair_trips JOIN speed s USING (hour, workday) GROUP BY ALL ORDER BY origin, dest"
    ).df()
    return speed, detour


def travel_time_table(candidates: pd.DataFrame, speed: pd.DataFrame, detour: pd.DataFrame) -> pd.DataFrame:
    """tau in whole minutes for every candidate pair, hour and day type; staying costs 0 minutes."""
    table = candidates.merge(speed[["hour", "workday", "km_per_min"]], how="cross")
    table = table.merge(detour[["origin", "dest", "detour"]], on=["origin", "dest"], how="left")
    table["detour"] = table["detour"].fillna(detour["detour"].median())
    moving = np.maximum(1, np.rint(table["detour"] * table["dist_km"] / table["km_per_min"]))
    table["tau_min"] = np.where(table["rank"] == 0, 0, moving).astype(int)
    cols = ["origin", "rank", "dest", "dist_km", "hour", "workday", "tau_min"]
    return table[cols].sort_values(["origin", "workday", "hour", "rank"]).reset_index(drop=True)
