"""Decision states and arrival-window targets.

A decision state (i, t) is a study zone and a 30-minute boundary with at least one drop-off in
[t - 30 min, t). Candidate j is reached after tau minutes and watched for the label window:
raw = requests in [t + tau, t + tau + window), net = raw - drop-offs there (freed drivers who
compete for those requests). The label is the candidate with the largest target; ties go to the
shorter trip, then the lower zone id.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import date

import numpy as np
import pandas as pd

MINUTE = pd.Timedelta(minutes=1)


class EventIndex:
    """Cumulative per-minute counts on a dense grid, so every window sum is two lookups.

    Covers [start, end); a window that reaches past `end` cannot be counted. `events` is one table or its parts.
    """

    def __init__(self, events: pd.DataFrame | Iterable[pd.DataFrame], zones: list[int], start, end):
        self.start, self.end = pd.Timestamp(start), pd.Timestamp(end)
        self.zones = np.array(sorted(zones))
        self.pos = pd.Series(np.arange(len(self.zones)), index=self.zones)
        self.minutes = int((self.end - self.start) / MINUTE)
        self.cum = {kind: np.zeros((len(self.zones), self.minutes + 1), np.int32) for kind in ("requests", "dropoffs")}
        for part in [events] if isinstance(events, pd.DataFrame) else events:
            part = part[(part["minute"] >= self.start) & (part["minute"] < self.end) & part["zone_id"].isin(self.zones)]
            z, m = self.pos[part["zone_id"]].to_numpy(), self.offset(part["minute"])
            for kind, grid in self.cum.items():
                np.add.at(grid, (z, m + 1), part[kind].to_numpy())
        for grid in self.cum.values():
            grid.cumsum(axis=1, out=grid)

    def offset(self, times) -> np.ndarray:
        return ((pd.to_datetime(pd.Series(times)) - self.start) // MINUTE).to_numpy(dtype=np.int64)

    def count(self, kind: str, zones, start_min: np.ndarray, length: int) -> np.ndarray:
        cum, pos = self.cum[kind], self.pos[np.asarray(zones)].to_numpy()
        return cum[pos, start_min + length] - cum[pos, start_min]


def decision_states(
    index: EventIndex, start, end, bin_minutes: int, is_workday: Callable[[date], bool]
) -> pd.DataFrame:
    """Every (zone, t) on the bin grid in [start, end) with at least one drop-off in the bin before t."""
    times = pd.date_range(start, end, freq=f"{bin_minutes}min", inclusive="left")
    t = index.offset(times)
    usable = (t >= bin_minutes) & (t <= index.minutes)
    times, t = times[usable], t[usable]
    drops = index.cum["dropoffs"][:, t] - index.cum["dropoffs"][:, t - bin_minutes]
    z, k = np.nonzero(drops > 0)
    states = pd.DataFrame({"origin": index.zones[z], "t": times[k], "dropoffs_before": drops[z, k]})
    states["workday"] = states["t"].dt.date.map(is_workday).astype(bool)
    return states.sort_values(["t", "origin"]).reset_index(drop=True)


def arrival_targets(
    index: EventIndex, states: pd.DataFrame, travel_time: pd.DataFrame, k: int, window: int
) -> pd.DataFrame:
    """One row per (state, candidate) with tau and the raw / net targets.

    States whose window reaches past the index end for any candidate are dropped whole, so every
    remaining state keeps its full candidate set.
    """
    states = states.assign(state_id=np.arange(len(states)), hour=states["t"].dt.hour)
    rows = states.merge(travel_time[travel_time["rank"] <= k], on=["origin", "hour", "workday"])
    start = index.offset(rows["t"]) + rows["tau_min"].to_numpy()
    fits = pd.Series(start + window <= index.minutes).groupby(rows["state_id"].to_numpy()).transform("all").to_numpy()
    rows, start = rows[fits].reset_index(drop=True), start[fits]
    rows["raw"] = index.count("requests", rows["dest"], start, window)
    rows["net"] = rows["raw"] - index.count("dropoffs", rows["dest"], start, window)
    cols = ["state_id", "origin", "t", "workday", "rank", "dest", "dist_km", "tau_min", "raw", "net"]
    return rows[cols].sort_values(["state_id", "rank"]).reset_index(drop=True)


def is_best(targets: pd.DataFrame, column: str) -> pd.Series:
    """True for the one candidate per state with the largest target (ties: shorter tau, lower zone id)."""
    order = targets.sort_values(["state_id", column, "tau_min", "dest"], ascending=[True, False, True, True])
    return pd.Series(targets.index.isin(order.drop_duplicates("state_id").index), index=targets.index)
