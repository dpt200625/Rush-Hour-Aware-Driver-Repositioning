"""Stage 3 modelling table: one row per (decision state, candidate) with past-only features.

A feature at decision time t uses only what is known before t:
- recent:   requests, drop-offs and net at the candidate (dest_*) and the origin (origin_*) in [t - L, t)
- history:  the candidate's requests and net in the arrival window [t + tau, t + tau + 30 min) on the
            same-type days (workday or not) among the `history_days` days before t's day; Stage 5 adds
            the same weekday, a recency-weighted mean, the spread, and the neighbouring windows
- approach: median Uber approach time in the 30-minute bin of arrivals that ends at t
Within-state features (gap to the best candidate, rank) and the labels depend on K, so
`candidate_view` adds them after the rows are cut to K candidates.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from rushhour.config import DAY_MINUTES, Config
from rushhour.labels import EventIndex, arrival_targets, decision_states, is_best

ID_COLUMNS = ["split", "state_id", "origin", "dest", "t", "segment"]
TARGETS = ["raw", "net"]
LABELS = [f"best_{target}" for target in TARGETS]
# Stage 5: added after the Stage 4 diagnosis; the Stage 4 baselines (V1) are fitted without them.
HISTORY_V2 = ["dest_hist_dow_req", "dest_hist_dow_net", "dest_hist_net_recent", "dest_hist_net_std",
              "dest_hist_net_before", "dest_hist_net_after"]
RELATIVE_V2 = ["dest_net_60", "dest_net_trend", "dest_hist_req", "dest_prev_net"]
V2_COLUMNS = HISTORY_V2 + [f"{c}_{kind}" for c in RELATIVE_V2 for kind in ("gap", "rank")]


def modelling_table_file(cfg: Config) -> Path:
    return cfg.data_dir("processed") / "modelling_table.parquet"


def k_max(cfg: Config) -> int:
    """Largest K in use; smaller K are prefixes of the same candidate list."""
    c = cfg["candidates"]
    return max([c["k_nearest"], *c["k_sensitivity"]])


def feature_columns(table: pd.DataFrame, v1: bool = False) -> list[str]:
    """Model inputs: every column except ids, segment, targets and labels (zone ids stay out, D6).

    v1=True drops the Stage 5 additions, giving the 32 features the Stage 4 baselines use.
    """
    skip = ID_COLUMNS + TARGETS + LABELS + (V2_COLUMNS if v1 else [])
    return [c for c in table.columns if c not in skip]


def _window(index: EventIndex, zones, start: np.ndarray, length: int) -> tuple[np.ndarray, np.ndarray]:
    """Requests and net (requests - drop-offs) in [start, start + length) minutes."""
    req = index.count("requests", zones, start, length)
    return req, req - index.count("dropoffs", zones, start, length)


def _recent(rows: pd.DataFrame, index: EventIndex, lookbacks: list[int], bin_minutes: int) -> dict:
    t = index.offset(rows["t"])
    out = {}
    for minutes in lookbacks:
        req, net = _window(index, rows["dest"], t - minutes, minutes)
        out |= {f"dest_req_{minutes}": req, f"dest_drop_{minutes}": req - net, f"dest_net_{minutes}": net}
    last = _window(index, rows["dest"], t - bin_minutes, bin_minutes)[1]
    before = _window(index, rows["dest"], t - 2 * bin_minutes, bin_minutes)[1]
    out["dest_net_trend"] = last - before
    req, net = _window(index, rows["origin"], t - bin_minutes, bin_minutes)
    out |= {f"origin_drop_{bin_minutes}": req - net, f"origin_net_{bin_minutes}": net}
    out[f"origin_net_{2 * bin_minutes}"] = _window(index, rows["origin"], t - 2 * bin_minutes, 2 * bin_minutes)[1]
    return out


def _history(rows: pd.DataFrame, index: EventIndex, is_workday, days: int, window: int, half_life: float) -> dict:
    """Arrival-window history on the same-type days among the `days` days before t's day.

    Means over those days (all, same weekday, weighted towards recent days), their spread, the latest
    such day, and the means of the windows just before and after the arrival window.
    """
    t = index.offset(rows["t"])
    arrive = t + rows["tau_min"].to_numpy()
    day = t // DAY_MINUTES
    n_days = int(day.max(initial=0)) + 1
    workday = np.array([is_workday((index.start + pd.Timedelta(days=d)).date()) for d in range(n_days)])
    sums = {k: np.zeros(len(rows)) for k in ("n", "req", "net", "net2", "w", "w_net", "dow_n", "dow_req", "dow_net", "before", "after")}
    prev_net = np.full(len(rows), np.nan)
    for back in range(1, days + 1):
        same_type = workday[day - back] == workday[day]
        same_dow = same_type & (back % 7 == 0)  # same weekday, unless one of the two days is a holiday
        weight = same_type * 0.5 ** ((back - 1) / half_life)
        start = arrive - back * DAY_MINUTES
        req, net = _window(index, rows["dest"], start, window)
        for key, value in [("n", same_type), ("req", same_type * req), ("net", same_type * net),
                           ("net2", same_type * net**2), ("w", weight), ("w_net", weight * net),
                           ("dow_n", same_dow), ("dow_req", same_dow * req), ("dow_net", same_dow * net),
                           ("before", same_type * _window(index, rows["dest"], start - window, window)[1]),
                           ("after", same_type * _window(index, rows["dest"], start + window, window)[1])]:
            sums[key] += value
        prev_net = np.where(np.isnan(prev_net) & same_type, net, prev_net)  # latest same-type day
    s = sums
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s["net"] / s["n"]
        return {
            "dest_hist_req": s["req"] / s["n"], "dest_hist_net": mean, "dest_prev_net": prev_net,
            "dest_hist_dow_req": s["dow_req"] / s["dow_n"], "dest_hist_dow_net": s["dow_net"] / s["dow_n"],
            "dest_hist_net_recent": s["w_net"] / s["w"],
            "dest_hist_net_std": np.sqrt(np.maximum(s["net2"] / s["n"] - mean**2, 0)),
            "dest_hist_net_before": s["before"] / s["n"], "dest_hist_net_after": s["after"] / s["n"],
        }


def _approach(rows: pd.DataFrame, approach: pd.DataFrame, bin_minutes: int) -> dict:
    """Approach time of the arrival bin [t - 30 min, t), the latest bin fully known at t."""
    ends = (approach["bin_start"] + pd.Timedelta(minutes=bin_minutes)).astype(rows["t"].dtype)
    known = approach.assign(t=ends)[["zone_id", "t", "approach_min", "trips"]]
    dest = rows[["dest", "t"]].merge(known.rename(columns={"zone_id": "dest"}), on=["dest", "t"], how="left")
    origin = rows[["origin", "t"]].merge(known.rename(columns={"zone_id": "origin"}), on=["origin", "t"], how="left")
    return {
        "dest_approach": dest["approach_min"].to_numpy(),
        "dest_approach_trips": dest["trips"].fillna(0).to_numpy(),
        "origin_approach": origin["approach_min"].to_numpy(),
    }


def _calendar(rows: pd.DataFrame, cfg: Config) -> dict:
    angle = 2 * np.pi * (rows["t"].dt.hour * 60 + rows["t"].dt.minute) / DAY_MINUTES
    segment = rows["t"].map({t: cfg.segment_of(t) for t in rows["t"].unique()})
    rush = [s.name for s in cfg.segments if s.group == "rush"]
    return {"segment": segment, "hour_sin": np.sin(angle), "hour_cos": np.cos(angle),
            "day_of_week": rows["t"].dt.day_of_week, "rush": segment.isin(rush)}


def build_rows(
    index: EventIndex, states: pd.DataFrame, approach: pd.DataFrame, travel_time: pd.DataFrame, cfg: Config
) -> pd.DataFrame:
    """Candidates (up to K max), raw / net targets and past-only features for the given decision states."""
    f, bin_minutes = cfg["features"], cfg["time"]["bin_minutes"]
    if index.start != index.start.normalize():
        raise ValueError("the event index must start at midnight, so day offsets match calendar days")
    window = cfg["time"]["label_window_minutes"]
    reach = max(*f["lookback_minutes"], 2 * bin_minutes, f["history_days"] * DAY_MINUTES + window)
    if len(states) and (index.offset(states["t"]) - reach).min() < 0:
        raise ValueError(f"features look back {reach} minutes, past the event index start {index.start}")
    rows = arrival_targets(index, states, travel_time, k_max(cfg), window)
    return rows.assign(
        is_stay=rows["rank"] == 0,
        **_calendar(rows, cfg),
        **_recent(rows, index, f["lookback_minutes"], bin_minutes),
        **_history(rows, index, cfg.is_workday, f["history_days"], window, f["history_half_life_days"]),
        **_approach(rows, approach, bin_minutes),
    )


def build_split(
    cfg: Config, split: str, events: pd.DataFrame, approach: pd.DataFrame, travel_time: pd.DataFrame, zone_ids: list[int]
) -> pd.DataFrame:
    """Rows of every decision state in one partition. Features may look back into earlier partitions;
    the event index ends with the partition, so no label window crosses into the next one."""
    p = cfg.period(split)
    start, end = pd.Timestamp(p.start), pd.Timestamp(p.end) + pd.Timedelta(days=1)
    index = EventIndex(events, zone_ids, pd.Timestamp(cfg.period("warmup").start), end)
    states = decision_states(index, start, end, cfg["time"]["bin_minutes"], cfg.is_workday)
    return build_rows(index, states, approach, travel_time, cfg)


def build_table(
    cfg: Config, splits: list[str], events: pd.DataFrame, approach: pd.DataFrame, travel_time: pd.DataFrame,
    zone_ids: list[int],
) -> pd.DataFrame:
    """All partitions in one long table with unique state ids; floats are stored as float32."""
    parts, offset = [], 0
    for split in splits:
        rows = build_split(cfg, split, events, approach, travel_time, zone_ids)
        parts.append(rows.assign(split=split, state_id=rows["state_id"] + offset))
        offset += int(rows["state_id"].max()) + 1
    table = pd.concat(parts, ignore_index=True)
    floats = table.select_dtypes("float64").columns
    table[floats] = table[floats].astype("float32")
    return table[ID_COLUMNS + TARGETS + feature_columns(table)]


def candidate_view(table: pd.DataFrame, cfg: Config, k: int | None = None) -> pd.DataFrame:
    """Rows of stay + the k nearest candidates, with within-state comparisons and the best_raw / best_net labels."""
    view = table[table["rank"] <= (k or cfg["candidates"]["k_nearest"])].copy()
    by_state = view.groupby("state_id")
    for col in cfg["features"]["relative"] + RELATIVE_V2:
        view[f"{col}_gap"] = view[col] - by_state[col].transform("max")
        view[f"{col}_rank"] = by_state[col].rank(ascending=False, method="min")
    for target in TARGETS:
        view[f"best_{target}"] = is_best(view, target)
    return view
