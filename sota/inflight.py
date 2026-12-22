"""Expected drop-offs from trips that are already under way at decision time t.

A trip requested before t and not finished at t has a known destination. Its chance of ending in a
future window follows from the time it has already taken (a conditional survival probability), so
part of the label window's drop-offs is known in advance: the departure process of an M_t/G/inf queue.
Only facts known at t are used: request, pickup (if it has happened), destination, "not finished yet".
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from rushhour.data import connect, register_calendar, register_clean_trips

STEP = 30                             # decision grid, minutes
OFFSETS = np.arange(0, 71, 5)         # minutes after t at which the expected count is stored
MAX_AGE = 180                         # older requests are ignored (mostly scheduled rides)
EDGES = np.linspace(-2.5, 2.5, 501)   # log-duration residual grid of the survival table


def fit_durations(con, zone_ids: list[int], start, end) -> dict:
    """Log-duration = pair median + (hour, day type) shift + residual, for rides (from pickup) and
    for waiting trips (from request). Fitted on trips that ended before `end`."""
    zones, out = ", ".join(map(str, zone_ids)), {}
    for kind, begin in (("ride", "pickup_datetime"), ("wait", "request_datetime")):
        con.execute(f"""
            CREATE OR REPLACE TEMP TABLE d AS
            SELECT coalesce(pu_zone, 0) AS pu, do_zone AS dz, hour({begin}) AS h, is_workday({begin}) AS w,
                   ln(greatest(date_diff('second', {begin}, dropoff_datetime), 30) / 60.0) AS y
            FROM trips WHERE do_zone IN ({zones}) AND {begin} >= '{start}' AND dropoff_datetime < '{end}'
                         AND date_diff('minute', {begin}, dropoff_datetime) < {MAX_AGE} USING SAMPLE 30 PERCENT (system, 42)""")
        zone = con.sql("SELECT dz, median(y) AS m FROM d GROUP BY 1").df().set_index("dz")["m"]
        pair = con.sql("SELECT pu, dz, median(y) AS m FROM d GROUP BY 1, 2 HAVING count(*) >= 20").df()
        mu = np.tile(zone.reindex(range(266)).fillna(zone.median()).to_numpy(), (266, 1))
        mu[pair["pu"], pair["dz"]] = pair["m"]
        con.register("mu_t", pd.DataFrame({"pu": np.repeat(np.arange(266), 266), "dz": np.tile(np.arange(266), 266), "m": mu.ravel()}))
        shift = np.zeros((2, 24))
        s = con.sql("SELECT w, h, median(y - m) AS s FROM d JOIN mu_t USING (pu, dz) GROUP BY 1, 2").df()
        shift[s["w"].astype(int), s["h"]] = s["s"]
        r = con.sql("SELECT y - m AS r, w, h FROM d JOIN mu_t USING (pu, dz) USING SAMPLE 1000000").df()
        r = r["r"].to_numpy() - shift[r["w"].astype(int), r["h"]]
        survival = 1 - np.searchsorted(np.sort(r), EDGES) / len(r)
        out[kind] = {"mu": mu, "shift": shift, "survival": np.maximum(survival, 1e-6)}
    return out


def open_trips(cfg):
    """DuckDB connection with the cleaned trips and the calendar, within a small memory budget."""
    con = connect(cfg)
    con.execute("SET memory_limit = '1200MB'; SET threads = 4")
    register_calendar(con, cfg)
    register_clean_trips(con, cfg)
    return con


def expected_dropoffs(con, model: dict, zone_ids: list[int], start, end, source: str = "trips") -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Cumulative expected drop-offs E[time, zone, offset] in [t, t + offset) from trips under way at t."""
    zones = ", ".join(map(str, zone_ids))
    grid = pd.date_range(start, end, freq=f"{STEP}min", inclusive="left")
    pos = np.full(266, -1); pos[zone_ids] = np.arange(len(zone_ids))
    out = np.zeros((len(grid), len(zone_ids), len(OFFSETS)))
    for lo in pd.date_range(grid[0], end, freq="10D", inclusive="left"):
        hi = min(lo + pd.Timedelta(days=10), pd.Timestamp(end))
        rows = con.sql(f"""
            WITH a AS (SELECT *, time_bucket(INTERVAL {STEP} MINUTE, request_datetime) + INTERVAL {STEP} MINUTE AS t0 FROM {source}
                       WHERE do_zone IN ({zones}) AND request_datetime >= TIMESTAMP '{lo}' - INTERVAL {MAX_AGE} MINUTE AND request_datetime < '{hi}'),
                 b AS (SELECT *, unnest(generate_series(t0, least(dropoff_datetime, request_datetime + INTERVAL {MAX_AGE} MINUTE), INTERVAL {STEP} MINUTE)) AS t FROM a)
            SELECT (epoch(t) - epoch(TIMESTAMP '{grid[0]}'))::INTEGER // {STEP * 60} AS ti, do_zone::SMALLINT AS dz, coalesce(pu_zone, 0)::SMALLINT AS pu,
                   pickup_datetime < t AS riding,
                   (epoch(t) - epoch(CASE WHEN pickup_datetime < t THEN pickup_datetime ELSE request_datetime END))::FLOAT / 60 AS age,
                   hour(CASE WHEN pickup_datetime < t THEN pickup_datetime ELSE request_datetime END)::TINYINT AS h,
                   is_workday(CASE WHEN pickup_datetime < t THEN pickup_datetime ELSE request_datetime END) AS w
            FROM b WHERE t >= '{lo}' AND t < '{hi}'""").df()
        for kind, part in (("ride", rows[rows["riding"]]), ("wait", rows[~rows["riding"]])):
            m = model[kind]
            for i in range(0, len(part), 500_000):
                c = part.iloc[i:i + 500_000]
                mu = m["mu"][c["pu"], c["dz"]] + m["shift"][c["w"].astype(int), c["h"]]
                age = np.maximum(c["age"].to_numpy("float64"), 0.02)
                alive = np.interp(np.log(age) - mu, EDGES, m["survival"])
                cell = c["ti"].to_numpy() * len(zone_ids) + pos[c["dz"]]
                for o, minutes in enumerate(OFFSETS[1:], 1):
                    p = 1 - np.interp(np.log(age + minutes) - mu, EDGES, m["survival"]) / alive
                    out[..., o] += np.bincount(cell, p, minlength=out[..., 0].size).reshape(out.shape[:2])
    return grid, out
