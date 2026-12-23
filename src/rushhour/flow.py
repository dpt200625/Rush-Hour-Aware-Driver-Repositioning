"""Surprises: what is happening now minus what the last 28 days say is normal at this clock time.

`City` holds counts per decision time and zone. `flow_features` gives the surprises of candidate rows;
`head_inputs` gives the inputs of the small tree head that predicts the net surprise of a zone.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from rushhour.aggregate import events_file
from rushhour.labels import EventIndex

DAY, WINDOW = 48, 30                  # decision times per day, label window in minutes
HISTORY = 28                          # days that define the usual level
TAUS = np.array([0, 5, 10, 15, 20])   # arrival delays the head is trained on
SURPRISES = ["inflow_surprise", "req_surprise_30", "req_surprise_60", "drop_surprise_30"]
FLOW = ["inflow", *SURPRISES, "near_req_surprise", "city_req_surprise", "city_inflow_surprise", "flow_net"]


def same_type_mean(x: np.ndarray, workday: np.ndarray, days: int = HISTORY, per_day: int = DAY) -> np.ndarray:
    """Mean of x[t - k days] over the past `days` days of the same type; NaN in the first `days` days."""
    total, n = np.zeros_like(x, dtype="float64"), np.zeros(len(x))
    for k in range(1, days + 1):
        same = workday[k * per_day:] == workday[:-k * per_day]
        total[k * per_day:] += x[:-k * per_day] * same.reshape(-1, *[1] * (x.ndim - 1))
        n[k * per_day:] += same
    out = total / np.maximum(n, 1).reshape(-1, *[1] * (x.ndim - 1))
    out[: days * per_day] = np.nan
    return out


@dataclass
class City:
    times: pd.DatetimeIndex
    zones: np.ndarray
    workday: np.ndarray     # per decision time
    offsets: np.ndarray
    cum: np.ndarray         # expected drop-offs of trips under way: time x zone x offset
    index: EventIndex
    near: np.ndarray        # zone x zone weights: the mean of the 5 nearest zones
    live: City | None = None    # the feed seen at decision time, when it differs from the settled records
    per_day: int = DAY          # decision times per day held in `times`

    @classmethod
    def load(cls, cfg, end="2024-07-01", events: pd.DataFrame | None = None, cum: np.ndarray | None = None) -> City:
        f = np.load(cfg.data_dir("processed") / "inflight.npz")
        times = pd.DatetimeIndex(f["times"])
        times = times[times < end]
        zones = f["zones"]
        events = pd.read_parquet(events_file(cfg)) if events is None else events
        tt = pd.read_parquet(cfg.data_dir("processed") / "candidate_travel_time.parquet")
        tt = tt[tt["rank"].between(1, 5)].drop_duplicates(["origin", "rank"])
        near = np.zeros((len(zones), len(zones)))
        near[np.searchsorted(zones, tt["origin"]), np.searchsorted(zones, tt["dest"])] = 0.2
        return cls(times, zones, np.array([cfg.is_workday(t.date()) for t in times]), f["offsets"],
                   (f["cum"] if cum is None else cum)[: len(times)].astype("float64"),
                   EventIndex(events, zones.tolist(), times[0], times[-1] + pd.Timedelta(minutes=30)), near)

    def at(self, t: pd.Timestamp) -> City:
        """Only t and the same clock time on the days before it: all that the inputs at t need."""
        i = self.times.get_loc(t) - self.per_day * np.arange(HISTORY, -1, -1)
        if i[0] < 0:
            raise ValueError(f"{t} has fewer than {HISTORY} days of history")
        return replace(self, times=self.times[i], workday=self.workday[i], cum=self.cum[i], per_day=1)

    def usual(self, x: np.ndarray) -> np.ndarray:
        return same_type_mean(x, self.workday, per_day=self.per_day)

    def count(self, kind: str, start: int, stop: int) -> np.ndarray:
        """Events in [t + start, t + stop), time x zone; cut off at the ends of the data."""
        c, at = self.index.cum[kind], self.index.offset(self.times)
        last = c.shape[1] - 1
        return (c[:, np.clip(at + stop, 0, last)] - c[:, np.clip(at + start, 0, last)]).T.astype("float64")

    def surprise(self, kind: str, start: int, stop: int) -> np.ndarray:
        """Events now, as the feed shows them, minus the usual number from the settled records."""
        return (self.live or self).count(kind, start, stop) - self.usual(self.count(kind, start, stop))

    def inflow_surprise(self) -> np.ndarray:
        return (self.live or self).cum - self.usual(self.cum)


def flow_features(rows: pd.DataFrame, city: City) -> pd.DataFrame:
    """The FLOW columns for candidate rows (needs t, dest, tau_min, dest_hist_net), in row order."""
    ti, zi = city.times.get_indexer(rows["t"]), np.searchsorted(city.zones, rows["dest"])
    tau, offsets = rows["tau_min"].to_numpy("float64"), city.offsets

    def window(c: np.ndarray) -> np.ndarray:
        """c is cumulative over `offsets`; its value in [tau, tau + 30), linear between offsets."""
        def at_offset(m):
            m = np.minimum(m, offsets[-1]) / offsets[1]
            i = np.minimum(m.astype(int), len(offsets) - 2)
            return c[ti, zi, i] * (1 - (m - i)) + c[ti, zi, i + 1] * (m - i)
        return at_offset(tau + WINDOW) - at_offset(tau)

    cum_surprise = city.inflow_surprise()
    req_30 = city.surprise("requests", -30, 0)
    out = {
        "inflow": window((city.live or city).cum), "inflow_surprise": window(cum_surprise),
        "req_surprise_30": req_30[ti, zi],
        "req_surprise_60": city.surprise("requests", -60, -30)[ti, zi],
        "drop_surprise_30": city.surprise("dropoffs", -30, 0)[ti, zi],
        "near_req_surprise": (req_30 @ city.near.T)[ti, zi],
        "city_req_surprise": req_30.sum(1)[ti], "city_inflow_surprise": cum_surprise[:, :, 6].sum(1)[ti],
    }
    # flow balance with no fitted parameter: usual net minus the extra drivers already on their way
    out["flow_net"] = rows["dest_hist_net"].to_numpy("float64") - out["inflow_surprise"]
    return pd.DataFrame(out, index=rows.index)[FLOW].astype("float32")


def head_inputs(city: City) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inputs (tau x time x zone x feature), standardised target and its scale, on the grid of TAUS.

    Surprises are divided by sqrt(usual requests + usual drop-offs + 1) of the arrival window.
    """
    req = {a: city.surprise("requests", a, b) for a, b in [(-10, 0), (-20, -10), (-30, -20), (-60, -30), (-120, -60), (-240, -120)]}
    drop = {a: city.surprise("dropoffs", a, b) for a, b in [(-10, 0), (-30, -10), (-60, -30), (-120, -60)]}
    last_30 = req[-10] + req[-20] + req[-30]
    cum_surprise = city.inflow_surprise()
    shape = (len(city.times), len(city.zones))
    hour = (city.times.hour + city.times.minute / 60).to_numpy()
    inputs, target, scale = [], [], []
    for tau in TAUS:
        r, d = city.count("requests", tau, tau + WINDOW), city.count("dropoffs", tau, tau + WINDOW)
        usual_r, usual_d = city.usual(r), city.usual(d)
        inflow = cum_surprise[:, :, (tau + WINDOW) // 5] - cum_surprise[:, :, tau // 5]
        s = np.sqrt(usual_r + usual_d + 1)
        columns = [*(x / s for x in req.values()), *(x / s for x in drop.values()), inflow / s,
                   last_30 @ city.near.T / s, inflow @ city.near.T / s, drop[-30] @ city.near.T / s,
                   np.broadcast_to(last_30.sum(1)[:, None] / 50, shape), np.broadcast_to(inflow.sum(1)[:, None] / 50, shape),
                   s, (usual_r - usual_d) / s, np.full(shape, float(tau)),
                   np.broadcast_to(hour[:, None], shape), np.broadcast_to(city.workday[:, None].astype(float), shape)]
        inputs.append(np.stack(columns, -1).astype("float32"))
        target.append((r - d - usual_r + usual_d) / s)
        scale.append(s)
    return np.stack(inputs), np.stack(target), np.stack(scale)
