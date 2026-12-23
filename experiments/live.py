"""Score July through a live feed that differs from the settled trip records (exp06, exp07).

The feed drives everything recent: counts before t and trips under way. The 28-day history, the labels and the
driver approach times come from the settled records, and no model is refitted. Two remedies are scored next to it:
online weights, and a "usual level" taken from what the feed itself showed on past days.
"""

from __future__ import annotations

import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from common import END, FLOW, FULL, JULY, KEY, NEW, START, City, cached, cfg, city, design, fit, flow_features, head, head_net, hits, labels, rows

from rushhour.adapter import run_online  # noqa: E402
from rushhour.inflight import expected_dropoffs, fit_durations, open_trips  # noqa: E402
from july import matrix, model_rows, study_zones  # noqa: E402
from rushhour.aggregate import write_zone_events  # noqa: E402
from rushhour.clusters import CLUSTER_COLUMNS  # noqa: E402
from rushhour.features import RELATIVE_V2, _recent, feature_columns  # noqa: E402
from rushhour.labels import EventIndex  # noqa: E402
from run import FORGET  # noqa: E402

ZONES = study_zones()
CLEAN = "SELECT * FROM trips"


class AsSeen(City):
    """The usual level comes from the feed's own past, so a constant loss or delay cancels out."""

    def surprise(self, kind: str, start: int, stop: int) -> np.ndarray:
        return self.live.surprise(kind, start, stop)

    def inflow_surprise(self) -> np.ndarray:
        return self.live.inflow_surprise()


def durations() -> dict:
    return cached("durations.joblib", lambda: fit_durations(open_trips(cfg), ZONES, "2024-03-01", "2024-05-09"))


def ranker_inputs() -> pd.DataFrame:
    """July inputs of the published ranker, in the row order of rows('july')."""
    return cached("ranker_july.joblib", lambda: rows("july")[KEY].merge(model_rows()[2], on=KEY, validate="1:1"))


def ranker_score(data: pd.DataFrame) -> np.ndarray:
    columns = [c for c in feature_columns(data) if c not in CLUSTER_COLUMNS] + CLUSTER_COLUMNS
    return xgb.Booster(model_file=NEW / "ranker.json").predict(matrix(data, columns))


def through_feed(feed: str = CLEAN, open_feed: str | None = None) -> dict:
    """Hits of the ranker, the method and the two remedies when recent events come from the SQL query `feed`.
    `open_feed` replaces it for trips under way only."""
    first = START - pd.Timedelta(days=30)
    con = open_trips(JULY)
    con.execute(f"CREATE TEMP VIEW feed AS {feed}")
    con.execute(f"CREATE TEMP VIEW open_feed AS {open_feed or feed}")
    with tempfile.TemporaryDirectory() as tmp:
        events = pd.read_parquet(write_zone_events(con, ZONES, Path(tmp) / "events.parquet", "feed"))
    _, cum = expected_dropoffs(con, durations(), ZONES, first, END, "open_feed")
    con.close()

    settled, index = city("july"), EventIndex(events, ZONES, first, END)
    settled.live = replace(settled, index=index, cum=cum)
    data, inputs = rows("july"), ranker_inputs()
    recent = _recent(inputs, index, cfg["features"]["lookback_minutes"], 30)
    inputs = inputs.assign(**{k: np.asarray(v, "float32") for k, v in recent.items()})
    by_state = inputs.groupby("state_id")
    for c in [c for c in cfg["features"]["relative"] + RELATIVE_V2 if c in recent]:
        inputs[f"{c}_gap"] = inputs[c] - by_state[c].transform("max")
        inputs[f"{c}_rank"] = by_state[c].rank(ascending=False, method="min")
    data["frozen"] = ranker_score(inputs)

    calib = rows("calib")
    theta, hess = fit(design(calib, calib["frozen"], FULL), labels(calib)[0])
    out = {"ranker": hits(data, data["frozen"])}
    for name, where in (("method", settled), ("method, history as seen", AsSeen(**vars(settled)))):
        data[FLOW] = flow_features(data, where)
        data["head"] = head_net(head(), where, data)
        x = design(data, data["frozen"], FULL)
        out[name] = hits(data, x @ theta)
        if where is settled:
            out["method, online weights"] = hits(data, run_online(x, *labels(data), theta, hess, FORGET)[0])
    return out
