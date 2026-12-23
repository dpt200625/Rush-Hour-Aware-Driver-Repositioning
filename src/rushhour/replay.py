"""July 2024 played back: what the final method would have advised at any half hour. Used by the API and the demo."""

from __future__ import annotations

from functools import lru_cache

import joblib
import pandas as pd

from rushhour.aggregate import approach_file
from rushhour.config import july_config, load_config
from rushhour.flow import City
from rushhour.model import MODEL_FILE, rank_zones
from rushhour.travel_time import travel_time_file
from rushhour.zones import load_zone_lookup


class Replay:
    def __init__(self) -> None:
        self.cfg = july_config(load_config())
        self.model = joblib.load(MODEL_FILE)
        self.approach, self.travel_time = pd.read_parquet(approach_file(self.cfg)), pd.read_parquet(travel_time_file(self.cfg))
        july = self.cfg.period("test")
        end = pd.Timestamp(july.end) + pd.Timedelta(days=1)
        self.city = City.load(self.cfg, end=end)
        self.zones = load_zone_lookup(self.cfg).set_index("zone_id")["zone"].loc[self.city.zones]
        self.times = pd.date_range(july.start, end - pd.Timedelta(hours=1), freq="30min")    # later windows run past the data
        self.at = lru_cache(maxsize=64)(self._at)

    def _at(self, t: pd.Timestamp) -> pd.DataFrame:
        """The ranking of every zone at time t; computed once, then looked up."""
        rows = rank_zones(self.model, self.city, self.approach, self.travel_time, self.cfg, t)
        return rows.assign(rank=rows.groupby("origin").cumcount() + 1, zone=rows["dest"].map(self.zones))

    def advice(self, zone: int, t: pd.Timestamp) -> pd.DataFrame:
        """The candidates of a driver in `zone` at time t, best first."""
        rows = self.at(t)
        return rows[rows["origin"] == zone]
