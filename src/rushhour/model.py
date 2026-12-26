"""The final method as one object, and the only way to score with it: training, API and demo all use this file.

    model = joblib.load(model_file(cfg))
    rank_zones(model, city, approach, travel_time, cfg, t)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from rushhour.adapter import FULL, design
from rushhour.clusters import cluster_features
from rushhour.config import Config
from rushhour.features import build_rows, candidate_view
from rushhour.flow import City, flow_features
from rushhour.head import head_net

TIE_BREAK = ["tau_min", "dest"]    # equal scores or counts: the shorter trip, then the lower zone id


def model_file(cfg: Config) -> Path:
    return cfg.data_root / "models" / "flow_balance.joblib"


def matrix(rows: pd.DataFrame, columns: list[str], label: str | None = None, groups: bool = False) -> xgb.DMatrix:
    x = rows[columns]
    x = x.astype({c: "float32" for c in columns if x[c].dtype == bool})
    return xgb.DMatrix(x, label=None if label is None else rows[label], enable_categorical=True, qid=rows["state_id"] if groups else None, nthread=6)


@dataclass
class Ranker:
    booster: xgb.Booster
    clusters: pd.Series       # zone -> cluster
    profiles: pd.DataFrame    # zone x (workday, slot)

    def score(self, rows: pd.DataFrame, cfg: Config) -> np.ndarray:
        rows = rows.assign(**cluster_features(rows, self.clusters, self.profiles, cfg))
        return self.booster.predict(matrix(rows, self.booster.feature_names))


def adapter_inputs(ranker: Ranker, head: xgb.Booster, rows: pd.DataFrame, city: City, cfg: Config) -> np.ndarray:
    """States x candidates x 8 terms: the ranker's score, the history, the surprises and the head."""
    inputs = rows.join(flow_features(rows, city)).assign(head=head_net(head, city, rows))
    return design(inputs, ranker.score(rows, cfg), FULL)


@dataclass
class Model:
    ranker: Ranker
    head: xgb.Booster
    weights: np.ndarray

    def score(self, rows: pd.DataFrame, city: City, cfg: Config) -> np.ndarray:
        """One score per candidate row; the 8 rows of a state must be adjacent."""
        return (adapter_inputs(self.ranker, self.head, rows, city, cfg) @ self.weights).ravel()


def rank_zones(model: Model, city: City, approach: pd.DataFrame, travel_time: pd.DataFrame, cfg: Config, t: pd.Timestamp) -> pd.DataFrame:
    """The 8 candidates of every zone at time t, best first. `net` and `best_net` are what really happened; no input uses them."""
    states = pd.DataFrame({"origin": city.zones, "t": t, "workday": cfg.is_workday(t.date())})
    rows = build_rows(city.index, states, approach, travel_time, cfg)
    rows = rows.astype({c: "float32" for c in rows.select_dtypes("float64")})    # as in training, or tree splits can flip
    rows = candidate_view(rows, cfg)
    rows = rows.sort_values(["origin", *TIE_BREAK], ignore_index=True)
    rows["score"] = model.score(rows, city.at(t), cfg)
    rows = rows.sort_values(["origin", "score"], ascending=[True, False], kind="stable", ignore_index=True)
    return rows[["origin", "dest", "tau_min", "score", "net", "best_net"]]
