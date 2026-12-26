"""Small tree head: the net surprise of a zone in the arrival window, from the surprises known at t."""

from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb

from rushhour.flow import TAUS, City, head_inputs

PARAMS = {"objective": "reg:squarederror", "tree_method": "hist", "eta": 0.08, "max_depth": 5, "min_child_weight": 200,
          "subsample": 0.7, "colsample_bytree": 0.6, "nthread": 4, "seed": 42}
TREES = 150


def fit_head(city: City, start, end) -> xgb.Booster:
    x, y, _ = head_inputs(city)
    m = (city.times >= start) & (city.times < end)
    return xgb.train(PARAMS, xgb.DMatrix(x[:, m].reshape(-1, x.shape[-1]), label=y[:, m].ravel()), TREES)


def head_net(booster: xgb.Booster, city: City, rows: pd.DataFrame) -> np.ndarray:
    """Predicted net surprise (trips) for candidate rows, linear between the trained arrival delays."""
    x, _, scale = head_inputs(city)
    need = np.unique(city.times.get_indexer(rows["t"]))
    pred = np.full(scale.shape, np.nan)
    pred[:, need] = booster.predict(xgb.DMatrix(x[:, need].reshape(-1, x.shape[-1]))).reshape(len(TAUS), len(need), -1) * scale[:, need]
    ti, zi = city.times.get_indexer(rows["t"]), np.searchsorted(city.zones, rows["dest"])
    tau = np.minimum(rows["tau_min"].to_numpy("float64"), TAUS[-1])
    lo = np.minimum((tau // 5).astype(int), len(TAUS) - 2)
    w = tau / 5 - lo
    return pred[lo, ti, zi] * (1 - w) + pred[lo + 1, ti, zi] * w
