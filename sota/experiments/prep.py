"""Shared development data: candidate rows with the 46 base features and the flow features, in label order."""
import numpy as np, pandas as pd
from rushhour import load_config
from rushhour.features import candidate_view, feature_columns
from rushhour.flow import FLOW

def load(cfg):
    P = cfg.data_dir("processed")
    v = candidate_view(pd.read_parquet(P / "modelling_table.parquet", filters=[("rank", "<=", 7)]), cfg, 7)
    base = feature_columns(v)
    v = v.merge(pd.read_parquet(P / "flow_dev.parquet"), on=["state_id", "dest"], validate="1:1")
    old = pd.read_parquet(P / "scores_val_p5.parquet", columns=["state_id", "dest", "Ranker · graded label", "B4 · XGBoost"])
    v = v.merge(old, on=["state_id", "dest"], how="left").sort_values(["state_id", "tau_min", "dest"], ignore_index=True)
    v["graded"] = (3 - v.sort_values(["state_id", "net", "tau_min", "dest"], ascending=[True, False, True, True]).groupby("state_id").cumcount()).clip(lower=0)
    v["part"] = np.where(v["split"] == "val", "val", np.where(v["t"] >= "2024-05-09", "holdout", "fit"))
    return v, base

def hit(net, score): return 100 * np.mean(np.asarray(score).reshape(-1, 8).argmax(1) == np.asarray(net).reshape(-1, 8).argmax(1))
RANK = {"objective": "rank:ndcg", "tree_method": "hist", "eta": 0.1, "max_depth": 6, "min_child_weight": 50, "subsample": 0.8, "colsample_bytree": 0.8, "nthread": 4, "seed": 42}
