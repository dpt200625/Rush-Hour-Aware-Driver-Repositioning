"""T6: retrained ranker that also sees within-state gaps of the flow balance (upper reference for the frozen route)."""
import xgboost as xgb, pandas as pd
from rushhour.flow import FLOW
from prep import RANK, hit, load
from rushhour import load_config
cfg = load_config(); P = cfg.data_dir("processed"); v, base = load(cfg)
v["full_net"] = v["flow_net"] + .15 * v["req_surprise_30"] + .15 * v["req_surprise_60"]
for c in ["flow_net", "full_net", "inflow_surprise"]:
    g = v.groupby("state_id")[c]; v[c + "_gap"] = v[c] - g.transform("max"); v[c + "_rank"] = g.rank(ascending=False)
cols = base + FLOW + [c + k for c in ["flow_net", "full_net", "inflow_surprise"] for k in ["_gap", "_rank"]]; f = v["part"] == "fit"; e = ~f
b = xgb.train(RANK | {"nthread": 3}, xgb.DMatrix(v.loc[f, cols].astype("float32"), label=v.loc[f, "graded"], qid=v.loc[f, "state_id"]), 200)
v["teacher2"] = b.predict(xgb.DMatrix(v[cols].astype("float32")))
for p in ["holdout", "val"]: m = v["part"] == p; print("retrained + flow gaps", p, round(hit(v.loc[m, "net"], v.loc[m, "teacher2"]), 2))
v[["state_id", "dest", "teacher2"]].to_parquet(P / "dev_teacher2.parquet", index=False)
