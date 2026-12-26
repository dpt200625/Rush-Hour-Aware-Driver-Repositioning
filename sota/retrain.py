"""Reference for the frozen route: the P6 ranker settings refitted on train + validation with the flow features added."""
import pandas as pd
import xgboost as xgb

from rushhour import load_config
from rushhour.features import candidate_view, feature_columns
from rushhour.flow import FLOW, City, flow_features

PARAMS = {"objective": "rank:ndcg", "tree_method": "hist", "eta": 0.1, "max_depth": 6, "min_child_weight": 50,
          "subsample": 0.8, "colsample_bytree": 0.8, "nthread": 4, "seed": 42}
cfg = load_config()
P = cfg.data_dir("processed")
rows = candidate_view(pd.read_parquet(P / "modelling_table_final.parquet", filters=[("rank", "<=", 7)]), cfg, 7)
columns = feature_columns(rows) + FLOW
rows = rows.sort_values(["state_id", "net", "tau_min", "dest"], ascending=[True, False, True, True], ignore_index=True)
rows["graded"] = (3 - rows.groupby("state_id").cumcount()).clip(lower=0)
rows[FLOW] = flow_features(rows, City.load(cfg))
# rows are in label order here, so shuffle inside each state: the order must not tell the trees anything
rows = rows.sample(frac=1, random_state=42).sort_values("state_id", kind="stable", ignore_index=True)
fit, june = rows[rows["split"] != "test"], rows[rows["split"] == "test"]
data = xgb.DMatrix(fit[columns].astype("float32"), label=fit["graded"], qid=fit["state_id"], nthread=4)
booster = xgb.train(PARAMS, data, 202)
june = june[["state_id", "dest"]].assign(retrained=booster.predict(xgb.DMatrix(june[columns].astype("float32"))))
june.to_parquet(P / "retrained_test.parquet", index=False)
print(f"fitted on {fit['state_id'].nunique():,} states with {len(columns)} features, scored {len(june) // 8:,} states")
