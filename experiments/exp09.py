"""Exp 09 · Scalability · How much training data does each model need?

Hypothesis: the light method (no ranker) fitted on 7 days beats the ranker fitted on 61 days.
Method:     fit on the last 7, 14, 28 or 61 days before June, score July. The light method uses the last quarter of the days for its
            8 weights and the rest for its tree head. The 28-day history needs trip records only, not training.
"""
import numpy as np
import pandas as pd
import xgboost as xgb

from common import FLOW, FULL, boot, cached, ci, city, compare, days, design, fit, fit_head, flow_features, head_net, hits, labels, primary, rows, save
from live import ranker_inputs

from july import CLUSTER_COLUMNS, matrix, model_rows

RANK = {"objective": "rank:ndcg", "tree_method": "hist", "eta": 0.1, "max_depth": 6, "min_child_weight": 50,
        "subsample": 0.8, "colsample_bytree": 0.8, "nthread": 6, "seed": 42}
FIT_END, SIZES = pd.Timestamp("2024-06-01"), (7, 14, 28, 61)


def build() -> dict:
    spring, summer, july, inputs = city("june"), city("july"), rows("july"), ranker_inputs()
    table, _, _, _, features = model_rows()
    table = table.sort_values(["t", "state_id", "tau_min", "dest"], ignore_index=True)
    table[FLOW] = flow_features(table, spring)
    inputs[FLOW] = july[FLOW]
    out = {}
    for n in SIZES:
        start = FIT_END - pd.Timedelta(days=n)
        part = table[table["t"] >= start]
        # random row order inside a state, as in retrain.py: the order must not tell the trees anything
        mixed = part.sample(frac=1, random_state=42).sort_values("state_id", kind="stable")
        for name, columns in (("Ranker", features + CLUSTER_COLUMNS), ("Ranker + flow inputs", features + FLOW)):
            booster = xgb.train(RANK, matrix(mixed, columns, "graded", True), 202)
            out[name, n] = hits(july, booster.predict(matrix(inputs, columns)))
        split = FIT_END - pd.Timedelta(days=max(2, n // 4))
        head = fit_head(spring, start, split)
        calib = part[part["t"] >= split].reset_index(drop=True)
        calib["head"], july["head"] = head_net(head, spring, calib), head_net(head, summer, july)
        theta = fit(design(calib, np.zeros(len(calib)), FULL), labels(calib)[0])[0]
        out["Light method", n] = hits(july, (design(july, np.zeros(len(july)), FULL) @ theta).ravel())
        print(n, {m: round(100 * h.mean(), 2) for (m, k), h in out.items() if k == n}, flush=True)
    return out


hit = cached("learning_curve.joblib", build)
july = rows("july")
day, full = days(july), hits(july, july["frozen"])
save("exp09_learning_curve", pd.DataFrame([{"model": m, "train_days": n, "hit": 100 * h.mean(), **{f"ci_{k}": v for k, v in ci(100 * boot(h, day)).items()},
                                            **compare(h, full, day)} for (m, n), h in hit.items()]), 4)
g = compare(hit["Light method", 7], full, day)
primary("exp09", "light method on 7 days − ranker on 61 days, pp", g["diff"], g["low"], g["high"], g["p"], g["low"] > 0)
