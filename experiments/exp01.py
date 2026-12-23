"""Exp 01 · Accuracy · Is the method better than every other model, in both test months?

Hypothesis: Hit@1 of the method is above the frozen ranker (June + July).
Method:     Hit@1, NDCG@3 and regret of 8 models on 190,483 states; paired tests over 61 days.
"""
import numpy as np
import pandas as pd

from common import B3, B4, boot, ci, compare, days, hits, labels, primary, regret, rows, save, score, weights
from rushhour.evaluate import state_metrics

theta = weights(rows("calib"))
hit, day, table = {}, {}, []
for month in ("june", "july"):
    data = rows(month)
    data["best_net"] = (np.arange(8) == labels(data)[0][:, None]).ravel()
    models = {"B0 · history": data["dest_hist_net"], "Flow balance, 0 parameters": data["flow_net"], B3: data[B3], B4: data[B4],
              "Ranker (frozen)": data["frozen"], "Method without the ranker": score(data, weights(rows("calib"), ranker=False), ranker=False),
              "Ranker retrained, same inputs": data["retrained"], "Method": score(data, theta)}
    hit[month], day[month] = {m: hits(data, s) for m, s in models.items()}, days(data)
    for name, s in models.items():
        h = 100 * hit[month][name]
        table.append({"month": month, "model": name, "hit": h.mean(), **ci(boot(h, day[month])),
                      "ndcg": state_metrics(data, s)["ndcg"].mean(), "regret": regret(data, s).mean()})
save("exp01_models", pd.DataFrame(table))

both = {m: np.concatenate([hit["june"][m], hit["july"][m]]) for m in hit["june"]}
all_days = np.concatenate([day["june"], day["july"]])
gaps = []
for scope, h, d in (("june", hit["june"], day["june"]), ("july", hit["july"], day["july"]), ("both", both, all_days)):
    gaps += [{"scope": scope, "method_minus": m, **compare(h["Method"], h[m], d)} for m in h if m != "Method"]
save("exp01_gaps", pd.DataFrame(gaps), 4)

g = compare(both["Method"], both["Ranker (frozen)"], all_days)
primary("exp01", "method − ranker, pp", g["diff"], g["low"], g["high"], g["p"], g["low"] > 0)
