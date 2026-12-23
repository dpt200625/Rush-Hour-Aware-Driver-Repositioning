"""Exp 02 · Accuracy · Which part of the method creates the gain?

Hypothesis: removing trips under way lowers Hit@1.
Method:     remove one part at a time, refit what depends on it, compare with the full method (June + July).
"""
from dataclasses import replace

import numpy as np
import pandas as pd

from common import FLOW, FULL, HEAD_END, cached, city, compare, days, fit_head, flow_features, head_net, hits, primary, rows, save, score, weights

RECENT = ["req_surprise_30", "req_surprise_60", "drop_surprise_30", "near_req_surprise"]


def without_trips(split: str) -> pd.DataFrame:
    """Rows whose inputs, tree head included, never saw a trip under way."""
    blind = lambda month: (lambda c: replace(c, cum=0 * c.cum))(city(month))
    head = cached("head_no_trips.joblib", lambda: fit_head(blind("june"), "2024-04-01", HEAD_END))

    def build():
        data, where = rows(split), blind(split)
        data[FLOW] = flow_features(data, where)
        data["head"] = head_net(head, where, data)
        return data
    return cached(f"rows_{split}_no_trips.joblib", build)


VARIANTS = {  # name: (rows, terms, keep the ranker)
    "Full method": (rows, FULL, True),
    "− trips under way": (without_trips, [t for t in FULL if t != "inflow_surprise"], True),
    "− tree head": (rows, [t for t in FULL if t != "head"], True),
    "− frozen ranker": (rows, FULL, False),
    "− 28-day history": (rows, [t for t in FULL if t != "dest_hist_net"], True),
    "− recent-count terms": (rows, [t for t in FULL if t not in RECENT], True),
}
hit = {name: [] for name in VARIANTS}
for name, (load, terms, ranker) in VARIANTS.items():
    theta = weights(load("calib"), terms, ranker)
    for month in ("june", "july"):
        data = load(month)
        hit[name].append(hits(data, score(data, theta, terms, ranker)))
day = [days(rows(m)) for m in ("june", "july")]
table = []
for scope, pick in (("june", slice(0, 1)), ("july", slice(1, 2)), ("both", slice(0, 2))):
    h = {n: np.concatenate(v[pick]) for n, v in hit.items()}
    table += [{"scope": scope, "variant": n, "hit": 100 * h[n].mean(), **compare(h[n], h["Full method"], np.concatenate(day[pick]))} for n in h]
table = pd.DataFrame(table)
save("exp02_ablation", table, 4)
g = table[(table["scope"] == "both") & (table["variant"] == "− trips under way")].iloc[0]
primary("exp02", "without trips under way − full, pp", g["diff"], g["low"], g["high"], g["p"], g["high"] < 0)
