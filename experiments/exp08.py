"""Exp 08 · Robustness · What if a company only sees its own trips?

Hypothesis: built from Uber trips only, the method still beats a ranker built from Uber trips only.
Method:     rebuild everything from one company's trips (counts, trips under way, labels, ranker, head, weights) with the published
            settings and score July. Labels are that company's own net demand, so Hit@1 is compared within a company, not across.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from common import END, FLOW, FULL, HEAD_END, JULY, K, START, boot, cached, cfg, ci, compare, days, design, fit, fit_head, flow_features, head_net, hits, labels, primary, save
from live import ZONES

from rushhour.flow import City
from rushhour.inflight import expected_dropoffs, fit_durations, open_trips
from july import matrix
from rushhour.aggregate import approach_file, write_zone_events
from rushhour.data import clean_trip_file
from rushhour.features import build_split, candidate_view, feature_columns

RANK = {"objective": "rank:ndcg", "tree_method": "hist", "eta": 0.1, "max_depth": 6, "min_child_weight": 50,
        "subsample": 0.8, "colsample_bytree": 0.8, "nthread": 4, "seed": 42}


def own_trips(company: str, config, start, end, durations=None):
    """Events, trips under way and (first call) the duration model, from one company's trips."""
    con = open_trips(config)
    con.execute(f"CREATE OR REPLACE VIEW trips AS SELECT * FROM read_parquet('{clean_trip_file(config).as_posix()}') WHERE provider = '{company}'")
    durations = durations or fit_durations(con, ZONES, "2024-03-01", HEAD_END)
    with tempfile.TemporaryDirectory() as tmp:
        events = pd.read_parquet(write_zone_events(con, ZONES, Path(tmp) / "events.parquet"))
    return events, expected_dropoffs(con, durations, ZONES, start, end)[1], durations


def candidate_rows(company: str, config, split: str, events: pd.DataFrame) -> pd.DataFrame:
    approach = pd.read_parquet(approach_file(config))
    if company == "Lyft":    # only Uber reports when the driver arrives
        approach = approach.assign(approach_min=np.nan, trips=0)
    travel = pd.read_parquet(config.data_dir("processed") / "candidate_travel_time.parquet")
    out = build_split(config, split, events, approach, travel, ZONES)
    out = out[out["rank"] <= K - 1].assign(split=split)
    out = candidate_view(out.astype({c: "float32" for c in out.select_dtypes("float64").columns}), config, K - 1)
    return out.sort_values(["t", "state_id", "tau_min", "dest"], ignore_index=True)


def ranker(rows: pd.DataFrame, columns: list[str]) -> xgb.Booster:
    order = rows.sort_values(["state_id", "net", "tau_min", "dest"], ascending=[True, False, True, True])
    rows = rows.assign(graded=(3 - order.groupby("state_id").cumcount()).clip(lower=0).reindex(rows.index))
    return xgb.train(RANK, matrix(rows.sort_values(["state_id", "rank"]), columns, "graded", True), 202)


def build(company: str) -> dict:
    events, cum, durations = own_trips(company, cfg, "2024-03-01", "2024-06-01")
    spring = City.load(cfg, end="2024-06-01", events=events, cum=cum)
    train, val = (candidate_rows(company, cfg, s, events) for s in ("train", "val"))
    val["state_id"] += train["state_id"].max() + 1
    events, cum, _ = own_trips(company, JULY, "2024-06-01", END, durations)
    summer = City.load(JULY, end=END, events=events, cum=cum)
    july = candidate_rows(company, JULY, "test", events)
    print(company, "data ready", flush=True)

    columns = feature_columns(train)
    val["frozen"] = ranker(train, columns).predict(matrix(val, columns))    # calibration needs out-of-sample scores
    july["frozen"] = ranker(pd.concat([train, val], ignore_index=True), columns).predict(matrix(july, columns))
    head = fit_head(spring, "2024-04-01", HEAD_END)
    for rows, where in ((val, spring), (july, summer)):
        rows[FLOW] = flow_features(rows, where)
        rows["head"] = head_net(head, where, rows)
    theta = fit(design(val, val["frozen"], FULL), labels(val)[0])[0]
    return {"day": days(july), "history": hits(july, july["dest_hist_net"]), "ranker": hits(july, july["frozen"]),
            "method": hits(july, (design(july, july["frozen"], FULL) @ theta).ravel())}


table = []
for company in sys.argv[1:] or ("Uber", "Lyft"):
    r = cached(f"company_{company}.joblib", lambda: build(company))
    table += [{"company": company, "states": len(r["day"]), "model": m, "hit": 100 * r[m].mean(), **ci(100 * boot(r[m], r["day"]))} for m in ("history", "ranker", "method")]
    g = compare(r["method"], r["ranker"], r["day"])
    table.append({"company": company, "states": len(r["day"]), "model": "method − ranker", "hit": g["diff"], "low": g["low"], "high": g["high"], "p": g["p"]})
    if company == "Uber":
        primary("exp08", "gain with Uber trips only, pp", g["diff"], g["low"], g["high"], g["p"], g["low"] > 0)
if len(sys.argv) == 1:
    save("exp08_company", pd.DataFrame(table), 4)
