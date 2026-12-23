"""Fresh test month. Builds July 2024 next to the original data (<data_root>/july), which is left untouched.

python sota/july.py data       download, clean, aggregate, candidate rows, trips under way
python sota/july.py boosted    refit the frozen ranker and B4, check them against the June scores, score July
python sota/july.py forest     the same for B3
python sota/july.py retrained  the reference ranker retrained with the flow features
"""

from __future__ import annotations

import copy
import sys
from datetime import date

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier

from flow import FLOW, City, flow_features
from inflight import OFFSETS, expected_dropoffs, fit_durations, open_trips
from rushhour import load_config
from rushhour.aggregate import approach_file, events_file, write_zone_approach, write_zone_events
from rushhour.cleaning import drop_rules, waterfall, write_clean_trips
from rushhour.clusters import CLUSTER_COLUMNS, cluster_features, fit_clusters, zone_profiles
from rushhour.config import Config
from rushhour.data import clean_trip_file, connect, register_clean_trips, register_raw_trips
from rushhour.download import fetch
from rushhour.features import build_rows, build_split, candidate_view, feature_columns
from rushhour.labels import EventIndex, decision_states
from rushhour.zones import valid_zone_ids, zone_table

START, END = pd.Timestamp("2024-07-01"), pd.Timestamp("2024-08-01")
SPLIT = "test"
RANKER, B4, B3 = "Ranker · graded label", "B4 · XGBoost", "B3 · random forest"
KEY = ["state_id", "dest"]
BASE = load_config()
OLD = BASE.data_dir("processed")


def july_config() -> Config:
    """The project config with June as warm-up and July as the test month, writing under <data_root>/july."""
    s = copy.deepcopy(BASE.settings)
    s["source"]["months"] = ["2024-06", "2024-07"]
    s["paths"] |= {"interim": "july/interim", "processed": "july/processed"}
    s["period"] = {"warmup": {"start": date(2024, 6, 1), "end": date(2024, 6, 30)},
                   SPLIT: {"start": date(2024, 7, 1), "end": date(2024, 7, 31)},
                   "holidays": [date(2024, 6, 19), date(2024, 7, 4)]}
    s["compute"]["duckdb_memory_limit"] = "2GB"
    return Config(BASE.data_root, s)


JULY = july_config()
NEW = JULY.data_dir("processed")


def study_zones() -> list[int]:
    z = zone_table(BASE)
    return sorted(z.loc[z["in_study"], "zone_id"].tolist())


def build_data() -> None:
    url = JULY.month_urls()["2024-07"]
    path = JULY.data_dir("raw") / url.rsplit("/", 1)[1]
    print(fetch(url, path), path.name, f"{path.stat().st_size / 1e6:.0f} MB")
    zones, valid = study_zones(), valid_zone_ids(BASE)
    con = connect(JULY)
    register_raw_trips(con, JULY)
    con.execute("CREATE VIEW raw_july AS SELECT * FROM raw_trips WHERE source_month = '2024-07'")
    print(waterfall(con, drop_rules(valid), "raw_july").drop(columns="reason").round(3).to_string(index=False))
    write_clean_trips(con, valid, clean_trip_file(JULY))
    register_clean_trips(con, JULY)
    write_zone_events(con, zones, events_file(JULY))
    write_zone_approach(con, JULY, zones, valid, approach_file(JULY))
    con.close()

    events, approach = pd.read_parquet(events_file(JULY)), pd.read_parquet(approach_file(JULY))
    travel_time = pd.read_parquet(OLD / "candidate_travel_time_final.parquet")
    travel_time.to_parquet(NEW / "candidate_travel_time.parquet", index=False)
    rows = build_split(JULY, SPLIT, events, approach, travel_time, zones)
    rows = rows.assign(split="july").astype({c: "float32" for c in rows.select_dtypes("float64").columns})
    t = pd.Timestamp("2024-07-10 17:30")
    index = EventIndex(events[events["minute"] < t], zones, pd.Timestamp("2024-06-01"), END)
    known = approach[approach["bin_start"] + pd.Timedelta(minutes=30) <= t]
    past = build_rows(index, decision_states(index, t, t + pd.Timedelta(minutes=30), 30, JULY.is_workday), known, travel_time, JULY)
    now = rows[rows["t"] == t]
    inputs = feature_columns(past)
    same = len(now) == len(past) and np.allclose(now[inputs].to_numpy("float64"), past[inputs].astype("float32").to_numpy("float64"), equal_nan=True)
    assert same, "features at t change when the future is removed"
    rows.to_parquet(NEW / "modelling_table.parquet", index=False)

    durations = fit_durations(open_trips(BASE), zones, "2024-03-01", "2024-05-09")
    grid, cum = expected_dropoffs(open_trips(JULY), durations, zones, "2024-06-01", END)
    np.savez_compressed(NEW / "inflight.npz", times=grid.to_numpy(), zones=zones, offsets=OFFSETS, cum=cum.astype("float32"))
    print(f"July: {rows['state_id'].nunique():,} states, {rows['t'].min()} to {rows['t'].max()}")


def model_rows() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    """Fit rows (April, May), June and July candidate rows with the cluster features of Stage 6."""
    table = candidate_view(pd.read_parquet(OLD / "modelling_table_final.parquet", filters=[("rank", "<=", 7)]), BASE, 7)
    july = candidate_view(pd.read_parquet(NEW / "modelling_table.parquet", filters=[("rank", "<=", 7)]), BASE, 7)
    v1, features = feature_columns(table, v1=True), feature_columns(table)
    fit, june = (table[m].reset_index(drop=True) for m in (table["split"] != "test", table["split"] == "test"))
    zones = study_zones()
    profiles = zone_profiles(pd.read_parquet(events_file(BASE)), zones, pd.Timestamp("2024-04-01"), pd.Timestamp("2024-06-01"), BASE.is_workday, 30)
    clusters = fit_clusters(profiles, [3], 42)[0][3]
    for rows, cfg in ((fit, BASE), (june, BASE), (july, JULY)):
        for name, values in cluster_features(rows, clusters, profiles, cfg).items():
            rows[name] = values
    ordered = fit.sort_values(["state_id", "net", "tau_min", "dest"], ascending=[True, False, True, True])
    fit["graded"] = (3 - ordered.groupby("state_id").cumcount()).clip(lower=0).reindex(fit.index)
    return fit, june, july, v1, features


def matrix(rows: pd.DataFrame, columns: list[str], label: str | None = None, groups: bool = False) -> xgb.DMatrix:
    x = rows[columns]
    x = x.astype({c: "float32" for c in columns if x[c].dtype == bool})
    return xgb.DMatrix(x, label=None if label is None else rows[label], enable_categorical=True, qid=rows["state_id"] if groups else None, nthread=6)


def check_june(name: str, june: pd.DataFrame, score: np.ndarray) -> None:
    """The refitted model must be the published one: same June scores, so the same picks."""
    saved = june[KEY].merge(pd.read_parquet(OLD / "scores_test.parquet", columns=[*KEY, name]), on=KEY, how="left")[name].to_numpy()
    picks = [pd.Series(s).groupby(june["state_id"].to_numpy()).idxmax() for s in (saved, score)]
    same = 100 * np.mean(picks[0].to_numpy() == picks[1].to_numpy())
    print(f"{name}: largest June score difference {np.abs(saved - score).max():.1e}, same pick in {same:.2f} % of states", flush=True)
    assert same > 99, f"{name} was not reproduced"


def score_boosted() -> None:
    fit, june, july, _, features = model_rows()
    params = {"objective": "binary:logistic", "tree_method": "hist", "eta": 0.05, "max_depth": 6, "min_child_weight": 50,
              "subsample": 0.8, "colsample_bytree": 0.8, "nthread": 6, "seed": 42}
    rank = params | {"objective": "rank:ndcg", "eval_metric": "ndcg@3", "eta": 0.1}
    out = july[KEY].copy()
    for name, p, trees, columns, label, groups in [(RANKER, rank, 202, features + CLUSTER_COLUMNS, "graded", True), (B4, params, 632, features, "best_net", False)]:
        booster = xgb.train(p, matrix(fit, columns, label, groups), trees)
        check_june(name, june, booster.predict(matrix(june, columns)))
        out[name] = booster.predict(matrix(july, columns))
        booster.save_model(NEW / f"{'ranker' if groups else 'b4'}.json")
    out.to_parquet(NEW / "scores_boosted.parquet", index=False)


def score_forest() -> None:
    fit, june, july, v1, _ = model_rows()
    model = RandomForestClassifier(n_estimators=200, max_features=0.3, min_samples_leaf=50, max_samples=0.25, n_jobs=6, random_state=42)
    model.fit(fit[v1].to_numpy("float32"), fit["best_net"])
    check_june(B3, june, model.predict_proba(june[v1].to_numpy("float32"))[:, 1])
    july[KEY].assign(**{B3: model.predict_proba(july[v1].to_numpy("float32"))[:, 1]}).to_parquet(NEW / "scores_forest.parquet", index=False)


def score_retrained() -> None:
    """Same settings as retrain.py."""
    fit = candidate_view(pd.read_parquet(OLD / "modelling_table_final.parquet", filters=[("rank", "<=", 7), ("t", "<", pd.Timestamp("2024-06-01"))]), BASE, 7)
    columns = feature_columns(fit) + FLOW
    fit = fit.sort_values(["state_id", "net", "tau_min", "dest"], ascending=[True, False, True, True], ignore_index=True)
    fit["graded"] = (3 - fit.groupby("state_id").cumcount()).clip(lower=0)
    fit[FLOW] = flow_features(fit, City.load(BASE))
    fit = fit.sample(frac=1, random_state=42).sort_values("state_id", kind="stable", ignore_index=True)
    params = {"objective": "rank:ndcg", "tree_method": "hist", "eta": 0.1, "max_depth": 6, "min_child_weight": 50,
              "subsample": 0.8, "colsample_bytree": 0.8, "nthread": 4, "seed": 42}
    booster = xgb.train(params, matrix(fit, columns, "graded", True), 202)
    july = candidate_view(pd.read_parquet(NEW / "modelling_table.parquet", filters=[("rank", "<=", 7)]), BASE, 7)
    july[FLOW] = flow_features(july, City.load(JULY, end=END))
    july[KEY].assign(retrained=booster.predict(matrix(july, columns))).to_parquet(NEW / "scores_retrained.parquet", index=False)


if __name__ == "__main__":
    {"data": build_data, "boosted": score_boosted, "forest": score_forest, "retrained": score_retrained}[sys.argv[1]]()
