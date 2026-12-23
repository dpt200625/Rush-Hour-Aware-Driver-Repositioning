"""Fit the final method on April and May 2024 and check it on July: python -m rushhour.train

The weights are fitted on validation days with a ranker that never saw them; the ranker is then refitted on all
days up to 31 May. Needs the tables of stages 1-6 and of sota/ (see README).
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from rushhour.adapter import K, fit
from rushhour.aggregate import events_file
from rushhour.clusters import CLUSTER_COLUMNS, cluster_features, fit_clusters, zone_profiles
from rushhour.config import Config, july_config, load_config
from rushhour.evaluate import state_metrics
from rushhour.features import V2_COLUMNS, candidate_view, feature_columns, modelling_table_file
from rushhour.flow import City
from rushhour.head import fit_head
from rushhour.model import MODEL_FILE, TIE_BREAK, Model, Ranker, adapter_inputs, matrix

RANKER = {"objective": "rank:ndcg", "eval_metric": "ndcg@3", "tree_method": "hist", "eta": 0.1, "max_depth": 6,
          "min_child_weight": 50, "subsample": 0.8, "colsample_bytree": 0.8, "nthread": 6, "seed": 42}    # Stage 5
TREES, CLUSTERS = 202, 3
HEAD_END = "2024-05-09"    # the head never sees the validation days or the week before them


def read_rows(path, splits: list[str], cfg: Config) -> pd.DataFrame:
    """Candidate rows of the given splits, 8 per state."""
    k = cfg["candidates"]["k_nearest"]
    return candidate_view(pd.read_parquet(path, filters=[("rank", "<=", k), ("split", "in", splits)]), cfg).reset_index(drop=True)


def fit_ranker(rows: pd.DataFrame, columns: list[str], events: pd.DataFrame, cfg: Config) -> Ranker:
    """Learning to rank on the 3 best candidates of each state, with zone clusters from the same days."""
    start, end = rows["t"].min().normalize(), rows["t"].max().normalize() + pd.Timedelta(days=1)
    zones = sorted(rows["origin"].unique())
    profiles = zone_profiles(events, zones, start, end, cfg.is_workday, cfg["time"]["bin_minutes"])
    clusters = fit_clusters(profiles, [CLUSTERS], RANKER["seed"])[0][CLUSTERS]
    order = rows.sort_values(["state_id", "net", *TIE_BREAK], ascending=[True, False, True, True])
    graded = (3 - order.groupby("state_id").cumcount()).clip(lower=0)
    rows = rows.assign(graded=graded, **cluster_features(rows, clusters, profiles, cfg))
    return Ranker(xgb.train(RANKER, matrix(rows, columns + CLUSTER_COLUMNS, "graded", groups=True), TREES), clusters, profiles)


def train(cfg: Config) -> Model:
    events, city = pd.read_parquet(events_file(cfg)), City.load(cfg)
    first = modelling_table_file(cfg)
    final = first.with_name("modelling_table_final.parquet")    # travel times refitted with the validation days

    print("fitting the head and the weights", flush=True)
    head = fit_head(city, cfg.period("train").start.isoformat(), HEAD_END)
    val = read_rows(first, ["val"], cfg).sort_values(["state_id", *TIE_BREAK], ignore_index=True)
    best = val["net"].to_numpy().reshape(-1, K).argmax(1)
    rows = read_rows(first, ["train"], cfg)
    # XGBoost samples columns by position, so the published scores need the column order of Stage 5
    ranker = fit_ranker(rows, feature_columns(rows, v1=True) + V2_COLUMNS, events, cfg)
    weights, _ = fit(adapter_inputs(ranker, head, val, city, cfg), best)

    print("refitting the ranker on all days", flush=True)
    rows = read_rows(final, ["train", "val"], cfg)
    return Model(fit_ranker(rows, feature_columns(rows), events, cfg), head, weights)


def evaluate(model: Model, cfg: Config) -> dict[str, float]:
    """Hit@1 in per cent on the test month of `cfg`."""
    rows = read_rows(modelling_table_file(cfg), ["test", "july"], cfg).sort_values(["state_id", *TIE_BREAK], ignore_index=True)
    end = pd.Timestamp(cfg.period("test").end) + pd.Timedelta(days=1)
    scores = {"28-day history": rows["dest_hist_net"], "ranker": model.ranker.score(rows, cfg), "final method": model.score(rows, City.load(cfg, end=end), cfg)}
    return {name: 100 * state_metrics(rows, np.asarray(s, "float64"))["hit"].mean() for name, s in scores.items()}


def main() -> None:
    cfg = load_config()
    model = train(cfg)
    for name, hit in evaluate(model, july_config(cfg)).items():
        print(f"July Hit@1, {name}: {hit:.2f} %")
    MODEL_FILE.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_FILE)
    print(f"saved {MODEL_FILE.relative_to(MODEL_FILE.parents[1])} ({MODEL_FILE.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
