"""Exp 05 · Efficiency · How long does one driver wait for an answer?

Hypothesis: fewer than 5 % of single live requests take longer than 100 ms.
Method:     200 random July states answered one by one from raw events, nothing precomputed except trained models and settled counts;
            the same for 100 whole-city refreshes (66 zones at once). The live answers are checked against the batch scores.
"""
import time
from dataclasses import replace

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import binomtest
from sklearn.ensemble import RandomForestClassifier

from common import B3, B4, FLOW, FULL, JULY, K, NEW, RANKER, SEED, cached, cfg, city, design, flow_features, head, head_net, primary, rows, save, score, weights
from live import ZONES, durations

import flow
from inflight import expected_dropoffs, open_trips
from july import CLUSTER_COLUMNS, matrix, model_rows
from rushhour.aggregate import approach_file, events_file
from rushhour.clusters import cluster_features, fit_clusters, zone_profiles
from rushhour.features import _history, arrival_targets, build_rows, candidate_view, feature_columns


def forest() -> RandomForestClassifier:
    fit, _, _, v1, _ = model_rows()
    return RandomForestClassifier(200, max_features=0.3, min_samples_leaf=50, max_samples=0.25, n_jobs=6, random_state=42).fit(fit[v1].to_numpy("float32"), fit["best_net"])


def clusters():
    p = zone_profiles(pd.read_parquet(events_file(cfg)), ZONES, pd.Timestamp("2024-04-01"), pd.Timestamp("2024-06-01"), cfg.is_workday, 30)
    return fit_clusters(p, [3], 42)[0][3], p


settled, theta, booster, duration = city("july"), weights(rows("calib")), head(), durations()
approach = pd.read_parquet(approach_file(JULY))
travel = pd.read_parquet(NEW / "candidate_travel_time.parquet")
groups, profiles = cached("clusters.joblib", clusters)
trees = cached("forest.joblib", forest).set_params(n_jobs=1)
ranker, b4 = xgb.Booster(model_file=NEW / "ranker.json"), xgb.Booster(model_file=NEW / "b4.json")
con = open_trips(JULY)
clock = time.perf_counter


def open_now(t: pd.Timestamp) -> None:
    """What the trip database holds at t: later pickups and drop-offs are not known yet. Not timed."""
    con.execute(f"""CREATE OR REPLACE TEMP TABLE open_now AS SELECT pu_zone, do_zone, request_datetime,
        CASE WHEN pickup_datetime < '{t}' THEN pickup_datetime ELSE TIMESTAMP '{t}' + INTERVAL 5 HOUR END AS pickup_datetime,
        CASE WHEN dropoff_datetime < '{t}' THEN dropoff_datetime ELSE TIMESTAMP '{t}' + INTERVAL 6 HOUR END AS dropoff_datetime
        FROM trips WHERE request_datetime >= TIMESTAMP '{t}' - INTERVAL 180 MINUTE AND request_datetime < '{t}'""")


def answer(states: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Score the given states (one decision time) with every model; seconds per model and the scored rows."""
    t = states["t"].iloc[0]
    open_now(t)
    t0 = clock()
    base = arrival_targets(settled.index, states, travel, K - 1, 30)
    _history(base, settled.index, JULY.is_workday, 28, 30, 7)
    t1 = clock()
    x = candidate_view(build_rows(settled.index, states, approach, travel, JULY), JULY, K - 1)
    x = x.sort_values(["state_id", "tau_min", "dest"], ignore_index=True)
    columns = feature_columns(x)
    v1 = feature_columns(x, v1=True)
    x = x.astype({c: "float32" for c in x.select_dtypes("float64").columns})
    t2 = clock()
    trees.predict_proba(x[v1].to_numpy("float32"))
    t3 = clock()
    b4.predict(matrix(x, columns))
    t4 = clock()
    for name, values in cluster_features(x, groups, profiles, JULY).items():
        x[name] = values
    x["frozen"] = ranker.predict(matrix(x, columns + CLUSTER_COLUMNS))
    t5 = clock()
    _, cum = expected_dropoffs(con, duration, ZONES, t, t + pd.Timedelta(minutes=30), "open_now")
    t6 = clock()
    at = settled.times.get_loc(t) - 48 * np.arange(28, -1, -1)    # this clock time on the last 28 days and today
    past = np.concatenate([settled.cum[at[:-1]], cum])
    now = replace(settled, times=settled.times[at], workday=settled.workday[at], cum=past)
    flow.DAY = 1    # `now` holds one decision time per day
    x[FLOW] = flow_features(x, now)
    x["head"] = head_net(booster, now, x)
    flow.DAY = 48
    x["score"] = (design(x, x["frozen"], FULL) @ theta).ravel()
    t7 = clock()
    features = t2 - t1
    return {"B0 · history": t1 - t0, B3: features + t3 - t2, B4: features + t4 - t3, RANKER: features + t5 - t4, "Method": features + t5 - t4 + t7 - t5,
            "part: ranker features": features, "part: ranker": t5 - t4, "part: trips under way": t6 - t5, "part: surprises, head, weights": t7 - t6}, x


july = rows("july")
july["batch"] = score(july, theta)
every = july.iloc[::K][["origin", "t"]].reset_index(drop=True)
rng = np.random.default_rng(SEED)
single = [every.iloc[[i]] for i in rng.choice(len(every), 203, replace=False)]
refresh = [every[every["t"] == t] for t in rng.choice(every["t"].unique(), 103, replace=False)]
seconds, same = [], []
for kind, jobs in (("one driver", single), ("whole city", refresh)):
    for i, states in enumerate(jobs):
        states = states.assign(workday=states["t"].dt.date.map(JULY.is_workday).astype(bool)).reset_index(drop=True)
        cost, x = answer(states)
        if i < 3:    # warm-up
            continue
        seconds += [{"request": kind, "job": i, "model": m, "ms": 1000 * s} for m, s in cost.items()]
        both = x.merge(july[["t", "origin", "dest", "batch"]], on=["t", "origin", "dest"], validate="1:1")
        pick = both.groupby("origin")[["score", "batch"]].idxmax()
        same += (pick["score"] == pick["batch"]).tolist()
seconds = pd.DataFrame(seconds)
print(f"same choice as the batch run: {100 * np.mean(same):.2f} % of {len(same):,} answers")


def percentiles(ms: np.ndarray) -> dict:
    draws = np.random.default_rng(SEED).choice(ms, (1000, len(ms)))
    out = {}
    for q in (50, 95):
        low, high = np.quantile(np.percentile(draws, q, axis=1), [0.025, 0.975])
        out |= {f"p{q}": np.percentile(ms, q), f"p{q}_low": low, f"p{q}_high": high}
    return out


save("exp05_latency", pd.DataFrame([{"request": r, "model": m, **percentiles(g["ms"].to_numpy())} for (r, m), g in seconds.groupby(["request", "model"], sort=False)]), 1)
ours = seconds.loc[(seconds["request"] == "one driver") & (seconds["model"] == "Method"), "ms"].to_numpy()
test = binomtest(int((ours > 100).sum()), len(ours), 0.05, alternative="less")
interval = test.proportion_ci(0.95)
two_sided = binomtest(int((ours > 100).sum()), len(ours)).proportion_ci(0.95)
primary("exp05", "share of requests over 100 ms, %", 100 * np.mean(ours > 100), 100 * two_sided.low, 100 * two_sided.high, test.pvalue, interval.high < 0.05)
