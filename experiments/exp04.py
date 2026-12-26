"""Exp 04 · Efficiency · What does training cost?

Hypothesis: fitting the adapter (head + weights) is faster than retraining the ranker with the same inputs.
Method:     each model is fitted 5 times in its own process, 6 threads, from inputs already in memory; wall time and extra peak memory.
            Shared data preparation is left out: trips under way are needed by both the adapter and the retrained ranker.
"""
import json
import pickle
import subprocess
import sys
import threading
import time

import numpy as np
import pandas as pd
import psutil
import xgboost as xgb
from scipy.stats import permutation_test

from common import B3, B4, CACHE, FLOW, HEAD_END, RANKER, SEED, ci, city, fit_head, flow_features, primary, rows, save, weights

from rushhour import head as head_module
from july import CLUSTER_COLUMNS, RandomForestClassifier, matrix, model_rows

REPEATS, THREADS = 5, 6
TREE = {"tree_method": "hist", "max_depth": 6, "min_child_weight": 50, "subsample": 0.8, "colsample_bytree": 0.8, "nthread": THREADS, "seed": 42}
RANK = TREE | {"objective": "rank:ndcg", "eta": 0.1}


def nodes(booster: xgb.Booster) -> int:
    return len(booster.trees_to_dataframe())


def prepare(name: str):
    """The function to time, and a function that describes the fitted model."""
    if name == "Adapter (head + weights)":
        head_module.PARAMS["nthread"] = THREADS
        where, calib = city("june"), rows("calib")
        return lambda: (fit_head(where, "2024-04-01", HEAD_END), weights(calib)), lambda m: {"nodes": nodes(m[0]), "kb": len(m[0].save_raw()) / 1e3}
    fit, _, _, v1, features = model_rows()
    if name == B3:
        x, y = fit[v1].to_numpy("float32"), fit["best_net"].to_numpy()
        del fit
        model = lambda: RandomForestClassifier(200, max_features=0.3, min_samples_leaf=50, max_samples=0.25, n_jobs=THREADS, random_state=42).fit(x, y)
        return model, lambda m: {"nodes": sum(t.tree_.node_count for t in m.estimators_), "kb": len(pickle.dumps(m)) / 1e3}
    describe = lambda m: {"nodes": nodes(m), "kb": len(m.save_raw()) / 1e3}
    if name == B4:
        fit = fit[features + ["best_net"]]
        return lambda: xgb.train(TREE | {"objective": "binary:logistic", "eta": 0.05}, matrix(fit, features, "best_net"), 632), describe
    columns = features + CLUSTER_COLUMNS
    if name != RANKER:
        columns = features + FLOW
        fit = fit.sort_values(["t", "state_id"], ignore_index=True)
        fit[FLOW] = flow_features(fit, city("june"))
    fit = fit.sort_values("state_id", kind="stable")[[*columns, "graded", "state_id"]]
    return lambda: xgb.train(RANK, matrix(fit, columns, "graded", True), 202), describe


def measure(name: str) -> None:
    """Runs in a child process: one line of JSON per repeat."""
    train, describe = prepare(name)
    process = psutil.Process()
    for repeat in range(REPEATS):
        base, peak, done = process.memory_info().rss, [0], threading.Event()

        def watch():
            while not done.wait(0.05):
                peak[0] = max(peak[0], process.memory_info().rss)
        watcher = threading.Thread(target=watch)
        watcher.start()
        start = time.perf_counter()
        model = train()
        seconds = time.perf_counter() - start
        done.set(); watcher.join()
        print(json.dumps({"model": name, "repeat": repeat, "seconds": seconds, "peak_mb": max(0, peak[0] - base) / 1e6, **describe(model)}), flush=True)
        del model


MODELS = [B3, B4, RANKER, "Ranker retrained, same inputs", "Adapter (head + weights)"]
if __name__ == "__main__":
    if len(sys.argv) > 1:
        measure(MODELS[int(sys.argv[1])])
        sys.exit()
    runs = []
    for i, name in enumerate(MODELS):
        path = CACHE / f"train_cost_{i}.jsonl"
        if not path.exists():
            out = subprocess.run([sys.executable, __file__, str(i)], capture_output=True, text=True, encoding="utf-8", check=True).stdout
            path.write_text("\n".join(line for line in out.splitlines() if line.startswith("{")), encoding="utf-8")
        runs += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    runs = pd.DataFrame(runs)
    save("exp04_runs", runs)
    draw = lambda v: np.random.default_rng(SEED).choice(v, (1000, len(v))).mean(1)
    save("exp04_training", pd.DataFrame([{"model": m, "seconds": g["seconds"].mean(), **ci(draw(g["seconds"].to_numpy())), "peak_mb": g["peak_mb"].max(),
                                          "nodes": g["nodes"].iloc[0], "kb": g["kb"].iloc[0]} for m, g in runs.groupby("model", sort=False)]))
    a, b = (runs.loc[runs["model"] == m, "seconds"].to_numpy() for m in (MODELS[4], MODELS[3]))
    p = permutation_test((a, b), lambda x, y: x.mean() - y.mean(), permutation_type="independent", n_resamples=np.inf).pvalue
    ratio = ci(draw(a) / np.random.default_rng(SEED + 1).choice(b, (1000, len(b))).mean(1))
    primary("exp04", "training time, adapter / retrained ranker", a.mean() / b.mean(), ratio["low"], ratio["high"], p, ratio["high"] < 1)
