"""Score the method: `python sota/run.py val` (development), `test` (June) or `july` (fresh month). See PROTOCOL.md."""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from rushhour import load_config
from rushhour.adapter import FULL, K, TERMS, design, fit, run_online
from rushhour.config import PROJECT_ROOT
from rushhour.evaluate import day_bootstrap, state_metrics
from rushhour.flow import FLOW, City, flow_features
from rushhour.head import fit_head, head_net

FORGET = 0.98
NO_TRIPS = [c for c in TERMS if c != "inflow_surprise"]
RANKER = "Ranker · graded label"
BASELINES = ["B3 · random forest", "B4 · XGBoost"]
KEY = ["state_id", "dest"]
cfg = load_config()
P = cfg.data_dir("processed")


def candidates(table: Path, start: str, end: str, scores: pd.DataFrame) -> pd.DataFrame:
    """Candidate rows in time order, label order inside a state (first maximum = the label), with frozen scores."""
    cols = ["state_id", "t", "segment", "origin", "dest", "tau_min", "net", "dest_hist_req", "dest_hist_net"]
    rows = pd.read_parquet(table, columns=cols + ["rank"], filters=[("rank", "<=", 7), ("t", ">=", pd.Timestamp(start)), ("t", "<", pd.Timestamp(end))])
    rows = rows.merge(scores, on=KEY, validate="1:1")
    return rows.sort_values(["t", "state_id", "tau_min", "dest"], ignore_index=True)


def labels(rows: pd.DataFrame):
    """Index of the best candidate, decision time, and the time at which the last arrival window has closed."""
    t = rows["t"].to_numpy()[::K]
    wait = rows["tau_min"].to_numpy().reshape(-1, K).max(1) + 30
    return rows["net"].to_numpy().reshape(-1, K).argmax(1), t, t + wait.astype("timedelta64[m]")


def main(split: str) -> None:
    val_scores = pd.read_parquet(P / "scores_val_p5.parquet", columns=[*KEY, RANKER]).rename(columns={RANKER: "frozen"})
    old = P / "modelling_table.parquet"
    city = city_rows = City.load(cfg)
    if split == "val":
        calib = candidates(old, "2024-05-09", "2024-05-16", pd.read_parquet(P / "dev_base.parquet").rename(columns={"base": "frozen"}))
        rows = candidates(old, "2024-05-16", "2024-06-01", val_scores)
    else:
        calib = candidates(old, "2024-05-16", "2024-06-01", val_scores)
    if split == "test":
        scores = pd.read_parquet(P / "scores_test.parquet", columns=[*KEY, *BASELINES, RANKER]).rename(columns={RANKER: "frozen"})
        rows = candidates(P / "modelling_table_final.parquet", "2024-06-01", "2024-07-01", scores)
    if split == "july":
        from july import END, JULY, NEW
        scores = pd.read_parquet(NEW / "scores_boosted.parquet").merge(pd.read_parquet(NEW / "scores_forest.parquet"), on=KEY, validate="1:1")
        rows = candidates(NEW / "modelling_table.parquet", "2024-07-01", "2024-08-01", scores.rename(columns={RANKER: "frozen"}))
        city_rows = City.load(JULY, end=END)

    head = fit_head(city, "2024-04-01", "2024-05-09")
    for part, where in ((calib, city), (rows, city_rows)):
        start = time.perf_counter()
        part[FLOW] = flow_features(part, where)
        part["head"] = head_net(head, where, part)
        input_ms = (time.perf_counter() - start) / (len(part) / K) * 1e6
    y_calib, (y, t, ready) = labels(calib)[0], labels(rows)

    def static(terms, base="frozen"):
        zero = 0 if base == "none" else 1
        theta, hess = fit(design(calib, calib["frozen"] * zero, terms), y_calib)
        return design(rows, rows["frozen"] * zero, terms), theta, hess

    x, theta, hess = static(FULL)
    start = time.perf_counter()
    online, path = run_online(x, y, t, ready, theta, hess, FORGET)
    adapter_ms = (time.perf_counter() - start) / len(y) * 1e6
    x_no, theta_no, hess_no = static(NO_TRIPS)
    x_b0, theta_b0, _ = static(FULL, "none")
    scores = {"B0 · history": rows["dest_hist_net"], "Published ranker (frozen)": rows["frozen"],
              "Flow balance, 0 parameters": rows["flow_net"],
              "Adapter without trips under way": run_online(x_no, y, t, ready, theta_no, hess_no, FORGET)[0].ravel(),
              "Method without the ranker": (x_b0 @ theta_b0).ravel(),
              "Method, static theta": (x @ theta).ravel(), "Method, online theta": online.ravel()}
    if split != "val":
        scores = {name: rows[name] for name in BASELINES} | scores
    extra = NEW / "scores_retrained.parquet" if split == "july" else P / f"retrained_{split}.parquet"
    if extra.exists():
        scores["Ranker retrained with flow features"] = rows[KEY].merge(pd.read_parquet(extra), on=KEY, how="left")["retrained"]

    rows["best_net"] = (np.arange(K) == y[:, None]).ravel()
    metrics = {name: state_metrics(rows, np.asarray(s, "float64")) for name, s in scores.items()}
    boot = day_bootstrap(metrics, "hit", 1000, 42) * 100

    def gap(a: str, b: str) -> dict:
        d = boot[a] - boot[b]
        return {"difference": f"{a} − {b}", "pp": 100 * (metrics[a]["hit"].mean() - metrics[b]["hit"].mean()), "low": d.quantile(0.025), "high": d.quantile(0.975)}

    frozen, method = "Published ranker (frozen)", "Method, online theta"
    table = pd.DataFrame([{"model": n, "Hit@1 %": 100 * m["hit"].mean(), "NDCG@3": m["ndcg"].mean(), "regret": m["regret"].mean(),
                           **{k: v for k, v in gap(n, frozen).items() if k != "difference"}} for n, m in metrics.items()])
    tests = pd.DataFrame([gap(method, frozen), gap(method, "Method, static theta"), gap(method, "Adapter without trips under way")])
    segments = pd.DataFrame({n: 100 * metrics[n].groupby("segment")["hit"].mean() for n in ["B0 · history", frozen, method]})
    segments["gain"] = segments[method] - segments[frozen]
    weights = pd.DataFrame({"term": ["frozen score", *FULL], "start": theta, "low": path.min(0), "high": path.max(0), "end": path[-1]})
    out = PROJECT_ROOT / "sota" / "tables"
    for name, df in {"results": table, "tests": tests, "segments": segments.reset_index(), "theta": weights}.items():
        df.round(3).to_csv(out / f"{split}_{name}.csv", index=False)
        print(f"\n{name}\n{df.round(2).to_string(index=False)}")
    print(f"\n{len(y):,} states | flow features and head {input_ms:.1f} ms, adapter {adapter_ms:.1f} ms per 1k states")


if __name__ == "__main__":
    main(sys.argv[1])
