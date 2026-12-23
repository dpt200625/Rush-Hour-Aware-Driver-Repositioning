"""T7: a small tree head for the net surprise (zone x time grid), used as one more adapter term; and the perfect-ETA bound."""
import numpy as np, pandas as pd, xgboost as xgb
from rushhour import load_config
from rushhour.adapter import K, TERMS, design, fit
from rushhour.aggregate import events_file
from rushhour.data import connect, register_clean_trips
from rushhour.flow import DAY, same_type_mean
from rushhour.inflight import MAX_AGE
from rushhour.labels import EventIndex
cfg = load_config(); P = cfg.data_dir("processed"); f = np.load(P / "inflight.npz"); times = pd.DatetimeIndex(f["times"]); zones = f["zones"]; keep = times < "2024-06-01"; times = times[keep]; cum = f["cum"][keep].astype("float64")
work = np.array([cfg.is_workday(t.date()) for t in times]); ix = EventIndex(pd.read_parquet(events_file(cfg)), zones.tolist(), times[0], times[-1] + pd.Timedelta(minutes=30)); at = ix.offset(times)
def cnt(k, a, b): c = ix.cum[k]; n = c.shape[1] - 1; return (c[:, np.clip(at + b, 0, n)] - c[:, np.clip(at + a, 0, n)]).T.astype("float64")
def pair(x): m = same_type_mean(x, work); return x - m, m
R = {(a, b): pair(cnt("requests", a, b))[0] for a, b in [(-10, 0), (-20, -10), (-30, -20), (-60, -30), (-120, -60), (-240, -120)]}
D = {(a, b): pair(cnt("dropoffs", a, b))[0] for a, b in [(-10, 0), (-30, -10), (-60, -30), (-120, -60)]}
near = np.zeros((66, 66)); tt = pd.read_parquet(P / "candidate_travel_time.parquet"); q = tt[tt["rank"].between(1, 5)].drop_duplicates(["origin", "rank"]); near[np.searchsorted(zones, q["origin"]), np.searchsorted(zones, q["dest"])] = .2
hour = np.asarray(times.hour + times.minute / 60); parts = []
for tau in (0, 5, 10, 15, 20):
    r, hr = pair(cnt("requests", tau, tau + 30)); d, hd = pair(cnt("dropoffs", tau, tau + 30)); infl = pair(cum[:, :, (tau + 30) // 5] - cum[:, :, tau // 5])[0]; s = np.sqrt(hr + hd + 1)
    c = {f"r{a}": x / s for (a, _), x in R.items()} | {f"d{a}": x / s for (a, _), x in D.items()} | {"in": infl / s, "near_r": (R[-10, 0] + R[-20, -10] + R[-30, -20]) @ near.T / s, "near_in": infl @ near.T / s, "near_d": D[-30, -10] @ near.T / s}
    c |= {"city_r": np.repeat((sum(R[k] for k in list(R)[:3])).sum(1)[:, None], 66, 1) / 50, "city_in": np.repeat(infl.sum(1)[:, None], 66, 1) / 50, "vol": s, "bal": (hr - hd) / s, "tau": np.full_like(s, tau), "hour": np.repeat(hour[:, None], 66, 1), "work": np.repeat(work[:, None] * 1., 66, 1)}
    parts.append((np.stack(list(c.values()), -1).astype("float32"), ((r - d) / s).astype("float32"), s))
X = np.stack([p[0] for p in parts]); Y = np.stack([p[1] for p in parts]); S = np.stack([p[2] for p in parts])
tr = (times >= "2024-04-01") & (times < "2024-05-09"); flat = X[:, tr].reshape(-1, X.shape[-1]); y = Y[:, tr].ravel()
b = xgb.train({"objective": "reg:squarederror", "tree_method": "hist", "eta": .08, "max_depth": 5, "min_child_weight": 200, "subsample": .7, "colsample_bytree": .6, "nthread": 4, "seed": 42}, xgb.DMatrix(flat, label=y), 150)
pred = b.predict(xgb.DMatrix(X.reshape(-1, X.shape[-1]))).reshape(Y.shape); 
for n, m in [("holdout", (times >= "2024-05-09") & (times < "2024-05-16")), ("val", (times >= "2024-05-16") & (times < "2024-05-31 23:00"))]: print(f"head R2 {n} {1 - ((Y - pred)[:, m] ** 2).sum() / (Y[:, m] ** 2).sum():.3f}")
pred = pred * S; np.savez_compressed(P / "head_dev.npz", pred=pred.astype("float32"))
con = connect(cfg); con.execute("SET memory_limit='1GB'; SET threads=4"); register_clean_trips(con, cfg); zl = ",".join(map(str, zones))
g = con.sql(f"""WITH a AS (SELECT do_zone dz, dropoff_datetime e, unnest(generate_series(time_bucket(INTERVAL 30 MINUTE, request_datetime) + INTERVAL 30 MINUTE, least(dropoff_datetime, request_datetime + INTERVAL {MAX_AGE} MINUTE), INTERVAL 30 MINUTE)) t
 FROM trips WHERE do_zone IN ({zl}) AND request_datetime >= '2024-05-08 20:00' AND request_datetime < '2024-06-01') SELECT t, dz, date_diff('minute', t, e) m, count(*) n FROM a WHERE t >= '2024-05-09' AND t < '2024-06-01' AND m < 90 GROUP BY ALL""").df()
grid = np.zeros((len(times), 66, 91)); grid[times.get_indexer(g["t"]), np.searchsorted(zones, g["dz"]), g["m"].to_numpy() + 1] = g["n"]; grid = grid.cumsum(2)
v = pd.read_parquet(P / "modelling_table.parquet", columns=["split", "state_id", "t", "dest", "rank", "tau_min", "raw", "net", "dest_hist_req", "dest_hist_net"], filters=[("rank", "<=", 7), ("t", ">=", pd.Timestamp("2024-05-09"))])
for h in ["flow_dev", "dev_base", "dev_teacher2"]: v = v.merge(pd.read_parquet(P / f"{h}.parquet"), on=["state_id", "dest"], validate="1:1")
v = v.merge(pd.read_parquet(P / "scores_val_p5.parquet", columns=["state_id", "dest", "Ranker · graded label"]), on=["state_id", "dest"], how="left").sort_values(["t", "state_id", "tau_min", "dest"], ignore_index=True)
ti, zi, tau = times.get_indexer(v["t"]), np.searchsorted(zones, v["dest"]), np.minimum(v["tau_min"].to_numpy(), 20); lo = np.minimum(tau // 5, 3); w = tau / 5 - lo
v["head"] = pred[lo, ti, zi] * (1 - w) + pred[lo + 1, ti, zi] * w
o = v["tau_min"].to_numpy(); v["perfect_eta"] = grid[ti, zi, np.minimum(o + 30, 90)] - grid[ti, zi, np.minimum(o, 90)] - v["inflow"]
v["s"] = v["Ranker · graded label"].fillna(v["base"]); H, V = v[v["split"] == "train"].reset_index(drop=True), v[v["split"] == "val"].reset_index(drop=True); yh, yv = (d["net"].to_numpy().reshape(-1, K).argmax(1) for d in (H, V))
def run(name, terms, s="s", zero=False):
    a, c = (d[s] * (0 if zero else 1) for d in (H, V)); th, _ = fit(design(H, a, terms), yh); print(f"{name:48s} val {100 * np.mean((design(V, c, terms) @ th).argmax(1) == yv):.2f}", th.round(2))
run("frozen + 6 terms", TERMS); run("frozen + head only", ["dest_hist_net", "head"]); run("frozen + 6 terms + head", TERMS + ["head"]); run("B0 + head only, no ranker", ["dest_hist_net", "head"], zero=True)
run("retrained + flow gaps + head", TERMS + ["head"], "teacher2"); run("bound: perfect ETA for trips under way", TERMS + ["head", "perfect_eta"])
