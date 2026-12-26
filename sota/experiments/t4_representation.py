"""T4: can a learned representation of the whole city's state add to the adapter? And an information ladder (oracles)."""
import numpy as np, pandas as pd
from rushhour import load_config
from rushhour.adapter import K, TERMS, design, fit
from rushhour.aggregate import events_file
from rushhour.flow import DAY, same_type_mean
from rushhour.labels import EventIndex
cfg = load_config(); P = cfg.data_dir("processed")
f = np.load(P / "inflight.npz"); times = pd.DatetimeIndex(f["times"]); zones = f["zones"]; cum = f["cum"].astype("float64")
keep = times < "2024-06-01"; times, cum = times[keep], cum[keep]          # June stays closed
work = np.array([cfg.is_workday(t.date()) for t in times]); ix = EventIndex(pd.read_parquet(events_file(cfg)), zones.tolist(), times[0], times[-1] + pd.Timedelta(minutes=30)); at = ix.offset(times)
def cnt(kind, a, b):  # counts in [t+a, t+b)
    c = ix.cum[kind]; n = c.shape[1] - 1; return (c[:, np.clip(at + b, 0, n)] - c[:, np.clip(at + a, 0, n)]).T.astype("float64")
sur = lambda x: x - same_type_mean(x, work)
now = [sur(cnt("requests", -30, 0)), sur(cnt("requests", -60, -30)), sur(cnt("dropoffs", -30, 0)), sur(cum[:, :, 8] - cum[:, :, 2])]
X = np.concatenate(now, 1); Y = sur(cnt("requests", 10, 40) - cnt("dropoffs", 10, 40))      # zone net surprise, window at tau = 10
sx = np.nanstd(X[28 * DAY:], 0) + 1e-6; X = X / sx; sy = np.nanstd(Y[28 * DAY:], 0) + 1e-6; Y = Y / sy
tr = (times >= "2024-04-01") & (times < "2024-05-09"); ho = (times >= "2024-05-09") & (times < "2024-05-16"); va = times >= "2024-05-16"; va[-2:] = False
own = np.zeros_like(Y)                                                    # each zone from its own 4 surprises
for z in range(66):
    q = X[:, z::66]; own[:, z] = q @ np.linalg.solve(q[tr].T @ q[tr] + 10 * np.eye(4), q[tr].T @ Y[tr, z])
r2 = lambda p, m: 1 - ((Y[m] - p[m]) ** 2).sum() / (Y[m] ** 2).sum()
print(f"own-zone model, 4 inputs            R2 holdout {r2(own, ho):.3f}  val {r2(own, va):.3f}")
R = Y - own; pred = {}
for lam in (300, 3000, 30000):
    B = np.linalg.solve(X[tr].T @ X[tr] + lam * np.eye(X.shape[1]), X[tr].T @ R[tr]); U, S, Vt = np.linalg.svd(X[tr] @ B, full_matrices=False)
    for r in (1, 2, 4, 8, 66):
        p = own + X @ B @ Vt[:r].T @ Vt[:r]; pred[lam, r] = p; print(f"  + city representation, ridge {lam:>5}, rank {r:<2}  R2 holdout {r2(p, ho):.3f}  val {r2(p, va):.3f}")
best = max(pred, key=lambda q: r2(pred[q], ho)); city = (pred[best] - own) * sy; print("chosen on holdout:", best)

v = pd.read_parquet(P / "modelling_table.parquet", columns=["split", "state_id", "t", "dest", "rank", "tau_min", "raw", "net", "dest_hist_req", "dest_hist_net"], filters=[("rank", "<=", 7), ("t", ">=", pd.Timestamp("2024-05-09"))])
for g in ["flow_dev", "dev_base"]: v = v.merge(pd.read_parquet(P / f"{g}.parquet"), on=["state_id", "dest"], validate="1:1")
v = v.merge(pd.read_parquet(P / "scores_val_p5.parquet", columns=["state_id", "dest", "Ranker · graded label"]), on=["state_id", "dest"], how="left").sort_values(["t", "state_id", "tau_min", "dest"], ignore_index=True)
v["city_code"] = city[times.get_indexer(v["t"]), np.searchsorted(zones, v["dest"])]
v["req_oracle"] = v["raw"] - v["dest_hist_req"]; v["drop_oracle"] = (v["raw"] - v["net"]) - (v["dest_hist_req"] - v["dest_hist_net"])
v["s"] = v["Ranker · graded label"].fillna(v["base"]); H, V = v[v["split"] == "train"].reset_index(drop=True), v[v["split"] == "val"].reset_index(drop=True)
yh, yv = (d["net"].to_numpy().reshape(-1, K).argmax(1) for d in (H, V))
def run(name, terms):
    th, _ = fit(design(H, H["s"], terms), yh); print(f"{name:44s} val Hit@1 {100 * np.mean((design(V, V['s'], terms) @ th).argmax(1) == yv):.2f}")
print(); run("adapter", TERMS); run("adapter + city representation", TERMS + ["city_code"])
run("oracle: exact total drop-offs", TERMS + ["drop_oracle"]); run("oracle: exact requests", TERMS + ["req_oracle"])
