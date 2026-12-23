"""T3: adapters on frozen models. Calibrated on the 7-day holdout, scored on validation."""
import time, numpy as np, pandas as pd
from rushhour import load_config
from rushhour.adapter import NAMES, TERMS, design, fit, run_online
from rushhour.flow import FLOW
cfg = load_config(); P = cfg.data_dir("processed")
v = pd.read_parquet(P / "modelling_table.parquet", columns=["split", "state_id", "t", "segment", "dest", "rank", "tau_min", "net", "dest_hist_req", "dest_hist_net"], filters=[("rank", "<=", 7), ("t", ">=", pd.Timestamp("2024-05-09"))])
for f in ["flow_dev", "dev_base", "dev_teacher"]: v = v.merge(pd.read_parquet(P / f"{f}.parquet"), on=["state_id", "dest"], validate="1:1")
v = v.merge(pd.read_parquet(P / "scores_val_p5.parquet", columns=["state_id", "dest", "Ranker · graded label", "B4 · XGBoost"]), on=["state_id", "dest"], how="left").sort_values(["t", "state_id", "tau_min", "dest"], ignore_index=True)
def part(m):
    d = v[m].reset_index(drop=True); net = d["net"].to_numpy().reshape(-1, 8)
    return d, net.argmax(1), d["t"].to_numpy()[::8], d["t"].to_numpy()[::8] + (d["tau_min"].to_numpy().reshape(-1, 8).max(1) + 30).astype("timedelta64[m]")
H, V = part(v["split"] == "train"), part(v["split"] == "val")
acc = lambda s, y: 100 * np.mean(s.argmax(1) == y)
NOFLOW = [c for c in TERMS if c != "inflow_surprise"]
rng = np.random.default_rng(0)
def variants(base_h, base_v, terms, forget=(1.0,)):
    xh, xv = design(H[0], base_h, terms), design(V[0], base_v, terms)
    th, he = fit(xh, H[1]); row = {"static": acc(xv @ th, V[1])}
    for f in forget: row[f"online {f}"] = acc(run_online(xv, *V[1:], th, he, f)[0], V[1])
    return row, th
res = {}
bases = {"B0 history": (np.zeros(len(H[0])), np.zeros(len(V[0]))), "frozen ranker, 38 days": (H[0]["base"], V[0]["base"]), "published ranker (P5)": (H[0]["base"], V[0]["Ranker · graded label"])}
for n, (a, b) in bases.items():
    frozen = acc(np.asarray(V[0]["dest_hist_net"] if n.startswith("B0") else b).reshape(-1, 8), V[1])
    for label, terms in [("recent counts only", NOFLOW), ("+ trips under way", TERMS)]:
        r, th = variants(a, b, terms, (1.0, 0.995, 0.98)); res[(n, label)] = {"frozen": frozen} | r
print(pd.DataFrame(res).T.round(2).to_string())
print("theta:", dict(zip(NAMES, th.round(3))))
# teacher with an online output adapter
r, _ = variants(H[0]["teacher"], V[0]["teacher"], TERMS, (1.0, 0.995)); print("teacher + adapter", {k: round(x, 2) for k, x in r.items()}, "teacher alone", round(acc(V[0]["teacher"].to_numpy().reshape(-1, 8), V[1]), 2))
# control: inflow surprise taken from another day at the same clock time must add nothing
W = V[0].copy(); G = H[0].copy()
for d in (W, G):
    key = d["t"].dt.strftime("%H%M") + d["dest"].astype(str) + d["tau_min"].astype(str); d["inflow_surprise"] = d.groupby(key)["inflow_surprise"].transform(lambda s: rng.permutation(s.to_numpy()))
th, _ = fit(design(G, G["base"]), H[1]); print("control, inflow from a random day:", round(acc(design(W, W["Ranker · graded label"]) @ th, V[1]), 2), "theta", th[2].round(3))
# holdout: choose the forgetting factor (calibrate on 3 days, run on 4)
xh = design(H[0], H[0]["base"]); a = H[2] < np.datetime64("2024-05-12"); th, he = fit(xh[a], H[1][a])
print("holdout days 4-7: frozen", round(acc(H[0]["base"].to_numpy().reshape(-1, 8)[~a], H[1][~a]), 2), "static", round(acc(xh[~a] @ th, H[1][~a]), 2), {f: round(acc(run_online(xh[~a], H[1][~a], H[2][~a], H[3][~a], th, he, f)[0], H[1][~a]), 2) for f in (1.0, .999, .995, .98, .95)})
s = time.time(); x = design(V[0], V[0]["base"]); run_online(x, *V[1:], th, he, .995); print("ms per 1k states", round((time.time() - s) / len(x) * 1e6, 2))
