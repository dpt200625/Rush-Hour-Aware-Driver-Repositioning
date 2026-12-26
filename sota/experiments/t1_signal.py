"""T1: do trips under way carry new information? No model beyond least squares; holdout and validation only."""
import numpy as np, pandas as pd
from rushhour import load_config
from rushhour.flow import FLOW, SURPRISES, City, flow_features
cfg = load_config(); P = cfg.data_dir("processed")
r = pd.read_parquet(P / "modelling_table.parquet", columns=["split", "state_id", "t", "origin", "dest", "rank", "segment", "tau_min", "raw", "net", "dest_hist_req", "dest_hist_net"], filters=[("rank", "<=", 7)])
r = r.sort_values(["state_id", "tau_min", "dest"], ignore_index=True)
r = r.join(flow_features(r, City.load(cfg)))
r["part"] = np.where(r["split"] == "val", "val", np.where(r["t"] >= "2024-05-09", "holdout", "fit"))
r["drop_res"] = (r["raw"] - r["net"]) - (r["dest_hist_req"] - r["dest_hist_net"]); r["req_res"] = r["raw"] - r["dest_hist_req"]; r["net_res"] = r["net"] - r["dest_hist_net"]
fit = r[r["part"] == "fit"]
hit = lambda d, s: 100 * np.mean(np.asarray(s).reshape(-1, 8).argmax(1) == d["net"].to_numpy().reshape(-1, 8).argmax(1))
def ols(cols, y): 
    w = 1 / np.sqrt(fit["dest_hist_req"] + 5); return np.linalg.lstsq(fit[cols].to_numpy("float64") * w.to_numpy()[:, None], fit[y] * w, rcond=None)[0]
print("slope of drop-off residual on inflow surprise (theory: 1):", ols(["inflow_surprise"], "drop_res").round(3))
recent = [c for c in SURPRISES if c != "inflow_surprise"]
for part in ["holdout", "val"]:
    d = r[r["part"] == part]; r2 = lambda y, p: 1 - ((d[y] - p) ** 2).sum() / (d[y] ** 2).sum()
    print(f"\n{part}: share of expected drop-offs already under way {d['inflow'].sum() / (d['raw'] - d['net']).sum():.2f}")
    print("  R2 of drop-off residual, inflow surprise as is:", round(r2("drop_res", d["inflow_surprise"]), 3), "| recent counts only:", round(r2("drop_res", d[recent] @ ols(recent, "drop_res")), 3), "| both:", round(r2("drop_res", d[SURPRISES] @ ols(SURPRISES, "drop_res")), 3))
    print("  R2 of request residual, recent counts:", round(r2("req_res", d[recent] @ ols(recent, "req_res")), 3))
    print(f"  Hit@1: B0 {hit(d, d['dest_hist_net']):.2f} | flow balance, 0 parameters {hit(d, d['flow_net']):.2f} | B0 + recent {hit(d, d['dest_hist_net'] + d[recent] @ ols(recent, 'net_res')):.2f} | B0 + 4 surprises {hit(d, d['dest_hist_net'] + d[SURPRISES] @ ols(SURPRISES, 'net_res')):.2f}")
r[["state_id", "dest", *FLOW]].to_parquet(P / "flow_dev.parquet", index=False)
