"""T2: frozen ranker (38 fit days), the same ranker retrained with flow features, and trees added on top of the frozen one."""
import sys, time, numpy as np, pandas as pd, xgboost as xgb
from rushhour.flow import FLOW
from prep import RANK, hit, load
from rushhour import load_config
cfg = load_config(); P = cfg.data_dir("processed"); which = sys.argv[1]
v, base = load(cfg); f = (v["part"] == "fit").to_numpy(); e = v["part"] != "fit"
def dm(cols, m, margin=None):
    d = xgb.DMatrix(v.loc[m, cols].astype("float32"), label=v.loc[m, "graded"], qid=v.loc[m, "state_id"], nthread=4)
    if margin is not None: d.set_base_margin(margin)
    return d
out = v.loc[:, ["state_id", "dest"]].copy()
def report(name, s, sec):
    for p in ["holdout", "val"]: m = v["part"] == p; print(f"{name:28s}{p:8s}{hit(v.loc[m, 'net'], s[m]):6.2f}  fit {sec:.0f} s", flush=True)
s0 = time.time()
if which == "base":
    b = xgb.train(RANK, dm(base, f), 200); s = b.predict(xgb.DMatrix(v[base].astype("float32"))); report("frozen ranker (46)", s, time.time() - s0)
else:
    b = xgb.train(RANK, dm(base + FLOW, f), 200); s = b.predict(xgb.DMatrix(v[base + FLOW].astype("float32"))); report("retrained with flow (55)", s, time.time() - s0)
    g = pd.Series(b.get_score(importance_type="total_gain")); print((100 * g / g.sum()).nlargest(10).round(1).to_dict())
    b.save_model(P / "teacher_dev.json")
out[which] = s.astype("float32"); out.to_parquet(P / f"dev_{which}.parquet", index=False)
