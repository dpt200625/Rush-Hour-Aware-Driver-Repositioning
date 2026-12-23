"""T5: bandit (RL) feedback against full feedback from the same start; and distilling the teacher into small students."""
import time, numpy as np, pandas as pd, xgboost as xgb
from rushhour.adapter import K, TERMS, design, fit, run_online, _softmax
from rushhour.flow import FLOW
from prep import RANK, hit, load
from rushhour import load_config
cfg = load_config(); P = cfg.data_dir("processed")
v, base = load(cfg); v = v.merge(pd.read_parquet(P / "dev_base.parquet"), on=["state_id", "dest"]).merge(pd.read_parquet(P / "dev_teacher.parquet"), on=["state_id", "dest"])
for c in ["dest_hist_net", "flow_net", "inflow_surprise"]:
    g = v.groupby("state_id")[c]; v[c + "_g"] = v[c] - g.transform("max")
small = ["dest_hist_net_g", "flow_net_g", "inflow_surprise_g", "dest_hist_net_gap", "dest_hist_dow_net", "dest_hist_net_recent", "dest_hist_net_rank", "dest_net_60_gap", "dest_net_30_gap", "req_surprise_30", "req_surprise_60", "drop_surprise_30", "dest_hist_req", "dest_hist_net_std", "tau_min"]
f, ho, va = ((v["part"] == p).to_numpy() for p in ["fit", "holdout", "val"])
softmax_t = _softmax(v["teacher"].to_numpy("float64").reshape(-1, K)).ravel()
def student(name, cols, label, obj, trees, depth):
    d = xgb.DMatrix(v.loc[f, cols].astype("float32"), label=label[f], qid=v.loc[f, "state_id"] if "rank" in obj else None, nthread=4)
    b = xgb.train(RANK | {"objective": obj, "max_depth": depth, "eta": 0.2}, d, trees); X = v.loc[va, cols].astype("float32"); s = time.time(); p = b.predict(xgb.DMatrix(X, nthread=4)); ms = (time.time() - s) / va.sum() * 8e6
    print(f"{name:52s} val {hit(v.loc[va, 'net'], p):.2f}  {ms:.1f} ms per 1k states", flush=True)
print("teacher, 200 trees x depth 6, 55 features            val", round(hit(v.loc[va, "net"], v.loc[va, "teacher"]), 2))
student("student from labels, 60 trees x depth 4, 15 features", small, v["graded"].to_numpy(), "rank:ndcg", 60, 4)
student("student from teacher, 60 trees x depth 4, 15 features", small, softmax_t, "reg:logistic", 60, 4)
student("student from teacher, 20 trees x depth 3, 15 features", small, softmax_t, "reg:logistic", 20, 3)
# bandit against full feedback: both start from the frozen score alone
V, H = v[va].sort_values(["t", "state_id", "tau_min", "dest"], ignore_index=True), v[ho].reset_index(drop=True); y = V["net"].to_numpy().reshape(-1, K).argmax(1); t = V["t"].to_numpy()[::K]
ready = t + (V["tau_min"].to_numpy().reshape(-1, K).max(1) + 30).astype("timedelta64[m]"); x = design(V, V["base"]); th0 = np.zeros(x.shape[2]); th0[0] = 1.0
print("\nfrozen score alone", round(100 * np.mean((x @ th0).argmax(1) == y), 2))
s, _ = run_online(x, y, t, ready, th0, np.eye(len(th0)) * 50, 1.0); print("full feedback, online from zero", round(100 * np.mean(s.argmax(1) == y), 2))
best = []
for lr in (.0003, .001, .003, .01):
    r = []
    for seed in range(3):
        g = np.random.default_rng(seed); th = th0.copy(); ok = np.empty(len(y), bool); b = .5; idx = np.unique(t, return_index=True)[1]; ends = np.append(idx[1:], len(t)); queue = []
        for a, z in zip(idx, ends):
            if len(queue) > 2:
                q = queue.pop(0); th = th + q[0]
            p = _softmax(x[a:z] @ th); act = (p.cumsum(1) > g.random((z - a, 1))).argmax(1); ok[a:z] = (x[a:z] @ th).argmax(1) == y[a:z]; rew = (act == y[a:z]).astype(float)
            grad = (x[a:z][np.arange(z - a), act] - (p[..., None] * x[a:z]).sum(1)) * (rew - b)[:, None]; b += .05 * (rew.mean() - b); queue.append((lr * grad.sum(0), ))
        r.append(100 * ok.mean())
    best.append((round(np.mean(r), 2), lr))
print("bandit feedback (REINFORCE), best of 4 learning rates, 3 seeds:", max(best))
