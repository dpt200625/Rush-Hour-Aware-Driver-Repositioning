"""Exp 11 · Interpretability · Are the weights stable, and do their signs agree with the theory?

Hypothesis: the weight of the inflow surprise is negative when refitted on May, June and July.
Method:     three separate fits of the 8 weights; intervals from a one-step bootstrap over days.
"""
import numpy as np
import pandas as pd

from common import FULL, SEED, _grad_hess, ci, days, design, fit, labels, primary, rows, save

NAMES = ["frozen ranker", *FULL]
table, wrong_sign = [], []
for month in ("calib", "june", "july"):
    data = rows(month)
    x, y, day = design(data, data["frozen"], FULL), labels(data)[0], days(data)
    theta, _ = fit(x, y)
    parts = [_grad_hess(x[day == d], y[day == d], theta) for d in np.unique(day)]
    grad, hess = np.stack([g for g, _ in parts]), np.stack([h for _, h in parts])
    pick = np.random.default_rng(SEED).integers(0, len(parts), (1000, len(parts)))
    draws = np.stack([theta - np.linalg.solve(hess[i].sum(0) + np.eye(8), grad[i].sum(0) + theta) for i in pick])
    spread = np.abs(theta) * x.std((0, 1))    # how far a term usually moves the score
    table += [{"fitted_on": {"calib": "16–31 May"}.get(month, month), "term": n, "weight": theta[i], **ci(draws[:, i]),
               "share": 100 * spread[i] / spread.sum()} for i, n in enumerate(NAMES)]
    k = NAMES.index("inflow_surprise")
    wrong_sign.append((theta[k], *ci(draws[:, k]).values(), (1 + (draws[:, k] >= 0).sum()) / 1001))
save("exp11_weights", pd.DataFrame(table))
worst = max(wrong_sign, key=lambda w: w[2])    # the month closest to zero decides
primary("exp11", "weight of the inflow surprise, weakest month", *worst[:3], max(w[3] for w in wrong_sign), worst[2] < 0)
