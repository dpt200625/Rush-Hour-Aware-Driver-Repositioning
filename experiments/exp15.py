"""Exp 15 · Reliability · Can a driver trust the probability the method gives?

Hypothesis: the expected calibration error (ECE) of the method is below 2 pp.
Method:     July; probability of the chosen zone against how often it is best, in 10 equal bins; accuracy when only the most
            confident states are answered. The ranker gets a temperature fitted on the same calibration days.
"""
import numpy as np
import pandas as pd

from common import FULL, K, SEED, _softmax, boot, ci, days, design, hits, primary, rows, save, weights

calib, july = rows("calib"), rows("july")
day = days(july)
table, coverage, ece = [], [], {}
for name, terms in (("Ranker (frozen)", []), ("Method", FULL)):
    u = design(july, july["frozen"], terms) @ weights(calib, terms)
    p, hit = _softmax(u).max(1), hits(july, u)
    b = np.searchsorted(np.quantile(p, np.linspace(0, 1, 11))[1:-1], p)
    codes = pd.factorize(day)[0]
    sums = np.zeros((codes.max() + 1, 10, 3))
    np.add.at(sums, (codes, b), np.stack([np.ones(len(p)), p, hit], 1))
    error = lambda s: 100 * (np.abs(s[..., 1] - s[..., 2]).sum(-1) / s[..., 0].sum(-1))
    pick = np.random.default_rng(SEED).integers(0, len(sums), (1000, len(sums)))
    ece[name] = (error(sums.sum(0)), error(sums[pick].sum(1)))
    for i in range(10):
        m = b == i
        table.append({"model": name, "bin": i + 1, "predicted": 100 * p[m].mean(), "observed": 100 * hit[m].mean(), **ci(100 * boot(hit[m], day[m]))})
    rank = np.argsort(-p, kind="stable")
    for c in (100, 75, 50, 25, 10):
        m = rank[: len(p) * c // 100]
        coverage.append({"model": name, "answered": c, "hit": 100 * hit[m].mean(), **ci(100 * boot(hit[m], day[m]))})
save("exp15_calibration", pd.DataFrame(table))
save("exp15_coverage", pd.DataFrame(coverage))
save("exp15_ece", pd.DataFrame([{"model": n, "ece": v, **ci(d)} for n, (v, d) in ece.items()]))
value, draws = ece["Method"]
primary("exp15", "calibration error, pp", value, *ci(draws).values(), (1 + (draws >= 2).sum()) / 1001, ci(draws)["high"] < 2)
