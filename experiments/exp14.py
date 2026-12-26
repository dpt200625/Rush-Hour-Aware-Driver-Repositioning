"""Exp 14 · Complexity · Is the tree head larger than it needs to be?

Hypothesis: 400 trees change Hit@1 by less than 0.3 pp against the 150 in use.
Method:     one 400-tree head cut at 0, 10, 50, 150 and 400 trees; weights refitted each time; scored on July.
"""
import pandas as pd
import xgboost as xgb
from scipy.stats import norm

from common import FULL, HEAD_END, cached, city, compare, days, fit_head, head_net, hits, primary, rows, save, score, weights

from rushhour import head as head_module  # noqa: E402, after common, which adds sota/ to the path


def long_head() -> xgb.Booster:
    head_module.TREES = 400
    return fit_head(city("june"), "2024-04-01", HEAD_END)


booster = cached("head_400.joblib", long_head)
calib, july, may_city, july_city = rows("calib"), rows("july"), city("june"), city("july")
hit = {}
for trees in (0, 10, 50, 150, 400):
    terms = FULL if trees else FULL[:-1]
    if trees:
        calib["head"], july["head"] = head_net(booster[:trees], may_city, calib), head_net(booster[:trees], july_city, july)
    hit[trees] = hits(july, score(july, weights(calib, terms), terms))
day = days(july)
table = pd.DataFrame([{"trees": n, "hit": 100 * h.mean(), **compare(h, hit[150], day)} for n, h in hit.items()])
save("exp14_head_size", table, 4)
g = table[table["trees"] == 400].iloc[0]
# equivalence: the one-sided tests against ±0.3 pp, normal approximation of the bootstrap error
error = (g["high"] - g["low"]) / 3.92
primary("exp14", "400 − 150 trees, pp", g["diff"], g["low"], g["high"], norm.sf((0.3 - abs(g["diff"])) / error), max(abs(g["low"]), abs(g["high"])) < 0.3)
