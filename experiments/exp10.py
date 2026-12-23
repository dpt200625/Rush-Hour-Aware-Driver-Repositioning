"""Exp 10 · Scalability · How does scoring time grow with the number of states?

Hypothesis: scoring time grows no faster than linearly: log-log slope below 1.1.
Method:     score 1 to 31 days of July (about 3,000 to 97,000 states), 7 repeats in random order; slope of log time on log states.
"""
import time
from dataclasses import replace

import numpy as np
import pandas as pd

from common import FLOW, FULL, K, SEED, START, ci, city, design, flow_features, head, head_net, primary, rows, save, weights
from live import ranker_inputs, ranker_score

whole, july, inputs, booster, theta = city("july"), rows("july"), ranker_inputs(), head(), weights(rows("calib"))
rng, runs = np.random.default_rng(SEED), []
SIZES = (1, 2, 4, 8, 16, 31)


def adapter(where, part) -> None:
    part[FLOW] = flow_features(part, where)
    part["head"] = head_net(booster, where, part)
    design(part, part["frozen"], FULL) @ theta


parts = {}
for n in SIZES:
    until = START + pd.Timedelta(days=n)
    keep = (whole.times >= START - pd.Timedelta(days=28)) & (whole.times < until)    # 28 days of history before the first day
    where = replace(whole, times=whole.times[keep], workday=whole.workday[keep], cum=whole.cum[keep])
    rows_in = (july["t"] < until).to_numpy()
    parts[n] = where, july[rows_in].reset_index(drop=True), inputs[rows_in]
for repeat in range(-1, 7):    # the first round only warms up
    for n in rng.permutation(SIZES):
        where, part, x = parts[n]
        t0 = time.perf_counter(); ranker_score(x)
        t1 = time.perf_counter(); adapter(where, part.copy())
        t2 = time.perf_counter()
        if repeat >= 0:
            runs.append({"days": n, "states": len(part) // K, "repeat": repeat, "ranker": t1 - t0, "adapter": t2 - t1, "method": t2 - t0})
runs = pd.DataFrame(runs)
save("exp10_runs", runs, 5)
draws = {m: [] for m in ("ranker", "adapter", "method")}
for pick in rng.integers(0, 7, (1000, 7)):
    mean = runs.set_index("repeat").loc[pick].groupby("states")[list(draws)].mean()
    for m in draws:
        draws[m].append(np.polyfit(np.log(mean.index), np.log(mean[m]), 1)[0])
mean = runs.groupby("states")[list(draws)].mean()
save("exp10_time", mean.assign(ms_per_1000=1e6 * mean["method"] / mean.index).reset_index(), 4)
slopes = pd.DataFrame([{"part": m, "slope": np.polyfit(np.log(mean.index), np.log(mean[m]), 1)[0], **ci(d)} for m, d in draws.items()])
save("exp10_slope", slopes, 4)
g = slopes.set_index("part").loc["method"]
primary("exp10", "log-log slope of scoring time", g["slope"], g["low"], g["high"], (1 + (np.array(draws["method"]) >= 1.1).sum()) / 1001, g["high"] < 1.1)
