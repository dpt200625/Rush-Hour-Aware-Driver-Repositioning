"""Exp 16 · Reliability · Does the gain last over time and across zones?

Hypothesis: the gain is still above 0 in the last 14 days, 6 to 9 weeks after fitting.
Method:     gain per week since 31 May with a linear trend, and per origin zone (66 tests, Holm), June + July.
"""
import numpy as np
import pandas as pd

from common import K, SEED, ci, compare, days, hits, holm, primary, rows, save, score, weights

theta = weights(rows("calib"))
parts = []
for month in ("june", "july"):
    data = rows(month)
    parts.append(pd.DataFrame({"day": days(data), "zone": data["origin"].to_numpy()[::K],
                               "ranker": hits(data, data["frozen"]), "method": hits(data, score(data, theta))}))
s = pd.concat(parts, ignore_index=True)
s["age"] = (s["day"] - pd.Timestamp("2024-05-31")).dt.days
s["week"] = (s["age"] - 1) // 7 + 1

save("exp16_weeks", pd.DataFrame([{"week": w, "days": g["day"].nunique(), "ranker": 100 * g["ranker"].mean(), "method": 100 * g["method"].mean(),
                                   **compare(g["method"], g["ranker"], g["day"])} for w, g in s.groupby("week")]), 4)
zones = pd.DataFrame([{"zone": z, "states": len(g), **compare(g["method"], g["ranker"], g["day"])} for z, g in s.groupby("zone")])
save("exp16_zones", zones.assign(p_holm=holm(zones["p"])), 4)
print(f"zones with a gain: {(zones['diff'] > 0).sum()} of {len(zones)}; significant after Holm: "
      f"{((zones['diff'] > 0) & (holm(zones['p']) < 0.05)).sum()} up, {((zones['diff'] < 0) & (holm(zones['p']) < 0.05)).sum()} down")

daily = s.assign(gain=100 * (s["method"] - s["ranker"])).groupby("age")["gain"].mean()
pick = np.random.default_rng(SEED).integers(0, len(daily), (1000, len(daily)))
slopes = [np.polyfit(daily.index.to_numpy()[i], daily.to_numpy()[i], 1)[0] * 30 for i in pick]
save("exp16_trend", pd.DataFrame([{"pp_per_30_days": np.polyfit(daily.index, daily, 1)[0] * 30, **ci(slopes)}]))

late = s[s["age"] > s["age"].max() - 14]
g = compare(late["method"], late["ranker"], late["day"])
primary("exp16", "gain in the last 14 days, pp", g["diff"], g["low"], g["high"], g["p"], g["low"] > 0)
