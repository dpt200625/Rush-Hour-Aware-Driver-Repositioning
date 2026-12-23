"""Exp 03 · Accuracy · Where does the method win, and where does it not?

Hypothesis: the gain over the frozen ranker is above 0 in the rush hours.
Method:     gain by time segment and by how clear the best zone is (its lead over the second), June + July, Holm within each table.
"""
import numpy as np
import pandas as pd

from common import K, compare, days, hits, holm, primary, rows, save, score, weights

theta = weights(rows("calib"))
parts = []
for month in ("june", "july"):
    data = rows(month)
    net = np.sort(data["net"].to_numpy().reshape(-1, K), axis=1)
    parts.append(pd.DataFrame({"day": days(data), "segment": data["segment"].to_numpy()[::K], "lead": net[:, -1] - net[:, -2],
                               "history": hits(data, data["dest_hist_net"]), "ranker": hits(data, data["frozen"]), "method": hits(data, score(data, theta))}))
s = pd.concat(parts, ignore_index=True)
s["lead"] = pd.cut(s["lead"], [-1, 0, 2, 5, 10, np.inf], labels=["tie", "1–2", "3–5", "6–10", "> 10"]).astype(str)
s["rush"] = s["segment"].isin(["am_rush", "pm_rush"])


def by(column: str, order: list) -> pd.DataFrame:
    out = []
    for value in order:
        g = s[s[column] == value]
        out.append({column: value, "states": len(g), **{m: 100 * g[m].mean() for m in ("history", "ranker", "method")}, **compare(g["method"], g["ranker"], g["day"])})
    out = pd.DataFrame(out)
    return out.assign(p_holm=holm(out["p"]))


save("exp03_segments", by("segment", ["night", "am_rush", "midday", "pm_rush", "evening", "weekend"]), 4)
save("exp03_lead", by("lead", ["tie", "1–2", "3–5", "6–10", "> 10"]), 4)
g = by("rush", [True]).iloc[0]
primary("exp03", "gain in rush hours, pp", g["diff"], g["low"], g["high"], g["p"], g["low"] > 0)
