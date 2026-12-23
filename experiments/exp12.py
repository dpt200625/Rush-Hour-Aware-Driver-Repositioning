"""Exp 12 · Interpretability · Do the explanations match what really happens?

Hypothesis: predicted arrivals of trips under way are calibrated: slope within 0.9-1.1.
Method:     (a) July, predicted against actual arrivals of the same trips per zone and time, for three windows;
            (b) every state where the method overrules the ranker, grouped by the term that argued most for the change;
            (c) remove that term, or another one, and count how often the choice changes.
"""
import numpy as np
import pandas as pd

from common import END, FULL, JULY, K, START, SEED, boot, ci, city, compare, days, design, primary, rows, save, weights
from live import ZONES

from rushhour.inflight import MAX_AGE, open_trips

# (a) physics: arrivals of trips under way
july_city, con = city("july"), open_trips(JULY)
keep = july_city.times >= START
times, slopes, bins = july_city.times[keep], [], []
for tau in (0, 10, 20):
    predicted = (july_city.cum[keep][:, :, (tau + 30) // 5] - july_city.cum[keep][:, :, tau // 5]).ravel()
    ended = con.sql(f"""
        SELECT t, do_zone, count(*) AS n FROM (
            SELECT do_zone, request_datetime AS r, time_bucket(INTERVAL 30 MINUTE, dropoff_datetime - INTERVAL {tau} MINUTE) AS t
            FROM trips WHERE do_zone IN ({', '.join(map(str, ZONES))}))
        WHERE t >= '{START}' AND t < '{END}' AND r < t AND r >= t - INTERVAL {MAX_AGE} MINUTE GROUP BY ALL""").df()
    actual = ended.pivot(index="t", columns="do_zone", values="n").reindex(index=times, columns=ZONES).fillna(0).to_numpy("float64").ravel()
    whole = np.repeat(times + pd.Timedelta(minutes=tau + 30) <= END, len(ZONES))    # the window must end inside the data
    p, a, day = predicted[whole], actual[whole], np.repeat(times.normalize(), len(ZONES))[whole]
    codes = pd.factorize(day)[0]
    s = np.stack([np.bincount(codes, v) for v in (np.ones(len(p)), p, a, p * p, p * a)], 1)
    slope = lambda s: (s[..., 4] - s[..., 1] * s[..., 2] / s[..., 0]) / (s[..., 3] - s[..., 1] ** 2 / s[..., 0])
    pick = np.random.default_rng(SEED).integers(0, len(s), (1000, len(s)))
    draws = slope(s[pick].sum(1))
    slopes.append({"window": f"{tau}–{tau + 30} min", "slope": slope(s.sum(0)), **ci(draws), "r": np.corrcoef(p, a)[0, 1],
                   "mean_predicted": p.mean(), "mean_actual": a.mean(), "p": (1 + ((draws < 0.9) | (draws > 1.1)).sum()) / 1001})
    b = pd.qcut(p, 10, labels=False)
    bins += [{"window": f"{tau}–{tau + 30} min", "bin": i + 1, "predicted": p[b == i].mean(), "actual": a[b == i].mean()} for i in range(10)]
save("exp12_arrivals", pd.DataFrame(slopes), 4)
save("exp12_arrival_bins", pd.DataFrame(bins))

# (b) reasons for overruling the ranker
data, theta = rows("july"), weights(rows("calib"))
x, net = design(data, data["frozen"], FULL), data["net"].to_numpy("float64").reshape(-1, K)
ours, theirs = (x @ theta).argmax(1), x[..., 0].argmax(1)
i = np.flatnonzero(ours != theirs)
push = (x[i, ours[i]] - x[i, theirs[i]]) * theta    # evidence of each term for our zone over the ranker's
top = 1 + push[:, 1:].argmax(1)
best, day = net[i].argmax(1), days(data)[i]
frame = pd.DataFrame({"reason": np.array(["", *FULL])[top], "ours": ours[i] == best, "ranker": theirs[i] == best, "day": day,
                      "net_gain": net[i, ours[i]] - net[i, theirs[i]]})
table = [{"reason": r, "share_of_changes": 100 * len(g) / len(frame), "method_right": 100 * g["ours"].mean(), "ranker_right": 100 * g["ranker"].mean(),
          "net_gain": g["net_gain"].mean(), **ci(boot(g["net_gain"], g["day"]))} for r, g in [("all changes", frame), *frame.groupby("reason")]]
save("exp12_reasons", pd.DataFrame(table).sort_values("share_of_changes", ascending=False))
print(f"the method changes the ranker's choice in {100 * len(i) / len(x):.1f} % of states")

# (c) deletion test
flip = np.stack([(x[i] @ np.where(np.arange(8) == k, 0, theta)).argmax(1) != ours[i] for k in range(1, 8)], 1)
top_flip = flip[np.arange(len(i)), top - 1]
other = (flip.sum(1) - top_flip) / 6
save("exp12_deletion", pd.DataFrame([{"removed": "the main reason", "choice_changes": 100 * top_flip.mean(), **ci(100 * boot(top_flip, day))},
                                     {"removed": "another term", "choice_changes": 100 * other.mean(), **ci(100 * boot(other, day))},
                                     {"removed": "difference", "choice_changes": 100 * (top_flip - other).mean(), **{k: v for k, v in compare(top_flip, other, day).items() if k != "diff"}}]), 4)
worst = max(slopes, key=lambda s: max(abs(s["low"] - 1), abs(s["high"] - 1)))
primary("exp12", f"slope of actual on predicted arrivals, worst window ({worst['window']})", worst["slope"], worst["low"], worst["high"], worst["p"],
        worst["low"] > 0.9 and worst["high"] < 1.1)
