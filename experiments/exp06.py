"""Exp 06 · Robustness · What happens when the live feed is noisy?

Hypothesis: with 20 % of live trips lost, the method still beats the ranker on the same feed.
Method:     July, 3 seeds per level. Loss: 5-40 % of live trips are missing from counts and trips under way.
            Wrong destination: 10-40 % of trips under way point to a random zone. Nothing is refitted;
            two remedies (online weights, history as the feed showed it) were added after the first delay results.
"""
import numpy as np
import pandas as pd

from common import boot, cached, ci, compare, days, hits, primary, rows, save
from live import CLEAN, ZONES, through_feed

KEYS = "request_datetime, dropoff_datetime, pu_zone, do_zone, trip_miles"


def lost(share: int, seed: int) -> dict:
    return through_feed(f"SELECT * FROM trips WHERE hash({KEYS}, {seed}) % 100 >= {share}")


def wrong_destination(share: int, seed: int) -> dict:
    zone = f"([{', '.join(map(str, ZONES))}])[1 + (hash({KEYS}, {seed + 100}) % {len(ZONES)})::INTEGER]"
    return through_feed(CLEAN, f"SELECT * REPLACE (CASE WHEN hash({KEYS}, {seed}) % 100 < {share} THEN {zone} ELSE do_zone END AS do_zone) FROM trips")


july = rows("july")
day, table = days(july), []
clean = cached("feed_clean.joblib", through_feed)
for noise, run, levels in (("lost trips", lost, (5, 10, 20, 40)), ("wrong destination", wrong_destination, (10, 20, 40))):
    for share in (0, *levels):
        runs = [cached(f"feed_{run.__name__}_{share}_{seed}.joblib", lambda: run(share, seed)) for seed in (1, 2, 3)] if share else [clean]
        hit = {m: np.mean([r[m] for r in runs], axis=0) for m in clean}
        for m in hit:
            table.append({"noise": noise, "share": share, "model": m, "hit": 100 * hit[m].mean(), **ci(100 * boot(hit[m], day)),
                          "seed_sd": np.std([100 * r[m].mean() for r in runs])})
        for m in list(hit)[1:]:
            g = compare(hit[m], hit["ranker"], day)
            table.append({"noise": noise, "share": share, "model": f"{m} − ranker", "hit": g["diff"], "low": g["low"], "high": g["high"], "p": g["p"]})
        g = compare(hit["method"], hit["ranker"], day)
        print(noise, share, f"{g['diff']:+.2f}", flush=True)
        if noise == "lost trips" and share == 20:
            primary("exp06", "gain with 20 % of live trips lost, pp", g["diff"], g["low"], g["high"], g["p"], g["low"] > 0)
save("exp06_noise", pd.DataFrame(table), 4)
