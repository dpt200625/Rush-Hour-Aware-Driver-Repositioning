"""Exp 07 · Robustness · What happens when the live feed arrives late?

Hypothesis: with a feed 15 minutes late, the method still beats the ranker on the same feed.
Method:     July; at time t the system sees the city as it was 5-30 minutes earlier and does not know it. Nothing is refitted;
            two remedies (online weights, history as the feed showed it) were added after the first delay results.
"""
import pandas as pd

from common import boot, cached, ci, compare, days, primary, rows, save
from live import through_feed


def late(minutes: int) -> dict:
    shift = ", ".join(f"{c} + INTERVAL {minutes} MINUTE AS {c}" for c in ("request_datetime", "pickup_datetime", "dropoff_datetime"))
    return through_feed(f"SELECT * REPLACE ({shift}) FROM trips")


day, table = days(rows("july")), []
for minutes in (0, 5, 10, 15, 30):
    hit = cached(f"feed_late_{minutes}.joblib", lambda: late(minutes)) if minutes else cached("feed_clean.joblib", through_feed)
    table += [{"late_min": minutes, "model": m, "hit": 100 * h.mean(), **ci(100 * boot(h, day))} for m, h in hit.items()]
    for m in list(hit)[1:]:
        g = compare(hit[m], hit["ranker"], day)
        table.append({"late_min": minutes, "model": f"{m} − ranker", "hit": g["diff"], "low": g["low"], "high": g["high"], "p": g["p"]})
    g = compare(hit["method"], hit["ranker"], day)
    print(minutes, f"{g['diff']:+.2f}", flush=True)
    if minutes == 15:
        primary("exp07", "gain with a feed 15 minutes late, pp", g["diff"], g["low"], g["high"], g["p"], g["low"] > 0)
save("exp07_delay", pd.DataFrame(table), 4)
