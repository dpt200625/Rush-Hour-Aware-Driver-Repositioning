from datetime import datetime

import duckdb
import pandas as pd

from rushhour.aggregate import write_zone_events


def test_zone_events_count_requests_and_dropoffs_per_minute(tmp_path):
    t = datetime(2024, 4, 10, 17, 0)
    trips = pd.DataFrame(
        {
            "request_datetime": [t, t.replace(second=40), t.replace(minute=5)],
            "dropoff_datetime": [t.replace(minute=20), t.replace(minute=20, second=5), t.replace(minute=1)],
            "pu_zone": [1, 1, 2],
            "do_zone": [2, 2, 9],  # zone 9 is outside the study list
        }
    )
    con = duckdb.connect()
    con.register("trips", trips)
    out = pd.read_parquet(write_zone_events(con, [1, 2], tmp_path / "events.parquet"))
    got = {(r.zone_id, r.minute.minute): (r.requests, r.dropoffs) for r in out.itertuples()}
    assert got == {(1, 0): (2, 0), (2, 5): (1, 0), (2, 20): (0, 2)}
