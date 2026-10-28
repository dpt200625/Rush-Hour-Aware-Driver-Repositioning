from datetime import datetime, timedelta

import duckdb
import pandas as pd
import pytest

from rushhour.config import load_config
from rushhour.travel_time import candidate_table, fit_travel_time, travel_time_table

ZONES = pd.DataFrame({"zone_id": [3, 1, 2, 4], "centroid_x_km": [2.0, 0.0, 1.0, 1.0], "centroid_y_km": [0, 0, 0, 0]})


def test_candidates_start_with_stay_and_break_ties_by_zone_id():
    cand = candidate_table(ZONES, k=2)
    first = cand[cand.origin == 1]
    assert first["dest"].tolist() == [1, 2, 4]  # zones 2 and 4 are equally close; 2 wins
    assert first["dist_km"].tolist() == [0.0, 1.0, 1.0]
    assert cand.groupby("origin").size().eq(3).all()


def test_travel_time_table_applies_formula_and_fallback():
    cand = pd.DataFrame({"origin": [1, 1, 1], "rank": [0, 1, 2], "dest": [1, 2, 3], "dist_km": [0.0, 1.0, 2.0]})
    speed = pd.DataFrame({"hour": [8], "workday": [True], "km_per_min": [0.25]})
    detour = pd.DataFrame({"origin": [1], "dest": [2], "detour": [1.5]})  # pair 1 -> 3 never travelled
    table = travel_time_table(cand, speed, detour).set_index("dest")
    assert table.loc[1, "tau_min"] == 0
    assert table.loc[2, "tau_min"] == 6  # 1.5 * 1 km / 0.25 km per min
    assert table.loc[3, "tau_min"] == 12  # falls back to the median detour (1.5)


def test_fit_travel_time_uses_trip_medians_in_fit_window():
    cfg = load_config()
    cand = pd.DataFrame({"origin": [1, 1], "rank": [0, 1], "dest": [1, 2], "dist_km": [0.0, 2.0]})
    start = datetime(2024, 4, 3, 0, 0)  # a Wednesday inside the train period
    rows = [
        {"pu_zone": 1, "do_zone": 2, "pickup_datetime": start + timedelta(days=d, hours=h),
         "dropoff_datetime": start + timedelta(days=d, hours=h, minutes=10), "trip_time": 600}
        for d in (0, 4) for h in range(24)  # Wednesday and Sunday cover both day types
    ]
    rows.append({**rows[0], "pickup_datetime": datetime(2024, 6, 3, 8), "dropoff_datetime": datetime(2024, 6, 3, 9),
                 "trip_time": 3600})  # test-period trip must be ignored
    con = duckdb.connect()
    con.register("trips", pd.DataFrame(rows))
    speed, detour = fit_travel_time(con, cfg, cand)
    assert len(speed) == 48
    assert speed["km_per_min"].tolist() == pytest.approx([0.2] * 48)
    assert detour["detour"].tolist() == pytest.approx([1.0])
