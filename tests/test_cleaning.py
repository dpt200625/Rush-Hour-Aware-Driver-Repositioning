from datetime import datetime, timedelta

import duckdb
import pandas as pd
import pytest

from rushhour.cleaning import clean_select, drop_rules, waterfall, write_clean_trips

ZONES = [1, 2, 3]
T0 = datetime(2024, 4, 10, 17, 0)


def trip(request_min=0, pickup_min=5, dropoff_min=20, pu=1, do=2, trip_time=900, month="2024-04", **kw):
    row = {
        "hvfhs_license_num": "HV0003",
        "request_datetime": T0 + timedelta(minutes=request_min),
        "pickup_datetime": T0 + timedelta(minutes=pickup_min),
        "dropoff_datetime": T0 + timedelta(minutes=dropoff_min),
        "PULocationID": pu,
        "DOLocationID": do,
        "trip_miles": 2.0,
        "trip_time": trip_time,
        "source_month": month,
    }
    return row | kw


@pytest.fixture
def con():
    rows = [
        trip(),  # valid
        trip(),  # exact duplicate of the first row
        trip(month="2024-03"),  # pickup outside its file month
        trip(dropoff_min=5, trip_time=0),  # zero duration
        trip(pu=265, do=264),  # no NYC zone at either end
        trip(do=265),  # valid trip ending outside NYC
        trip(request_min=8),  # request after pickup
        trip(hvfhs_license_num="HV0005", trip_time=700),
    ]
    con = duckdb.connect()
    raw = pd.DataFrame(rows)
    con.register("raw_trips", raw)
    return con


def test_waterfall_charges_each_row_once(con):
    table = waterfall(con, drop_rules(ZONES)).set_index("rule")
    assert table["rows_removed"].to_dict() == {
        "pickup_outside_file_month": 1,
        "nonpositive_duration": 1,
        "request_after_pickup": 1,
        "no_nyc_zone": 1,
        "exact_duplicate": 1,
    }
    assert table["rows_remaining"].iloc[-1] == 3


def test_clean_select_keeps_valid_trips_and_nulls_unknown_zones(con):
    clean = con.sql(clean_select(ZONES)).df()
    assert len(clean) == 3
    assert set(clean["provider"]) == {"Uber", "Lyft"}
    assert clean["do_zone"].isna().sum() == 1  # zone 265 -> NULL, trip kept
    assert (clean["request_datetime"] <= clean["pickup_datetime"]).all()


def test_write_clean_trips_sorted_by_pickup(con, tmp_path):
    path = write_clean_trips(con, ZONES, tmp_path / "clean.parquet")
    out = pd.read_parquet(path)
    assert len(out) == 3
    assert out["pickup_datetime"].is_monotonic_increasing
