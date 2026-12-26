"""Serving one decision time must give the scores of the evaluated batch run, and must not see the future."""
import joblib
import numpy as np
import pandas as pd
import pytest

from rushhour.adapter import K
from rushhour.aggregate import approach_file, events_file
from rushhour.bundle import bundle_files
from rushhour.config import july_config, load_config
from rushhour.features import modelling_table_file
from rushhour.flow import DAY, City, flow_features, head_inputs
from rushhour.labels import EventIndex
from rushhour.model import TIE_BREAK, model_file, rank_zones
from rushhour.train import read_rows

JULY = july_config(load_config())
TIMES = pd.to_datetime(["2024-07-03 08:00", "2024-07-04 18:30", "2024-07-31 21:00"])


def small_city(days: int = 31) -> City:
    """Random counts for 4 zones, long enough to have 28 days of history."""
    rng, start = np.random.default_rng(0), pd.Timestamp("2024-06-01")
    times = pd.date_range(start, periods=days * DAY, freq="30min")
    minutes = pd.date_range(start, periods=days * 1440, freq="min").repeat(4)
    events = pd.DataFrame({"zone_id": np.tile([1, 2, 3, 4], days * 1440), "minute": minutes,
                           "requests": rng.poisson(0.3, len(minutes)), "dropoffs": rng.poisson(0.3, len(minutes))})
    offsets = np.arange(0, 71, 5)
    cum = rng.random((len(times), 4, len(offsets))).cumsum(-1)
    workday = np.array([JULY.is_workday(t.date()) for t in times])
    return City(times, np.array([1, 2, 3, 4]), workday, offsets, cum, EventIndex(events, [1, 2, 3, 4], start, start + pd.Timedelta(days=days)), np.full((4, 4), 0.25))


def test_one_decision_time_has_the_same_inputs_as_the_whole_month():
    city, t = small_city(), pd.Timestamp("2024-06-30 17:30")
    rows = pd.DataFrame({"t": t, "dest": [1, 2, 3, 4], "tau_min": [0, 4, 9, 17], "dest_hist_net": 0.0})
    pd.testing.assert_frame_equal(flow_features(rows, city), flow_features(rows, city.at(t)))
    np.testing.assert_allclose(head_inputs(city)[0][:, city.times.get_loc(t)], head_inputs(city.at(t))[0][:, -1])


def test_a_time_without_enough_history_is_refused():
    with pytest.raises(ValueError, match="28 days"):
        small_city().at(pd.Timestamp("2024-06-28 23:30"))


@pytest.fixture(scope="module")
def july():
    if not all(file.exists() for file in [*bundle_files(JULY), modelling_table_file(JULY)]):
        pytest.skip("July data or the trained model is missing")
    return {"model": joblib.load(model_file(JULY)), "events": pd.read_parquet(events_file(JULY)), "approach": pd.read_parquet(approach_file(JULY)),
            "travel_time": pd.read_parquet(JULY.data_dir("processed") / "candidate_travel_time.parquet")}


def ranked(july: dict, events: pd.DataFrame, t: pd.Timestamp) -> pd.DataFrame:
    city = City.load(JULY, end="2024-08-01", events=events)
    return rank_zones(july["model"], city, july["approach"], july["travel_time"], JULY, t)


def test_served_ranking_matches_the_batch_scores(july):
    rows = read_rows(modelling_table_file(JULY), ["test", "july"], JULY)
    city = City.load(JULY, end="2024-08-01", events=july["events"])
    batch = rows[rows["t"].isin(TIMES)].sort_values(["state_id", *TIE_BREAK], ignore_index=True)
    batch["score"] = july["model"].score(batch, city, JULY)
    for t in TIMES:
        served = rank_zones(july["model"], city, july["approach"], july["travel_time"], JULY, t)
        assert served.groupby("origin").size().eq(K).all()
        both = served.merge(batch[batch["t"] == t], on=["origin", "dest"], suffixes=("", "_batch"))
        assert len(both) == (batch["t"] == t).sum() > 60 * K
        np.testing.assert_allclose(both["score"], both["score_batch"], atol=1e-4)
        np.testing.assert_array_equal(both["net"], both["net_batch"])


def test_served_ranking_does_not_use_the_future(july):
    t, events = TIMES[0], july["events"]
    full, cut = ranked(july, events, t), ranked(july, events[events["minute"] < t], t)
    inputs = ["origin", "dest", "tau_min", "score"]
    pd.testing.assert_frame_equal(full[inputs], cut[inputs])
    assert not full["net"].equals(cut["net"])
