import numpy as np
import pandas as pd
import pytest

from rushhour import load_config
from rushhour.features import RELATIVE_V2, build_rows, candidate_view, feature_columns
from rushhour.labels import EventIndex, decision_states

CFG = load_config()
START, END = pd.Timestamp("2024-03-01"), pd.Timestamp("2024-04-11")
T = pd.Timestamp("2024-04-10 17:00")  # a Wednesday
MIN = pd.Timedelta(minutes=1)
STATE = (1, T - 5 * MIN, 0, 1)  # the drop-off that makes (zone 1, 17:00) a decision state
NO_APPROACH = pd.DataFrame({"zone_id": [], "bin_start": pd.to_datetime([]), "approach_min": [], "trips": []})
# zone 1 can stay or move to zone 2, 10 minutes away, at every hour and day type
TRAVEL = (
    pd.DataFrame({"origin": [1, 1], "rank": [0, 1], "dest": [1, 2], "dist_km": [0.0, 1.0], "tau_min": [0, 10]})
    .merge(pd.DataFrame({"hour": range(24)}), how="cross")
    .merge(pd.DataFrame({"workday": [True, False]}), how="cross")
)


def events(rows):
    return pd.DataFrame(rows, columns=["zone_id", "minute", "requests", "dropoffs"])


def rows_at(ev, approach=NO_APPROACH, start=START):
    index = EventIndex(ev, [1, 2], start, END)
    states = decision_states(index, T, T + 30 * MIN, 30, CFG.is_workday)
    return build_rows(index, states, approach, TRAVEL, CFG).set_index("dest")


def test_recent_counts_stop_before_t():
    ev = events([STATE, (2, T - MIN, 3, 1), (2, T - 40 * MIN, 5, 0), (2, T, 100, 100)])
    zone2 = rows_at(ev).loc[2]
    assert (zone2["dest_req_30"], zone2["dest_net_30"], zone2["dest_req_60"]) == (3, 2, 8)
    assert zone2["dest_net_trend"] == 2 - 5


def test_history_uses_the_arrival_window_on_same_type_days():
    # zone 2 is reached at 17:10, so its window on earlier days is 17:10-17:40
    ev = events([
        STATE,
        (2, pd.Timestamp("2024-04-09 17:20"), 4, 1),   # Tuesday, the latest workday
        (2, pd.Timestamp("2024-04-08 17:20"), 2, 0),   # Monday
        (2, pd.Timestamp("2024-04-07 17:20"), 50, 0),  # Sunday: other day type
        (2, pd.Timestamp("2024-04-09 17:45"), 9, 0),   # after the window
    ])
    zone2 = rows_at(ev).loc[2]
    workdays = 20  # the 28 days before 2024-04-10 hold four full weeks
    assert zone2["dest_prev_net"] == 3
    assert zone2["dest_hist_req"] == pytest.approx(6 / workdays)
    assert zone2["dest_hist_net"] == pytest.approx(5 / workdays)


def test_history_v2_weekday_recency_spread_and_neighbouring_windows():
    # zone 2 is reached at 17:10: window 17:10-17:40, before 16:40-17:10, after 17:40-18:10
    ev = events([
        STATE,
        (2, pd.Timestamp("2024-04-03 17:20"), 6, 1),  # Wednesday a week back: net 5
        (2, pd.Timestamp("2024-04-09 17:20"), 2, 0),  # Tuesday: net 2
        (2, pd.Timestamp("2024-04-09 17:00"), 0, 4),  # Tuesday, window before: net -4
        (2, pd.Timestamp("2024-04-09 17:50"), 3, 0),  # Tuesday, window after: net 3
    ])
    zone2 = rows_at(ev).loc[2]
    backs = [b for b in range(1, 29) if (T - pd.Timedelta(days=b)).day_of_week < 5]  # 20 workdays
    weight = {b: 0.5 ** ((b - 1) / CFG["features"]["history_half_life_days"]) for b in backs}
    mean = 7 / 20
    assert (zone2["dest_hist_dow_req"], zone2["dest_hist_dow_net"]) == (6 / 4, 5 / 4)  # 4 Wednesdays
    assert zone2["dest_hist_net_recent"] == pytest.approx((2 * weight[1] + 5 * weight[7]) / sum(weight.values()))
    assert zone2["dest_hist_net_std"] == pytest.approx(np.sqrt((25 + 4) / 20 - mean**2))
    assert (zone2["dest_hist_net_before"], zone2["dest_hist_net_after"]) == pytest.approx((-4 / 20, 3 / 20))


def test_approach_comes_from_the_bin_that_ends_at_t():
    approach = pd.DataFrame({"zone_id": [2, 2], "bin_start": [T - 30 * MIN, T], "approach_min": [2.5, 9.0], "trips": [7, 3]})
    rows = rows_at(events([STATE]), approach=approach)
    assert (rows.loc[2, "dest_approach"], rows.loc[2, "dest_approach_trips"]) == (2.5, 7)
    assert np.isnan(rows.loc[1, "dest_approach"])


def test_features_do_not_change_when_the_future_is_removed():
    rng = np.random.default_rng(0)
    n, minutes = 20_000, int((END - START) / MIN)
    ev = pd.concat([events([STATE]), pd.DataFrame({
        "zone_id": rng.integers(1, 3, n), "minute": START + rng.integers(0, minutes, n) * MIN,
        "requests": rng.integers(0, 4, n), "dropoffs": rng.integers(0, 4, n),
    })])
    bins = pd.date_range(START, END, freq="30min", inclusive="left")
    approach = pd.DataFrame({"zone_id": np.repeat([1, 2], len(bins)), "bin_start": np.tile(bins, 2)})
    approach = approach.assign(approach_min=rng.uniform(1, 9, len(approach)), trips=rng.integers(1, 50, len(approach)))

    full = rows_at(ev, approach)
    cut = rows_at(ev[ev["minute"] < T], approach[approach["bin_start"] + 30 * MIN <= T])
    features = [c for c in full.columns if c not in ("raw", "net")]
    pd.testing.assert_frame_equal(full[features], cut[features])
    assert not full[["raw", "net"]].equals(cut[["raw", "net"]])  # the labels do see the future


def test_history_must_fit_inside_the_event_index():
    with pytest.raises(ValueError, match="look back"):
        rows_at(events([STATE]), start=pd.Timestamp("2024-04-01"))


def test_candidate_view_recomputes_labels_and_comparisons_per_k():
    table = pd.DataFrame({
        "state_id": [0, 0, 0], "rank": [0, 1, 2], "dest": [5, 6, 7], "tau_min": [0, 3, 6],
        "raw": [1, 2, 9], "net": [1, 4, -2], "dest_net_30": [2, 5, 8], "dest_hist_net": [1.0, 3.0, 2.0],
    }).assign(**{col: [0, 1, 2] for col in RELATIVE_V2})
    k1 = candidate_view(table, CFG, k=1)
    assert "dest_prev_net_gap" in feature_columns(k1) and "dest_prev_net_gap" not in feature_columns(k1, v1=True)
    assert k1["best_raw"].tolist() == [False, True]  # zone 7 (raw 9) is outside K = 1
    assert (k1["dest_net_30_gap"].tolist(), k1["dest_net_30_rank"].tolist()) == ([-3, 0], [2, 1])
    k2 = candidate_view(table, CFG, k=2)
    assert k2["best_raw"].tolist() == [False, False, True]
    assert k2["dest_net_30_gap"].tolist() == [-6, -3, 0]
