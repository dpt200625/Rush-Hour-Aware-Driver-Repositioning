import numpy as np
import pandas as pd

from rushhour.labels import EventIndex, arrival_targets, decision_states, is_best

START = pd.Timestamp("2024-04-10 16:00")


def events(rows):
    return pd.DataFrame(rows, columns=["zone_id", "minute", "requests", "dropoffs"]).assign(
        minute=lambda d: START + pd.to_timedelta(d["minute"], unit="min")
    )


def test_event_index_window_counts():
    index = EventIndex(events([(1, 0, 2, 1), (1, 5, 3, 0), (2, 5, 1, 4)]), [1, 2], START, START + pd.Timedelta(hours=2))
    assert index.count("requests", [1, 1, 2], np.array([0, 1, 0]), 6).tolist() == [5, 3, 1]
    assert index.count("dropoffs", [2], np.array([5]), 1).tolist() == [4]


def test_event_index_accepts_the_events_in_parts():
    ev, end = events([(1, 0, 2, 1), (3, 1, 9, 9), (1, 5, 3, 0), (2, 5, 1, 4), (2, 500, 7, 7)]), START + pd.Timedelta(hours=2)
    whole, parts = EventIndex(ev, [1, 2], START, end), EventIndex((ev.iloc[i:i + 2] for i in (0, 2, 4)), [1, 2], START, end)
    assert all((whole.cum[kind] == parts.cum[kind]).all() for kind in whole.cum)


def test_decision_states_need_a_dropoff_in_the_previous_bin():
    ev = events([(1, 10, 0, 1), (2, 70, 0, 2)])
    index = EventIndex(ev, [1, 2], START, START + pd.Timedelta(hours=3))
    states = decision_states(index, START, START + pd.Timedelta(hours=3), 30, lambda d: True)
    assert list(zip(states.origin, states.t.dt.strftime("%H:%M"))) == [(1, "16:30"), (2, "17:30")]
    assert states["dropoffs_before"].tolist() == [1, 2]


def test_arrival_targets_shift_by_tau_and_drop_incomplete_states():
    # state at 16:30 in zone 1; zone 2 is 10 minutes away
    ev = events([(1, 10, 0, 1), (1, 35, 4, 1), (2, 45, 5, 3), (2, 69, 9, 0), (2, 70, 50, 0)])  # 17:10 is outside
    index = EventIndex(ev, [1, 2], START, START + pd.Timedelta(minutes=80))
    states = decision_states(index, START, START + pd.Timedelta(hours=1), 30, lambda d: True)
    tt = pd.DataFrame({"origin": [1, 1], "rank": [0, 1], "dest": [1, 2], "dist_km": [0.0, 1.0],
                       "hour": [16, 16], "workday": [True, True], "tau_min": [0, 10]})
    targets = arrival_targets(index, states, tt, k=1, window=30).set_index("dest")
    assert targets.loc[1, ["raw", "net"]].tolist() == [4, 3]  # window 16:30-17:00 in zone 1
    assert targets.loc[2, ["raw", "net"]].tolist() == [14, 11]  # window 16:40-17:10 in zone 2

    short = EventIndex(ev, [1, 2], START, START + pd.Timedelta(minutes=65))
    assert arrival_targets(short, states, tt, k=1, window=30).empty  # zone 2 window ends past 17:05


def test_is_best_breaks_ties_by_tau_then_zone():
    targets = pd.DataFrame({"state_id": [0, 0, 0, 1, 1], "dest": [5, 3, 4, 1, 2], "tau_min": [0, 4, 4, 0, 3],
                            "net": [2, 7, 7, -1, -1]})
    assert targets[is_best(targets, "net")]["dest"].tolist() == [3, 1]
