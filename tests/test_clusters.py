import numpy as np
import pandas as pd
import pytest

from rushhour import load_config
from rushhour.clusters import cluster_features, fit_clusters, shuffled, zone_profiles

CFG = load_config()
START, END = pd.Timestamp("2024-04-08"), pd.Timestamp("2024-04-15")  # Monday to Monday: 5 workdays, 2 weekend days


def ev(rows):
    return pd.DataFrame(rows, columns=["zone_id", "minute", "requests", "dropoffs"])


def profiles_of(rows, zones=(1, 2)):
    return zone_profiles(ev(rows), list(zones), START, END, CFG.is_workday, 30)


def test_profile_is_a_per_day_mean_z_scored_within_the_zone():
    raw = zone_profiles(ev([(1, pd.Timestamp("2024-04-09 08:10"), 10, 0)]), [1], START, END, CFG.is_workday, 30)
    assert raw.shape == (1, 96)
    assert raw.loc[1].mean() == pytest.approx(0) and raw.loc[1].std() == pytest.approx(1)
    # zone 1 is 10x busier than zone 2 with the same shape, so their z-profiles match
    p = profiles_of([(1, pd.Timestamp("2024-04-09 08:10"), 10, 0), (2, pd.Timestamp("2024-04-09 08:10"), 1, 0)])
    assert np.allclose(p.loc[1], p.loc[2])
    assert p.loc[1].idxmax() == (True, 16)  # workday, slot 08:00-08:30


def test_clusters_split_morning_and_evening_zones_and_shuffle_keeps_sizes():
    rows = [(z, pd.Timestamp(f"2024-04-{d:02d} {h}"), 5, 0) for z, h in [(1, "08:00"), (2, "08:00"), (3, "18:00"), (4, "18:00")]
            for d in range(8, 13)]
    labels, silhouette = fit_clusters(profiles_of(rows, zones=(1, 2, 3, 4)), [2], seed=0)
    assert labels[2][1] == labels[2][2] != labels[2][3] == labels[2][4]
    assert silhouette[2] > 0.9
    assert sorted(shuffled(labels[2], seed=1).value_counts()) == [2, 2]


def test_cluster_features_use_the_arrival_slot_and_day_type():
    p = profiles_of([(1, pd.Timestamp("2024-04-09 08:40"), 5, 0), (2, pd.Timestamp("2024-04-09 18:00"), 5, 0)])
    labels = pd.Series({1: 0, 2: 1})
    # decision at 08:20 on a Tuesday; staying in zone 1 arrives at 08:20 (slot 16), moving to it from zone 2 at 08:35 (slot 17)
    rows = pd.DataFrame({"origin": [1, 2], "dest": [1, 1], "t": pd.Timestamp("2024-04-09 08:20"), "tau_min": [0, 15]})
    out = cluster_features(rows, labels, p, CFG)
    assert out["same_cluster"].tolist() == [True, False]
    assert out["origin_cluster"].tolist() == [0, 1]
    assert out["cluster_profile_net"][0] == pytest.approx(p.loc[1, (True, 16)])
    assert out["cluster_profile_net"][1] == pytest.approx(p.loc[1, (True, 17)])
