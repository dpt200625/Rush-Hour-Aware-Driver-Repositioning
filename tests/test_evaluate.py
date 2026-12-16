import numpy as np
import pandas as pd
import pytest

from rushhour.evaluate import day_bootstrap, state_metrics
from rushhour.labels import is_best

DAY = pd.Timestamp("2024-05-16 08:00")


def view(rows):
    """rows: (state_id, dest, tau_min, net) -> a candidate view with the label column."""
    v = pd.DataFrame(rows, columns=["state_id", "dest", "tau_min", "net"]).assign(t=DAY, segment="am_rush")
    return v.assign(best_net=is_best(v, "net"))


def test_pick_follows_the_label_tie_break():
    # zones 1 and 2 tie on score; the shorter trip (zone 1) wins, but the label is zone 2
    m = state_metrics(view([(0, 1, 0, 2), (0, 2, 5, 5), (0, 3, 10, 0)]), [1.0, 1.0, 0.0]).iloc[0]
    assert (m["hit"], m["regret"], m["tau_min"], m["tied"]) == (False, 3, 0, True)
    dcg = np.log1p(2) + np.log1p(5) / np.log2(3)
    ideal = np.log1p(5) + np.log1p(2) / np.log2(3)
    assert m["ndcg"] == pytest.approx(dcg / ideal)


def test_missing_scores_rank_last_and_ndcg_skips_states_without_a_positive():
    m = state_metrics(view([(0, 1, 0, -1), (0, 2, 5, 0)]), [np.nan, 0.0]).iloc[0]
    assert (m["hit"], m["tied"], m["tau_min"]) == (True, False, 5)
    assert np.isnan(m["ndcg"])


def test_ndcg_counts_only_the_top_k():
    rows = [(0, z, z, net) for z, net in zip(range(1, 6), [0, 0, 0, 0, 9])]
    assert state_metrics(view(rows), [5, 4, 3, 2, 1], k=3).iloc[0]["ndcg"] == 0
    assert state_metrics(view(rows), [5, 4, 3, 2, 1], k=5).iloc[0]["ndcg"] > 0


def test_day_bootstrap_is_paired_and_reproducible():
    days = pd.to_datetime(["2024-05-16", "2024-05-17", "2024-05-18"]).repeat(2)
    a = pd.DataFrame({"t": days, "hit": [1, 1, 0, 0, 1, 0]})
    b = a.assign(hit=1 - a["hit"])
    boot = day_bootstrap({"a": a, "b": b}, n=200, seed=0)
    assert boot.shape == (200, 2)
    assert np.allclose(boot["a"] + boot["b"], 1)  # same days drawn for both models
    assert boot.equals(day_bootstrap({"a": a, "b": b}, n=200, seed=0))
    with pytest.raises(ValueError, match="same days"):
        day_bootstrap({"a": a, "b": b.iloc[:4]})
