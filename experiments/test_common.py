"""Checks of the shared statistics: python -m pytest experiments/test_common.py"""
import numpy as np
import pandas as pd
import pytest

from common import K, compare, hits, holm, regret
from rushhour.evaluate import state_metrics


def test_holm_matches_a_worked_example():
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])


def test_hits_and_regret_match_the_project_metric():
    """Ties included: small integer scores and counts."""
    rng = np.random.default_rng(0)
    n = 500
    rows = pd.DataFrame({"state_id": np.repeat(np.arange(n), K), "t": pd.Timestamp("2024-07-01"), "segment": "night", "dest": rng.permuted(np.tile(np.arange(K), (n, 1)), axis=1).ravel(),
                         "tau_min": rng.integers(0, 4, n * K), "net": rng.integers(-3, 4, n * K), "score": rng.integers(0, 3, n * K)})
    rows = rows.sort_values(["state_id", "tau_min", "dest"], ignore_index=True)
    rows["best_net"] = np.eye(K, dtype=bool)[rows["net"].to_numpy().reshape(-1, K).argmax(1)].ravel()
    expected = state_metrics(rows, rows["score"])
    np.testing.assert_array_equal(hits(rows, rows["score"]), expected["hit"].astype(float))
    np.testing.assert_array_equal(regret(rows, rows["score"]), expected["regret"])


def test_compare_finds_a_real_gap_and_not_a_missing_one():
    rng = np.random.default_rng(1)
    day, a = np.repeat(np.arange(30), 200), rng.random(6000) < 0.55
    b, same = rng.random(6000) < 0.50, rng.random(6000) < 0.55
    real, none = compare(a, b, day), compare(a, same, day)
    assert real["low"] > 0 and real["p"] < 0.01
    assert none["low"] < 0 < none["high"] and none["p"] > 0.05
    assert real["diff"] == pytest.approx(100 * (a.mean() - b.mean()))
