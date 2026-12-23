"""Checks: the adapter's calculus, no use of labels before they exist, and no use of the future in the inputs."""
import numpy as np
import pandas as pd
import pytest

from rushhour import load_config
from rushhour.adapter import _grad_hess, _softmax, run_online
from rushhour.aggregate import events_file
from rushhour.flow import DAY, City, flow_features, same_type_mean
from rushhour.head import fit_head, head_net
from rushhour.inflight import expected_dropoffs, fit_durations, open_trips

CFG = load_config()
HAS_DATA = (CFG.data_dir("processed") / "inflight.npz").exists()


def _problem(seed=0, n=300, d=3):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 8, d))
    y = (x @ np.array([1.0, -0.5, 0.2]) + rng.gumbel(size=(n, 8))).argmax(1)
    t = np.datetime64("2024-05-01") + np.repeat(np.arange(n // 10), 10) * np.timedelta64(30, "m")
    return x, y, t, t + np.timedelta64(45, "m")


def test_gradient_and_hessian_match_finite_differences():
    x, y, *_ = _problem()
    theta, eps = np.array([0.3, 0.1, -0.2]), 1e-5
    loss = lambda th: -np.log(_softmax(x @ th)[np.arange(len(y)), y]).sum()
    g, h = _grad_hess(x, y, theta)
    for i, e in enumerate(np.eye(3) * eps):
        assert g[i] == pytest.approx((loss(theta + e) - loss(theta - e)) / (2 * eps), rel=1e-4)
        np.testing.assert_allclose(h[i], (_grad_hess(x, y, theta + e)[0] - _grad_hess(x, y, theta - e)[0]) / (2 * eps), rtol=1e-4)


def test_online_scores_ignore_labels_that_are_not_ready():
    x, y, t, ready = _problem()
    now = t[150]
    changed = np.where(ready > now, (y + 1) % 8, y)
    run = lambda labels: run_online(x, labels, t, ready, np.zeros(3), np.eye(3), 0.98)[0]
    np.testing.assert_array_equal(run(y)[t <= now], run(changed)[t <= now])
    assert not np.array_equal(run(y), run(changed))


def test_same_type_mean_uses_only_matching_past_days():
    work = np.repeat(np.arange(40) % 7 < 5, DAY)
    x = np.repeat(np.arange(40.0), DAY)[:, None]
    past = [d for d in range(2, 30) if (d % 7 < 5) == (30 % 7 < 5)]
    assert same_type_mean(x, work)[30 * DAY, 0] == pytest.approx(np.mean(past))


@pytest.mark.skipif(not HAS_DATA, reason="processed data not built")
def test_inputs_do_not_change_when_the_future_does():
    """Remove every request, pickup and drop-off time from t on: the inputs at t must stay the same."""
    t = pd.Timestamp("2024-05-22 18:00")
    con, end = open_trips(CFG), t + pd.Timedelta(minutes=30)
    zones = np.load(CFG.data_dir("processed") / "inflight.npz")["zones"].tolist()
    con.execute(f"""CREATE TEMP VIEW known AS SELECT * REPLACE (
        CASE WHEN pickup_datetime < '{t}' THEN pickup_datetime ELSE TIMESTAMP '{t}' + INTERVAL 5 HOUR END AS pickup_datetime,
        CASE WHEN dropoff_datetime < '{t}' THEN dropoff_datetime ELSE TIMESTAMP '{t}' + INTERVAL 6 HOUR END AS dropoff_datetime)
        FROM trips WHERE request_datetime < '{t}'""")
    model = fit_durations(con, zones, "2024-05-01", "2024-05-09")
    start = t - pd.Timedelta(days=1)
    times, full = expected_dropoffs(con, model, zones, start, end)
    _, known = expected_dropoffs(con, model, zones, start, end, source="known")
    np.testing.assert_allclose(full[times == t], known[times == t], rtol=1e-9)
    assert full[times == t][..., -1].sum() > 1000

    rows = pd.DataFrame({"t": t, "dest": np.repeat(zones, 3), "tau_min": np.tile([0, 7, 18], len(zones)), "dest_hist_net": 0.0})
    events = pd.read_parquet(events_file(CFG))
    whole, cut = City.load(CFG), City.load(CFG, end=end, events=events[events["minute"] < t])
    pd.testing.assert_frame_equal(flow_features(rows, whole), flow_features(rows, cut))
    booster = fit_head(City.load(CFG, end="2024-05-01"), "2024-04-01", "2024-04-15")
    np.testing.assert_allclose(head_net(booster, whole, rows), head_net(booster, cut, rows), rtol=1e-6)
