"""Per-state ranking metrics and a paired day-block bootstrap.

A model scores every candidate of a decision state; its pick is the top score, ties going to the
shorter trip, then the lower zone id (the label's own rule). Missing scores rank last.
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

METRICS_SQL = """
WITH ranked AS (
    SELECT *,
        ROW_NUMBER() OVER (PARTITION BY state_id ORDER BY score DESC, tau_min, dest) AS pos,
        ROW_NUMBER() OVER (PARTITION BY state_id ORDER BY {target} DESC, tau_min, dest) AS ideal_pos,
        MAX(score) OVER (PARTITION BY state_id) AS top_score,
        MAX({target}) OVER (PARTITION BY state_id) AS best_value,
        LN(1 + GREATEST({target}, 0)) AS gain
    FROM rows
)
SELECT
    state_id,
    ANY_VALUE(t) AS t,
    ANY_VALUE(segment) AS segment,
    BOOL_OR(pos = 1 AND label) AS hit,
    SUM(gain / LOG2(pos + 1)) FILTER (WHERE pos <= {k})
        / NULLIF(SUM(gain / LOG2(ideal_pos + 1)) FILTER (WHERE ideal_pos <= {k}), 0) AS ndcg,
    MAX(best_value) - MAX({target}) FILTER (WHERE pos = 1) AS regret,
    MAX(tau_min) FILTER (WHERE pos = 1) AS tau_min,
    COUNT(*) FILTER (WHERE score = top_score) > 1 AS tied
FROM ranked
GROUP BY state_id
ORDER BY state_id
"""


def state_metrics(view: pd.DataFrame, score, k: int = 3, target: str = "net") -> pd.DataFrame:
    """One row per state: hit (the pick is the label), NDCG@k, regret, tau of the pick, tied top score.

    NDCG gain is log1p(max(target, 0)); it is NaN for states with no positive candidate (no ideal ranking).
    """
    score = np.asarray(score, dtype="float64")
    rows = view[["state_id", "t", "segment", "dest", "tau_min", target]].assign(
        label=view[f"best_{target}"].to_numpy(), score=np.where(np.isnan(score), -np.inf, score)
    )
    with duckdb.connect() as con:
        con.register("rows", rows)
        return con.sql(METRICS_SQL.format(target=target, k=k)).df()


def day_bootstrap(metrics: dict[str, pd.DataFrame], column: str = "hit", n: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Mean of `column` over days drawn with replacement, the same days for every model (paired).

    Returns n resamples x models. NaN values (NDCG of states with no positive candidate) are skipped.
    """
    per_day = {name: m.groupby(m["t"].dt.date)[column].agg(["sum", "count"]) for name, m in metrics.items()}
    days = next(iter(per_day.values())).index
    if any(not d.index.equals(days) for d in per_day.values()):
        raise ValueError("every model must cover the same days")
    picks = np.random.default_rng(seed).integers(0, len(days), size=(n, len(days)))
    return pd.DataFrame(
        {name: d["sum"].to_numpy()[picks].sum(axis=1) / d["count"].to_numpy()[picks].sum(axis=1) for name, d in per_day.items()}
    )
