"""Shared by all experiments: data, the final method, statistics and result files.

Every experiment prints its tables and saves them under reports/p7_experiments/tables.
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sota"))

from rushhour.adapter import K, _grad_hess, _softmax, design, fit  # noqa: E402,F401
from rushhour.flow import FLOW, City, flow_features  # noqa: E402
from rushhour.head import fit_head, head_net  # noqa: E402
from july import B3, B4, END, JULY, KEY, NEW, RANKER, START  # noqa: E402
from run import FULL, P, candidates, cfg, labels  # noqa: E402,F401

TABLES = ROOT / "reports" / "p7_experiments" / "tables"
CACHE = cfg.data_root / "experiments"
SEED, HEAD_END = 42, "2024-05-09"


def cached(name: str, build):
    """Build an intermediate result once and keep it in <data_root>/experiments."""
    path = CACHE / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(build(), path)
    return joblib.load(path)


# --- data and method ---------------------------------------------------------------------------

def city(month: str) -> City:
    return City.load(JULY, end=END) if month == "july" else City.load(cfg)


def head() -> xgb.Booster:
    return cached("head.joblib", lambda: fit_head(city("june"), "2024-04-01", HEAD_END))


def rows(split: str) -> pd.DataFrame:
    """Candidate rows of `calib` (16-31 May), `june` or `july` with every baseline score and adapter input."""
    def build() -> pd.DataFrame:
        if split == "july":
            s = pd.read_parquet(NEW / "scores_boosted.parquet").merge(pd.read_parquet(NEW / "scores_forest.parquet"), on=KEY)
            s = s.merge(pd.read_parquet(NEW / "scores_retrained.parquet"), on=KEY)
            out = candidates(NEW / "modelling_table.parquet", START, END, s.rename(columns={RANKER: "frozen"}))
        elif split == "june":
            s = pd.read_parquet(P / "scores_test.parquet", columns=[*KEY, B3, B4, RANKER])
            s = s.merge(pd.read_parquet(P / "retrained_test.parquet"), on=KEY)
            out = candidates(P / "modelling_table_final.parquet", "2024-06-01", "2024-07-01", s.rename(columns={RANKER: "frozen"}))
        else:
            s = pd.read_parquet(P / "scores_val_p5.parquet", columns=[*KEY, RANKER]).rename(columns={RANKER: "frozen"})
            out = candidates(P / "modelling_table.parquet", "2024-05-16", "2024-06-01", s)
        where = city(split)
        out[FLOW] = flow_features(out, where)
        out["head"] = head_net(head(), where, out)
        return out
    return cached(f"rows_{split}.joblib", build)


def weights(calib: pd.DataFrame, terms: list[str] = FULL, ranker: bool = True) -> np.ndarray:
    return fit(design(calib, calib["frozen"] * ranker, terms), labels(calib)[0])[0]


def score(data: pd.DataFrame, theta: np.ndarray, terms: list[str] = FULL, ranker: bool = True) -> np.ndarray:
    return (design(data, data["frozen"] * ranker, terms) @ theta).ravel()


def hits(data: pd.DataFrame, s) -> np.ndarray:
    """1 where the top score is the best candidate. Rows are in tie-break order, so the first maximum wins."""
    pick = lambda x: np.nan_to_num(np.asarray(x, "float64"), nan=-np.inf).reshape(-1, K).argmax(1)
    return (pick(s) == pick(data["net"])).astype("float64")


def regret(data: pd.DataFrame, s) -> np.ndarray:
    net = data["net"].to_numpy("float64").reshape(-1, K)
    return net.max(1) - net[np.arange(len(net)), np.asarray(s, "float64").reshape(-1, K).argmax(1)]


def days(data: pd.DataFrame) -> np.ndarray:
    return data["t"].dt.normalize().to_numpy()[::K]


# --- statistics --------------------------------------------------------------------------------

def _by_day(values, day):
    codes, _ = pd.factorize(np.asarray(day), sort=True)
    return np.bincount(codes, values), np.bincount(codes)


def boot(values, day, n: int = 1000) -> np.ndarray:
    """Mean of `values` over resampled days; the same seed gives the same days, so runs stay paired."""
    total, count = _by_day(values, day)
    pick = np.random.default_rng(SEED).integers(0, len(total), (n, len(total)))
    return total[pick].sum(1) / count[pick].sum(1)


def ci(sample) -> dict:
    low, high = np.quantile(sample, [0.025, 0.975])
    return {"low": low, "high": high}


def compare(a, b, day, unit: float = 100) -> dict:
    """a - b with its 95 % day-bootstrap interval and a two-sided sign-flip p-value over days."""
    d = (np.asarray(a, "float64") - np.asarray(b, "float64")) * unit
    total, _ = _by_day(d, day)
    flips = np.random.default_rng(SEED).choice([-1.0, 1.0], (10_000, len(total)))
    p = (1 + (np.abs(flips @ total) >= abs(total.sum()) - 1e-9).sum()) / 10_001
    return {"diff": d.mean(), **ci(boot(d, day)), "p": p}


def holm(p) -> np.ndarray:
    p = np.asarray(p, "float64")
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)).clip(max=1)
    return adjusted[np.argsort(order)]


# --- results -----------------------------------------------------------------------------------

def save(name: str, table: pd.DataFrame, digits: int = 3) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    table.round(digits).to_csv(TABLES / f"{name}.csv", index=False)
    print(f"\n{name}\n{table.round(digits).to_string(index=False)}", flush=True)


def primary(exp: str, effect: str, value: float, low: float, high: float, p: float, supported: bool) -> None:
    """Record the primary result of one experiment; Holm is applied in summary.py once all are in."""
    save(f"{exp}_primary", pd.DataFrame([{"exp": exp, "effect": effect, "value": value, "low": low, "high": high,
                                          "p": p, "supported": supported}]), digits=5)
