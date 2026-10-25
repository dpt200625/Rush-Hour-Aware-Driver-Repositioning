"""Load the YAML experiment config, resolve data paths and validate the time partitions."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date, time, timedelta
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"
DATA_ROOT_ENV = "RUSHHOUR_DATA_ROOT"
PARTITIONS = ("warmup", "train", "val", "test")
DATA_STAGES = ("raw", "interim", "processed", "tmp")


@dataclass(frozen=True)
class Period:
    start: date
    end: date  # inclusive

    def __contains__(self, day: date) -> bool:
        return self.start <= day <= self.end


@dataclass(frozen=True)
class Segment:
    start: time
    end: time  # exclusive
    workdays_only: bool


@dataclass(frozen=True)
class Config:
    data_root: Path
    settings: dict[str, Any]

    def __getitem__(self, key: str) -> Any:
        return self.settings[key]

    def data_dir(self, stage: str) -> Path:
        if stage not in DATA_STAGES:
            raise KeyError(f"unknown data stage {stage!r}, expected one of {DATA_STAGES}")
        return self.data_root / self.settings["paths"][stage]

    def period(self, name: str) -> Period:
        p = self.settings["period"][name]
        return Period(p["start"], p["end"])

    @property
    def holidays(self) -> frozenset[date]:
        return frozenset(self.settings["period"].get("holidays", []))

    def segment(self, name: str) -> Segment:
        s = self.settings["time"]["segments"][name]
        return Segment(time.fromisoformat(s["start"]), time.fromisoformat(s["end"]), bool(s["workdays_only"]))

    def is_workday(self, day: date) -> bool:
        return day.weekday() < 5 and day not in self.holidays

    def month_urls(self) -> dict[str, str]:
        src = self.settings["source"]
        return {m: f"{src['base_url']}/{src['dataset']}_tripdata_{m}.parquet" for m in src["months"]}


def _validate(cfg: Config) -> None:
    periods = [cfg.period(name) for name in PARTITIONS]
    for name, p in zip(PARTITIONS, periods):
        if p.end < p.start:
            raise ValueError(f"period {name!r} ends before it starts")
    for (a, pa), (b, pb) in zip(zip(PARTITIONS, periods), zip(PARTITIONS[1:], periods[1:])):
        if pb.start != pa.end + timedelta(days=1):
            raise ValueError(f"periods {a!r} and {b!r} must be contiguous and non-overlapping")

    months = set(cfg["source"]["months"])
    day = periods[0].start
    while day <= periods[-1].end:
        if day.strftime("%Y-%m") not in months:
            raise ValueError(f"source.months does not cover {day.isoformat()}")
        day += timedelta(days=1)

    for h in cfg.holidays:
        if not any(h in p for p in periods):
            raise ValueError(f"holiday {h.isoformat()} lies outside all periods")

    for name in cfg["time"]["segments"]:
        seg = cfg.segment(name)
        if seg.end <= seg.start:
            raise ValueError(f"segment {name!r} must end after it starts")

    if cfg["label"]["variant"] not in ("raw", "net"):
        raise ValueError("label.variant must be 'raw' or 'net'")


def load_config(path: str | Path | None = None) -> Config:
    """Load a config file (default: configs/default.yaml). RUSHHOUR_DATA_ROOT overrides paths.data_root."""
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as f:
        settings = yaml.safe_load(f)
    data_root = Path(os.environ.get(DATA_ROOT_ENV) or settings["paths"]["data_root"])
    cfg = Config(data_root=data_root, settings=settings)
    _validate(cfg)
    return cfg
