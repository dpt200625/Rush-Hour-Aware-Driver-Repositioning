"""Load the YAML experiment config, resolve data paths and validate the time partitions."""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"
DATA_ROOT_ENV = "RUSHHOUR_DATA_ROOT"
PARTITIONS = ("warmup", "train", "val", "test")
DATA_STAGES = ("raw", "interim", "processed", "tmp")
SEGMENT_GROUPS = ("rush", "normal")
WEEKEND = "weekend"  # segment of every non-workday
DAY_MINUTES = 24 * 60


@dataclass(frozen=True)
class Period:
    start: date
    end: date  # inclusive

    def __contains__(self, day: date) -> bool:
        return self.start <= day <= self.end


@dataclass(frozen=True)
class Segment:
    """A block of workday time, in minutes after midnight."""

    name: str
    group: str  # "rush" or "normal"
    start: int
    end: int  # exclusive

    def __contains__(self, minute: int) -> bool:
        return self.start <= minute < self.end


def _minute_of_day(hhmm: str) -> int:
    hours, minutes = map(int, hhmm.split(":"))
    return hours * 60 + minutes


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

    @property
    def segments(self) -> list[Segment]:
        """Workday segments ordered by start time."""
        blocks = [
            Segment(name, s["group"], _minute_of_day(s["start"]), _minute_of_day(s["end"]))
            for name, s in self.settings["time"]["segments"].items()
        ]
        return sorted(blocks, key=lambda s: s.start)

    def is_workday(self, day: date) -> bool:
        return day.weekday() < 5 and day not in self.holidays

    def segment_of(self, moment: datetime) -> str:
        """Evaluation segment of a decision time: a workday block name, or "weekend"."""
        if not self.is_workday(moment.date()):
            return WEEKEND
        minute = moment.hour * 60 + moment.minute
        return next(s.name for s in self.segments if minute in s)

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

    segments = cfg.segments
    edges = [0] + [s.end for s in segments]
    if [s.start for s in segments] != edges[:-1] or edges[-1] != DAY_MINUTES:
        raise ValueError("time.segments must tile the day from 00:00 to 24:00 without gaps or overlaps")
    for seg in segments:
        if seg.end <= seg.start or seg.group not in SEGMENT_GROUPS:
            raise ValueError(f"segment {seg.name!r} needs end > start and a group in {SEGMENT_GROUPS}")

    label = cfg["label"]
    if label["variant"] not in ("raw", "net") or not set(label.get("sensitivity", [])) <= {"raw", "net"}:
        raise ValueError("label.variant and label.sensitivity must use 'raw' or 'net'")
    if cfg["task"]["primary"] not in ("classification", "regression"):
        raise ValueError("task.primary must be 'classification' or 'regression'")


def load_config(path: str | Path | None = None) -> Config:
    """Load a config file (default: configs/default.yaml). RUSHHOUR_DATA_ROOT overrides paths.data_root."""
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as f:
        settings = yaml.safe_load(f)
    data_root = Path(os.environ.get(DATA_ROOT_ENV) or settings["paths"]["data_root"])
    cfg = Config(data_root=data_root, settings=settings)
    _validate(cfg)
    return cfg


def july_config(base: Config) -> Config:
    """The same settings with June 2024 as warm-up and July as the test month, stored under <data_root>/july."""
    s = copy.deepcopy(base.settings)
    s["source"]["months"] = ["2024-06", "2024-07"]
    s["paths"] |= {"interim": "july/interim", "processed": "july/processed"}
    s["period"] = {"warmup": {"start": date(2024, 6, 1), "end": date(2024, 6, 30)},
                   "test": {"start": date(2024, 7, 1), "end": date(2024, 7, 31)},
                   "holidays": [date(2024, 6, 19), date(2024, 7, 4)]}
    s["compute"]["duckdb_memory_limit"] = "2GB"
    return Config(base.data_root, s)
