from datetime import date, datetime
from pathlib import Path

import pytest
import yaml

from rushhour.config import DEFAULT_CONFIG, load_config


@pytest.fixture
def settings():
    with open(DEFAULT_CONFIG, encoding="utf-8") as f:
        return yaml.safe_load(f)


def write(tmp_path: Path, settings: dict) -> Path:
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    return path


def test_default_config_loads():
    cfg = load_config()
    assert cfg.period("train").start == date(2024, 4, 1)
    assert cfg.period("test").end == date(2024, 6, 30)
    assert [s.name for s in cfg.segments] == ["night", "am_rush", "midday", "pm_rush", "evening"]
    assert [s.name for s in cfg.segments if s.group == "rush"] == ["am_rush", "pm_rush"]
    assert cfg.data_dir("raw") == cfg.data_root / "raw"


def test_workdays_exclude_weekends_and_holidays():
    cfg = load_config()
    assert cfg.is_workday(date(2024, 5, 28))
    assert not cfg.is_workday(date(2024, 5, 27))  # Memorial Day
    assert not cfg.is_workday(date(2024, 6, 19))  # Juneteenth
    assert not cfg.is_workday(date(2024, 6, 1))  # Saturday


@pytest.mark.parametrize(
    "moment, segment",
    [
        (datetime(2024, 5, 28, 7, 0), "am_rush"),
        (datetime(2024, 5, 28, 8, 30), "am_rush"),
        (datetime(2024, 5, 28, 9, 0), "midday"),
        (datetime(2024, 5, 28, 18, 30), "pm_rush"),
        (datetime(2024, 5, 28, 23, 30), "evening"),
        (datetime(2024, 5, 28, 0, 0), "night"),
        (datetime(2024, 5, 27, 8, 0), "weekend"),  # Memorial Day
        (datetime(2024, 6, 1, 17, 30), "weekend"),  # Saturday
    ],
)
def test_segment_of(moment, segment):
    assert load_config().segment_of(moment) == segment


def test_segments_with_gap_rejected(tmp_path, settings):
    settings["time"]["segments"]["midday"]["start"] = "10:00"
    with pytest.raises(ValueError, match="tile the day"):
        load_config(write(tmp_path, settings))


def test_month_urls_cover_all_months():
    urls = load_config().month_urls()
    assert list(urls) == ["2024-03", "2024-04", "2024-05", "2024-06"]
    assert urls["2024-04"].endswith("/fhvhv_tripdata_2024-04.parquet")


def test_env_overrides_data_root(monkeypatch, tmp_path):
    monkeypatch.setenv("RUSHHOUR_DATA_ROOT", str(tmp_path))
    assert load_config().data_dir("processed") == tmp_path / "processed"


def test_overlapping_periods_rejected(tmp_path, settings):
    settings["period"]["val"]["start"] = date(2024, 5, 15)
    with pytest.raises(ValueError, match="contiguous"):
        load_config(write(tmp_path, settings))


def test_missing_month_rejected(tmp_path, settings):
    settings["source"]["months"].remove("2024-05")
    with pytest.raises(ValueError, match="does not cover"):
        load_config(write(tmp_path, settings))
