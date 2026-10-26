import pytest

from rushhour.config import load_config
from rushhour.zones import US_FOOT_KM, zone_table

cfg = load_config()
pytestmark = pytest.mark.skipif(
    not (cfg.data_dir("raw") / "taxi_zone_lookup.csv").exists(), reason="raw zone files not downloaded"
)


def test_us_survey_foot_conversion():
    assert US_FOOT_KM == pytest.approx(0.3048006e-3)


def test_zone_table_has_all_mapped_zones():
    zones = zone_table(cfg)
    assert zones["zone_id"].tolist() == list(range(1, 264))
    assert zones["area_km2"].gt(0).all()


def test_study_area_is_manhattan_without_islands():
    zones = zone_table(cfg)
    study = zones[zones["in_study"]]
    assert set(study["borough"]) == {"Manhattan"}
    assert not study["zone_id"].isin([103, 104, 105]).any()
    assert len(study) == 66
