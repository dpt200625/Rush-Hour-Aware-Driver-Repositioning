import zipfile

import pytest

from rushhour.config import load_config
from rushhour.download import extract_zip, raw_sources


def test_raw_sources_lists_zones_then_months():
    files = list(raw_sources(load_config()))
    assert files[:2] == ["taxi_zone_lookup.csv", "taxi_zones.zip"]
    assert files[2:] == [f"fhvhv_tripdata_2024-0{m}.parquet" for m in (3, 4, 5, 6)]


def test_extract_zip_rejects_paths_outside_target(tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("../escape.txt", "x")
    with pytest.raises(ValueError, match="unsafe path"):
        extract_zip(archive, tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()


def test_extract_zip_extracts_normal_members(tmp_path):
    archive = tmp_path / "ok.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("taxi_zones/a.txt", "x")
    extract_zip(archive, tmp_path / "out")
    assert (tmp_path / "out" / "taxi_zones" / "a.txt").read_text() == "x"
