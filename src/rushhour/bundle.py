"""The small part of the data that the demo and the API need, as one file attached to a GitHub release.

python -m rushhour.bundle         download it into <data_root>; files that are already there are kept
python -m rushhour.bundle pack    write dist/demo_data.zip from <data_root>
"""

from __future__ import annotations

import os
import sys
import tempfile
import zipfile
from pathlib import Path

from rushhour.aggregate import approach_file, events_file
from rushhour.config import PROJECT_ROOT, Config, july_config, load_config
from rushhour.download import fetch
from rushhour.model import model_file
from rushhour.travel_time import travel_time_file

URL = os.environ.get("RUSHHOUR_BUNDLE_URL", "https://github.com/dpt200625/Rush-Hour-Aware-Driver-Repositioning/releases/download/demo-v1/demo_data.zip")


def bundle_files(cfg: Config) -> list[Path]:
    """Trained model, July counts and zone map; `cfg` is the July config."""
    raw, shapes = cfg.data_dir("raw"), Path("taxi_zones") / "taxi_zones"
    return [model_file(cfg), events_file(cfg), approach_file(cfg), travel_time_file(cfg), cfg.data_dir("processed") / "inflight.npz",
            raw / "taxi_zone_lookup.csv", *(raw / shapes / f"taxi_zones.{kind}" for kind in ("shp", "shx", "dbf"))]


def pack(cfg: Config) -> Path:
    path = PROJECT_ROOT / "dist" / "demo_data.zip"
    path.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for file in bundle_files(cfg):
            archive.write(file, file.relative_to(cfg.data_root))
    return path


def ensure(cfg: Config) -> None:
    """Download the bundle if a file is missing. Existing files are never overwritten."""
    if all(file.exists() for file in bundle_files(cfg)):
        return
    with tempfile.TemporaryDirectory() as tmp:
        fetch(URL, Path(tmp) / "demo_data.zip")
        with zipfile.ZipFile(Path(tmp) / "demo_data.zip") as archive:
            for name in archive.namelist():
                if not (cfg.data_root / name).exists():
                    archive.extract(name, cfg.data_root)


if __name__ == "__main__":
    july = july_config(load_config())
    if sys.argv[1:] == ["pack"]:
        zipped = pack(july)
        print(f"{zipped} ({zipped.stat().st_size / 1e6:.1f} MB)")
    else:
        ensure(july)
