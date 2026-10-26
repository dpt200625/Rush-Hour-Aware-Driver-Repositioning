"""Download the raw TLC files listed in the config into <data_root>/raw.

Usage: python -m rushhour.download
"""

from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path

from rushhour.config import Config, load_config

CHUNK_BYTES = 1 << 20


def raw_sources(cfg: Config) -> dict[str, str]:
    """Map local file name -> URL for every raw file the project needs."""
    src = cfg["source"]
    urls = [src["zone_lookup_url"], src["zone_shapefile_url"], *cfg.month_urls().values()]
    return {url.rsplit("/", 1)[1]: url for url in urls}


def remote_size(url: str) -> int:
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as resp:
        return int(resp.headers["Content-Length"])


def fetch(url: str, dest: Path) -> str:
    """Download url to dest unless an identical-size copy already exists."""
    size = remote_size(url)
    if dest.exists() and dest.stat().st_size == size:
        return "cached"
    part = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url) as resp, open(part, "wb") as out:
        shutil.copyfileobj(resp, out, CHUNK_BYTES)
    if part.stat().st_size != size:
        raise IOError(f"incomplete download of {url}: {part.stat().st_size} of {size} bytes")
    part.replace(dest)
    return "downloaded"


def extract_zip(archive: Path, target: Path) -> None:
    """Extract a zip archive, refusing members that would escape the target folder."""
    target.mkdir(parents=True, exist_ok=True)
    root = target.resolve()
    with zipfile.ZipFile(archive) as zf:
        for member in zf.namelist():
            if not (target / member).resolve().is_relative_to(root):
                raise ValueError(f"unsafe path in {archive.name}: {member}")
        zf.extractall(target)


def download_all(cfg: Config) -> None:
    raw = cfg.data_dir("raw")
    raw.mkdir(parents=True, exist_ok=True)
    for name, url in raw_sources(cfg).items():
        status = fetch(url, raw / name)
        print(f"{status:>10}  {name}  ({(raw / name).stat().st_size / 1e6:,.1f} MB)", flush=True)
        if name.endswith(".zip"):
            extract_zip(raw / name, raw / name.removesuffix(".zip"))


if __name__ == "__main__":
    download_all(load_config())
