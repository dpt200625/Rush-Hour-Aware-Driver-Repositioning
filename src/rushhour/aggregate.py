"""Stage 2 aggregates: per-minute zone event counts and per-30-minute driver approach times."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow.parquet as pq

from rushhour.cleaning import drop_rules
from rushhour.config import Config
from rushhour.data import register_raw_trips


def events_file(cfg: Config) -> Path:
    return cfg.data_dir("processed") / "zone_events_1min.parquet"


def read_events(cfg: Config) -> Iterator[pd.DataFrame]:
    """The events in parts: the whole table at once needs 300 MB, too much for a small server."""
    with pq.ParquetFile(events_file(cfg)) as file:
        for part in file.iter_batches(200_000):
            yield part.to_pandas()


def approach_file(cfg: Config) -> Path:
    return cfg.data_dir("processed") / "zone_approach_30min.parquet"


def _zone_list(zones: list[int]) -> str:
    return ", ".join(map(str, zones))


def write_zone_events(con: duckdb.DuckDBPyConnection, zones: list[int], path: Path, source: str = "trips") -> Path:
    """Requests (at the pickup zone) and drop-offs (at the drop-off zone) per zone and minute.

    Minutes without any event are omitted; one minute is fine enough to shift label windows by tau.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    z = _zone_list(zones)
    con.execute(
        f"""
        COPY (
            WITH req AS (
                SELECT pu_zone AS zone_id, date_trunc('minute', request_datetime) AS minute, count(*) AS requests
                FROM {source} WHERE pu_zone IN ({z}) GROUP BY ALL),
            drp AS (
                SELECT do_zone AS zone_id, date_trunc('minute', dropoff_datetime) AS minute, count(*) AS dropoffs
                FROM {source} WHERE do_zone IN ({z}) GROUP BY ALL)
            SELECT zone_id, minute,
                   coalesce(requests, 0)::INTEGER AS requests,
                   coalesce(dropoffs, 0)::INTEGER AS dropoffs
            FROM req FULL OUTER JOIN drp USING (zone_id, minute)
            ORDER BY minute, zone_id
        ) TO '{path.as_posix()}' (FORMAT parquet, COMPRESSION zstd)
        """
    )
    return path


def write_zone_approach(
    con: duckdb.DuckDBPyConnection, cfg: Config, zones: list[int], valid_zones: list[int], path: Path
) -> Path:
    """Median Uber approach time (on_scene - request) per zone and 30-minute bin of arrival on scene.

    An approach time is known only once the driver arrives, so trips are binned by on_scene time:
    the bin that ends at t holds only values observable at t. Only Uber reports on_scene_datetime.
    Requests on an exact 5-minute mark are likely reserved rides (Stage 1, §3.3) and are left out,
    as are the rows the cleaning rules drop.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    register_raw_trips(con, cfg, name="raw_approach", extra_columns=("on_scene_datetime",))
    keep = " AND ".join(f"NOT ({rule.drop_if})" for rule in drop_rules(valid_zones))
    con.execute(
        f"""
        COPY (
            SELECT PULocationID AS zone_id,
                   time_bucket(INTERVAL 30 MINUTE, on_scene_datetime) AS bin_start,
                   median(date_diff('second', request_datetime, on_scene_datetime) / 60.0) AS approach_min,
                   count(*) AS trips
            FROM raw_approach
            WHERE {keep}
              AND hvfhs_license_num = 'HV0003' AND on_scene_datetime IS NOT NULL
              AND NOT (second(request_datetime) = 0 AND minute(request_datetime) % 5 = 0)
              AND PULocationID IN ({_zone_list(zones)})
            GROUP BY ALL
            ORDER BY bin_start, zone_id
        ) TO '{path.as_posix()}' (FORMAT parquet, COMPRESSION zstd)
        """
    )
    return path
