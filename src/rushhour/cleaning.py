"""Data preparation: rules that turn raw HVFHV trips into the cleaned trip table.

Rows are removed when they are logically impossible, carry no NYC zone, or have a request time
that cannot be a real request time. Values that are unusual but possible (long trips, zero miles)
are kept, and an unknown zone at one end only is set to NULL.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import duckdb
import pandas as pd

# HVFHS licensees, from the TLC HVFHV data dictionary.
PROVIDERS = {"HV0002": "Juno", "HV0003": "Uber", "HV0004": "Via", "HV0005": "Lyft"}

RAW_KEY = (
    "hvfhs_license_num, request_datetime, pickup_datetime, dropoff_datetime, "
    "PULocationID, DOLocationID, trip_miles, trip_time"
)


@dataclass(frozen=True)
class Rule:
    name: str
    drop_if: str  # SQL condition on raw columns; TRUE removes the row
    reason: str


def _in_zones(column: str, zones: list[int]) -> str:
    return f"{column} IN ({', '.join(map(str, zones))})"


def drop_rules(valid_zones: list[int]) -> list[Rule]:
    return [
        Rule(
            "pickup_outside_file_month",
            "strftime(pickup_datetime, '%Y-%m') <> source_month",
            "Files are partitioned by pickup month; a mismatch means a corrupt timestamp.",
        ),
        Rule(
            "nonpositive_duration",
            "dropoff_datetime <= pickup_datetime OR trip_time <= 0",
            "A passenger trip must last a positive amount of time.",
        ),
        Rule(
            "request_after_pickup",
            "request_datetime > pickup_datetime",
            "Mostly reserved rides whose request field holds the scheduled pickup time; unusable as demand.",
        ),
        Rule(
            "no_nyc_zone",
            f"NOT {_in_zones('PULocationID', valid_zones)} AND NOT {_in_zones('DOLocationID', valid_zones)}",
            "Neither end is a mapped NYC zone, so the trip adds nothing to zone-level counts.",
        ),
    ]


def waterfall(con: duckdb.DuckDBPyConnection, rules: list[Rule], source: str = "raw_trips") -> pd.DataFrame:
    """Rows removed by each rule in order (a row is charged to the first rule it fails), then duplicates."""
    filters, seen = [], []
    for rule in rules:
        cond = " AND ".join([f"NOT ({c})" for c in seen] + [f"({rule.drop_if})"])
        filters.append(f"count(*) FILTER (WHERE {cond}) AS {rule.name}")
        seen.append(rule.drop_if)
    counts = con.execute(f"SELECT count(*) AS total, {', '.join(filters)} FROM {source}").fetchall()[0]
    kept = _kept_rows(rules, source)
    duplicates = con.execute(f"SELECT count(*) - count(DISTINCT ({RAW_KEY})) FROM ({kept})").fetchall()[0][0]

    steps = [(r.name, r.reason, n) for r, n in zip(rules, counts[1:])]
    steps.append(("exact_duplicate", "Identical on every field used; keep one copy.", duplicates))
    table = pd.DataFrame(steps, columns=["rule", "reason", "rows_removed"])
    table["pct_of_raw"] = 100 * table["rows_removed"] / counts[0]
    table["rows_remaining"] = counts[0] - table["rows_removed"].cumsum()
    return table


def _kept_rows(rules: list[Rule], source: str) -> str:
    where = " AND ".join(f"NOT ({r.drop_if})" for r in rules)
    return f"SELECT * FROM {source} WHERE {where}"


def clean_select(valid_zones: list[int], source: str = "raw_trips") -> str:
    """SQL producing the cleaned trip table."""
    provider = " ".join(f"WHEN '{code}' THEN '{name}'" for code, name in PROVIDERS.items())
    kept = _kept_rows(drop_rules(valid_zones), source)
    return f"""
        SELECT CASE hvfhs_license_num {provider} ELSE hvfhs_license_num END AS provider,
               request_datetime,
               pickup_datetime,
               dropoff_datetime,
               CASE WHEN {_in_zones('PULocationID', valid_zones)} THEN PULocationID END AS pu_zone,
               CASE WHEN {_in_zones('DOLocationID', valid_zones)} THEN DOLocationID END AS do_zone,
               trip_miles,
               trip_time
        FROM (SELECT DISTINCT {RAW_KEY} FROM ({kept}))
    """


def write_clean_trips(
    con: duckdb.DuckDBPyConnection, valid_zones: list[int], path: Path, source: str = "raw_trips"
) -> Path:
    """Write the cleaned trips, sorted by pickup time so time-window queries can skip row groups."""
    path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(
        f"""
        COPY ({clean_select(valid_zones, source)} ORDER BY pickup_datetime)
        TO '{path.as_posix()}' (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 1000000)
        """
    )
    return path
