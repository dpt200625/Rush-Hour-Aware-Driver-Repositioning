"""DuckDB access to the trip files: raw monthly parquet files and the cleaned output."""

from __future__ import annotations

from pathlib import Path

import duckdb

from rushhour.config import Config


def connect(cfg: Config) -> duckdb.DuckDBPyConnection:
    """In-memory DuckDB connection capped by the config's memory and thread limits."""
    tmp = cfg.data_dir("tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit = '{cfg['compute']['duckdb_memory_limit']}'")
    con.execute(f"SET threads = {int(cfg['compute']['n_jobs'])}")
    con.execute(f"SET temp_directory = '{tmp.as_posix()}'")
    con.execute("SET preserve_insertion_order = false")
    return con


def raw_trip_files(cfg: Config) -> dict[str, Path]:
    """Month ('YYYY-MM') -> local path of the raw HVFHV parquet file."""
    raw = cfg.data_dir("raw")
    return {month: raw / url.rsplit("/", 1)[1] for month, url in cfg.month_urls().items()}


def clean_trip_file(cfg: Config) -> Path:
    return cfg.data_dir("interim") / "trips_clean.parquet"


def _sql_list(paths: list[Path]) -> str:
    return "[" + ", ".join(f"'{p.as_posix()}'" for p in paths) + "]"


def register_raw_trips(
    con: duckdb.DuckDBPyConnection, cfg: Config, name: str = "raw_trips", extra_columns: tuple[str, ...] = ()
) -> None:
    """View over the configured (plus any extra) columns of all raw months, and the month of the source file."""
    paths = list(raw_trip_files(cfg).values())
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"run `python -m rushhour.download` first; missing {missing}")
    cols = ", ".join([*cfg["source"]["columns"], *extra_columns])
    con.execute(
        f"""
        CREATE OR REPLACE VIEW {name} AS
        SELECT {cols},
               regexp_extract(filename, '(\\d{{4}}-\\d{{2}})\\.parquet$', 1) AS source_month
        FROM read_parquet({_sql_list(paths)}, filename = true)
        """
    )


def register_clean_trips(con: duckdb.DuckDBPyConnection, cfg: Config, name: str = "trips") -> None:
    """View over the cleaned trip table written by the data-preparation step."""
    path = clean_trip_file(cfg)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run notebooks/01_data_audit_eda.ipynb first")
    con.execute(f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM read_parquet('{path.as_posix()}')")
