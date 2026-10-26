"""TLC taxi zones: lookup table, polygons, centroids and the study-area subset."""

from __future__ import annotations

import pandas as pd
import shapefile
from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry

from rushhour.config import Config

# The shapefile uses NAD83 / New York Long Island (US survey feet).
US_FOOT_KM = 1200 / 3937 / 1000


def load_zone_lookup(cfg: Config) -> pd.DataFrame:
    lookup = pd.read_csv(cfg.data_dir("raw") / "taxi_zone_lookup.csv")
    return lookup.rename(columns={"LocationID": "zone_id", "Borough": "borough", "Zone": "zone"})


def load_zone_shapes(cfg: Config) -> dict[int, BaseGeometry]:
    """zone_id -> polygon in projected coordinates (feet)."""
    shp = next((cfg.data_dir("raw") / "taxi_zones").rglob("taxi_zones.shp"))
    reader = shapefile.Reader(str(shp))
    return {
        int(rec["LocationID"]): shape(geom.__geo_interface__)
        for rec, geom in zip(reader.records(), reader.shapes())
    }


def zone_table(cfg: Config) -> pd.DataFrame:
    """One row per mapped zone with centroid (km), area (km^2) and study-area membership."""
    shapes = load_zone_shapes(cfg)
    geo = pd.DataFrame(
        {
            "zone_id": list(shapes),
            "centroid_x_km": [g.centroid.x * US_FOOT_KM for g in shapes.values()],
            "centroid_y_km": [g.centroid.y * US_FOOT_KM for g in shapes.values()],
            "area_km2": [g.area * US_FOOT_KM**2 for g in shapes.values()],
        }
    )
    zones = load_zone_lookup(cfg).merge(geo, on="zone_id", how="inner")
    study = cfg["zones"]
    zones["in_study"] = (zones["borough"] == study["borough"]) & ~zones["zone_id"].isin(study["exclude_ids"])
    return zones.sort_values("zone_id").reset_index(drop=True)


def valid_zone_ids(cfg: Config) -> list[int]:
    """Zones that exist on the map; 264 (Unknown) and 265 (Outside of NYC) are excluded."""
    return sorted(load_zone_shapes(cfg))
