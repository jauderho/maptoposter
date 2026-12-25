"""
Open sea fill (--ocean): download the OSM water-polygons dataset once into
the cache directory, then read and clip it for the map area.

Build path only: a warm run (cached prepared bundle) does not import this
module.
"""

import logging
import math
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, cast

lazy import geopandas as gpd
lazy import requests
lazy from shapely.geometry import box

from maptoposter import config
lazy from maptoposter.fetch.shapefile import read_polygons_bbox

if TYPE_CHECKING:
    from geopandas import GeoDataFrame

logger = logging.getLogger(__name__)

# --ocean support: OSM's natural=water/bay/strait Overpass tags don't cover the
# open sea, so coastal posters otherwise render an empty background where the
# ocean should be (issue #125). Optionally filled in from OpenStreetMap's
# pre-built "water polygons" dataset (https://osmdata.openstreetmap.de/data/water-polygons.html),
# a global shapefile distributed as a single zip. It is NOT an Overpass-fetched
# layer (no fetch_layers job) and is only ever touched on the --ocean build path.
WATER_POLYGONS_URL = "https://osmdata.openstreetmap.de/download/water-polygons-split-4326.zip"
WATER_POLYGONS_ZIP_NAME = "water-polygons-split-4326.zip"
WATER_POLYGONS_INTERNAL_SHP = "water-polygons-split-4326/water_polygons.shp"
# The zip is ~860MB as of this writing; require a bit of headroom on top of that.
MIN_FREE_BYTES_FOR_OCEAN_DOWNLOAD = 1_073_741_824  # 1GiB


def _ensure_water_polygons_zip() -> Path:
    """
    Ensure the OSM water-polygons dataset zip exists in CACHE_DIR, downloading
    it on first use.

    Build-path only: only reached when --ocean is set and the zip isn't
    already cached. Streams to a ".part" file and atomically renames it into
    place on success, so an interrupted download never leaves a corrupt file
    that a later run would mistake for a complete one.
    """
    zip_path = config.CACHE_DIR / WATER_POLYGONS_ZIP_NAME
    if zip_path.exists():
        return zip_path

    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)

    free_bytes = shutil.disk_usage(config.CACHE_DIR).free
    if free_bytes < MIN_FREE_BYTES_FOR_OCEAN_DOWNLOAD:
        raise RuntimeError(
            "Not enough free disk space to download the OSM water-polygons dataset: "
            f"{free_bytes / 1_073_741_824:.2f}GiB free in '{config.CACHE_DIR}', need at least "
            f"{MIN_FREE_BYTES_FOR_OCEAN_DOWNLOAD / 1_073_741_824:.0f}GiB."
        )

    logger.warning(
        "⚠ --ocean needs the global OSM water-polygons dataset (~800MB zipped, "
        "https://osmdata.openstreetmap.de/data/water-polygons.html).\n"
        "  Downloading once to '%s' (kept in cache for future runs)...",
        zip_path,
    )

    from maptoposter.progress import tqdm

    part_path = zip_path.with_name(zip_path.name + ".part")
    try:
        with requests.get(WATER_POLYGONS_URL, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("content-length", 0)) or None
            with part_path.open("wb") as f, tqdm(
                total=total,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc="Downloading water polygons",
            ) as pbar:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))
    except BaseException:
        # Partial/corrupt download: never let a ".part" masquerade as done, and
        # don't leave one lying around to confuse a retry either.
        part_path.unlink(missing_ok=True)
        raise

    part_path.replace(zip_path)
    return zip_path


def _ocean_bbox(point: tuple[float, float], dist: float) -> tuple[float, float, float, float]:
    """
    Approximate WGS84 lon/lat bbox (minx, miny, maxx, maxy) covering `dist`
    meters around `point`, padded by 20%.

    Uses a simple degrees-per-meter approximation (good enough at poster
    scale): 1 degree latitude ~= 111320m, 1 degree longitude ~= 111320m *
    cos(latitude).
    """
    lat, lon = point
    dlat = (dist / 111320) * 1.2
    dlon = (dist / (111320 * math.cos(math.radians(lat)))) * 1.2
    return (lon - dlon, lat - dlat, lon + dlon, lat + dlat)


def _fetch_ocean_gdf(point: tuple[float, float], dist: float) -> GeoDataFrame | None:
    """
    Bbox-read and clip the OSM water-polygons dataset (open sea / ocean fill;
    see module-level WATER_POLYGONS_URL comment) for the area around
    (point, dist).

    Build-path only (--ocean); never called on the warm cached-bundle path.
    Streams the .shp member out of the downloaded zip with the pure-Python
    reader in maptoposter.fetch.shapefile (no extraction, no GDAL). The
    dataset's polygons can be enormous (a single sea can span an entire ocean
    basin) and the read only skips records whose bounding box misses the
    bbox, so this clips geometries down to the exact bbox here, before
    projection - projecting a basin-spanning geometry first would be far more
    expensive.
    """
    zip_path = _ensure_water_polygons_zip()

    minx, miny, maxx, maxy = _ocean_bbox(point, dist)

    logger.info("Reading ocean/sea polygons for the requested area...")
    geoms = read_polygons_bbox(zip_path, WATER_POLYGONS_INTERNAL_SHP, (minx, miny, maxx, maxy))
    if not geoms:
        return None
    # The dataset is WGS84 (its name and .prj say EPSG:4326). Only the geometry
    # is used downstream, so the .dbf attributes (tile x/y) are not read.
    gdf = gpd.GeoDataFrame(geometry=geoms, crs="EPSG:4326")

    bbox_poly = box(minx, miny, maxx, maxy)
    gdf = gdf.copy()
    gdf["geometry"] = gdf.geometry.intersection(bbox_poly)
    gdf = gdf[~gdf.geometry.is_empty]
    if gdf.empty:
        return None

    return cast("GeoDataFrame", gdf)
