"""
Elevation grids from the AWS Terrain Tiles dataset (Terrarium PNG encoding).

General module: create_map_poster uses it for --topo (contour lines and
hillshade); other outputs (e.g. a 3D model export) can use the same grid.
It does not import create_map_poster: callers pass the cache directory in.

Data source: https://registry.opendata.aws/terrain-tiles/ (free, no API key).
Tiles are Web-Mercator XYZ tiles, 256x256 pixels, and each pixel encodes
elevation_m = R * 256 + G + B / 256 - 32768. Over oceans the values are
bathymetry (<= 0 m); they are kept in the grid.

Pipeline (load_terrain):
  1. bbox_of_limits()  - lon/lat bounding box of the map's crop limits.
  2. choose_zoom()     - the finest zoom (<= MAX_ZOOM) whose tile count for
                         the bbox is <= MAX_TILES, and no finer than the grid
                         cell size needs.
  3. download_tiles()  - fetch the tiles not in the cache: at most
                         MAX_PARALLEL_DOWNLOADS requests at a time, explicit
                         timeouts, retry with backoff on 5xx/timeouts, an
                         error on 4xx. Atomic writes. A cached tile is never
                         downloaded again.
  4. mosaic + resample - decode, mosaic and bilinear-resample the tiles to a
                         regular grid in the map CRS.
  5. The resampled grid is cached as .npz, so a warm run does not decode tiles.

Cache layout (cache_dir is e.g. CACHE_DIR/terrain):
  cache_dir/terrarium/{z}/{x}/{y}.png   raw tiles
  cache_dir/grid_v1_<hash>.npz          resampled grids

Usage (library module; no command line switches):
  grid = terrain.load_terrain(crs, xlim, ylim, Path("cache/terrain"))
  levels, is_index = terrain.contour_levels(grid.elevation)
"""

import hashlib
import importlib.metadata
import logging
import math
import os
import threading
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray

lazy import requests
lazy from concurrent.futures import ThreadPoolExecutor
lazy from PIL import Image
lazy from pyproj import CRS, Transformer

logger = logging.getLogger(__name__)

TILE_URL: Final = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
TILE_SIZE: Final = 256
TERRARIUM_OFFSET_M: Final = 32768.0
# Highest zoom used by default (Terrarium tiles exist up to z15). z14 is about
# 9.5 m per pixel at the equator: finer than the source data (SRTM, about 30 m)
# in most places.
MAX_ZOOM: Final = 14
# At most this many tiles for one map by default (8x8 tiles of 256 px).
MAX_TILES: Final = 64
# Grid cells along the longer side of the map. Square cells.
TARGET_GRID_CELLS: Final = 512

MAX_PARALLEL_DOWNLOADS: Final = 4
CONNECT_TIMEOUT_S: Final = 10.0
READ_TIMEOUT_S: Final = 30.0
MAX_ATTEMPTS: Final = 3
# Wait BACKOFF_S, then 2 * BACKOFF_S, ... between attempts.
BACKOFF_S: Final = 1.0

# Web-Mercator latitude limit.
MAX_MERCATOR_LAT: Final = 85.0511287798
EARTH_CIRCUMFERENCE_M: Final = 40075016.686
# Points per side of the crop rectangle projected to lon/lat for the bbox.
_BBOX_EDGE_POINTS: Final = 21

# Bump when the grid layout or resampling changes.
GRID_CACHE_VERSION: Final = "grid_v1"

# Auto contour interval: a "nice" value (NICE_STEPS x 10^n) that gives at
# most MAX_AUTO_LEVELS levels (and, by the step ratios, at least about 12)
# over the elevation range; never below MIN_AUTO_CONTOUR_INTERVAL_M, the
# order of the source data's vertical accuracy.
NICE_STEPS: Final = (1.0, 2.0, 2.5, 5.0, 10.0)
MAX_AUTO_LEVELS: Final = 25
MIN_AUTO_CONTOUR_INTERVAL_M: Final = 1.0
# Every INDEX_CONTOUR_EVERY-th contour (elevation a multiple of 5 x interval).
INDEX_CONTOUR_EVERY: Final = 5

# Short credit for the poster.
ATTRIBUTION: Final = "Elevation: Terrain Tiles"

_PNG_SIGNATURE: Final = b"\x89PNG\r\n\x1a\n"

type Tile = tuple[int, int, int]
"""(zoom, x, y) of one XYZ tile."""
type BBox = tuple[float, float, float, float]
"""(west, south, east, north) in degrees."""


class TerrainError(Exception):
    """Raised when elevation tiles cannot be downloaded or read."""


@dataclass(slots=True, frozen=True)
class TerrainGrid:
    """Elevation on a regular grid in the map CRS."""

    # (ny, nx) metres; row 0 is the south edge (y ascending), as for
    # ax.contour and imshow(origin="lower"). Sea and no-data are kept (<= 0).
    elevation: NDArray[np.float32]
    # Cell-centre coordinates in the map CRS, ascending: (nx,) and (ny,).
    x: NDArray[np.float64]
    y: NDArray[np.float64]
    # Zoom of the source tiles.
    zoom: int

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """(left, right, bottom, top) cell edges, as for imshow."""
        half_dx = (self.x[-1] - self.x[0]) / (len(self.x) - 1) / 2
        half_dy = (self.y[-1] - self.y[0]) / (len(self.y) - 1) / 2
        return (
            float(self.x[0] - half_dx),
            float(self.x[-1] + half_dx),
            float(self.y[0] - half_dy),
            float(self.y[-1] + half_dy),
        )


@dataclass(slots=True, frozen=True)
class TilePlan:
    """Tiles that cover a map and the ones not in the cache."""

    zoom: int
    tiles: list[Tile]
    missing: list[Tile]


# --- tile math ---


def lonlat_to_tile(lon: float, lat: float, zoom: int) -> tuple[float, float]:
    """Fractional XYZ tile coordinates (x, y) of a point. Latitude is clamped to the Web-Mercator limit."""
    lat = max(-MAX_MERCATOR_LAT, min(MAX_MERCATOR_LAT, lat))
    n = 1 << zoom
    x = (lon + 180.0) / 360.0 * n
    y = (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n
    return x, y


def tile_to_lonlat(x: float, y: float, zoom: int) -> tuple[float, float]:
    """(lon, lat) of fractional tile coordinates; integer (x, y) gives the tile's north-west corner."""
    n = 1 << zoom
    lon = x / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * y / n))))
    return lon, lat


def tiles_for_bbox(bbox: BBox, zoom: int) -> list[Tile]:
    """Every tile at `zoom` that intersects the bbox, row by row from the north-west."""
    west, south, east, north = bbox
    n = 1 << zoom
    x0, y0 = lonlat_to_tile(west, north, zoom)
    x1, y1 = lonlat_to_tile(east, south, zoom)
    # An edge on a tile boundary does not pull in the next tile.
    xs = range(max(0, math.floor(x0)), min(n - 1, math.ceil(x1) - 1) + 1)
    ys = range(max(0, math.floor(y0)), min(n - 1, math.ceil(y1) - 1) + 1)
    return [(zoom, x, y) for y in ys for x in xs]


def pixel_size_m(lat: float, zoom: int) -> float:
    """Ground size of one tile pixel at this latitude and zoom, in metres."""
    return EARTH_CIRCUMFERENCE_M * math.cos(math.radians(lat)) / (TILE_SIZE * (1 << zoom))


def choose_zoom(
    bbox: BBox, resolution_m: float | None = None, max_tiles: int = MAX_TILES, max_zoom: int = MAX_ZOOM
) -> int:
    """
    Zoom for a bbox: the finest zoom <= max_zoom whose tile count is <= max_tiles.

    With resolution_m (the target grid cell size), stop at the first zoom whose
    pixels are at least that fine: finer tiles add downloads, not detail.
    Zoom 0 (one tile) is the lower limit.
    """
    lat = (bbox[1] + bbox[3]) / 2
    chosen = 0
    for zoom in range(max_zoom + 1):
        if len(tiles_for_bbox(bbox, zoom)) > max_tiles:
            break
        chosen = zoom
        if resolution_m is not None and pixel_size_m(lat, zoom) <= resolution_m:
            break
    return chosen


def bbox_of_limits(crs: object, xlim: tuple[float, float], ylim: tuple[float, float]) -> BBox:
    """Lon/lat bbox of a rectangle in a projected CRS (its edges are sampled, so curved edges are covered)."""
    t = np.linspace(0.0, 1.0, _BBOX_EDGE_POINTS)
    xs = xlim[0] + (xlim[1] - xlim[0]) * t
    ys = ylim[0] + (ylim[1] - ylim[0]) * t
    edge_x = np.concatenate([xs, xs, np.full_like(ys, xlim[0]), np.full_like(ys, xlim[1])])
    edge_y = np.concatenate([np.full_like(xs, ylim[0]), np.full_like(xs, ylim[1]), ys, ys])
    lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(edge_x, edge_y)
    west, east = float(np.min(lon)), float(np.max(lon))
    if east - west > 180.0:
        raise TerrainError("The map crosses the antimeridian (180° longitude); --topo does not support this.")
    return (west, float(np.min(lat)), east, float(np.max(lat)))


def grid_shape(xlim: tuple[float, float], ylim: tuple[float, float], cells: int = TARGET_GRID_CELLS) -> tuple[int, int, float]:
    """(nx, ny, cell size) of a grid with square cells and `cells` cells along the longer side (at least 2 per side)."""
    width, height = xlim[1] - xlim[0], ylim[1] - ylim[0]
    cell = max(width, height) / cells
    return max(2, round(width / cell)), max(2, round(height / cell)), cell


# --- tile cache and download ---


def tile_path(cache_dir: Path, tile: Tile) -> Path:
    """Cache file of one tile: cache_dir/terrarium/{z}/{x}/{y}.png."""
    z, x, y = tile
    return cache_dir / "terrarium" / str(z) / str(x) / f"{y}.png"


def plan_tiles(
    bbox: BBox, resolution_m: float, cache_dir: Path, max_tiles: int = MAX_TILES, max_zoom: int = MAX_ZOOM
) -> TilePlan:
    """Zoom, tiles and missing (not cached) tiles for a bbox. Reads nothing; checks file existence only."""
    zoom = choose_zoom(bbox, resolution_m, max_tiles, max_zoom)
    tiles = tiles_for_bbox(bbox, zoom)
    return TilePlan(zoom, tiles, [t for t in tiles if not tile_path(cache_dir, t).exists()])


def _user_agent() -> str:
    try:
        version = importlib.metadata.version("maptoposter")
    except importlib.metadata.PackageNotFoundError:
        version = "unknown"
    return f"maptoposter/{version}"


def _fetch_tile(tile: Tile, user_agent: str) -> bytes:
    """PNG bytes of one tile. Retries 5xx, timeouts and connection errors; a 4xx is an error at once."""
    z, x, y = tile
    url = TILE_URL.format(z=z, x=x, y=y)
    problem = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = requests.get(url, headers={"User-Agent": user_agent}, timeout=(CONNECT_TIMEOUT_S, READ_TIMEOUT_S))
        except (requests.Timeout, requests.ConnectionError) as e:
            problem = type(e).__name__
        except requests.RequestException as e:
            raise TerrainError(f"Elevation tile {z}/{x}/{y}: {e}") from e
        else:
            status = response.status_code
            if 400 <= status < 500:
                raise TerrainError(f"Elevation tile {z}/{x}/{y}: HTTP {status} from {url}. The tile does not exist or access is refused.")
            if status == 200 and response.content.startswith(_PNG_SIGNATURE):
                return response.content
            problem = f"HTTP {status}" if status != 200 else "response is not a PNG"
        if attempt < MAX_ATTEMPTS:
            delay = BACKOFF_S * 2 ** (attempt - 1)
            logger.debug("Elevation tile %d/%d/%d: %s; retry in %.0fs", z, x, y, problem, delay)
            time.sleep(delay)
    raise TerrainError(f"Elevation tile {z}/{x}/{y}: {problem} after {MAX_ATTEMPTS} attempts ({url}).")


def _write_atomic(path: Path, data: bytes) -> None:
    """Write via a temporary file in the same directory and os.replace; no partial file on failure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _download_tile(tile: Tile, cache_dir: Path, user_agent: str) -> None:
    _write_atomic(tile_path(cache_dir, tile), _fetch_tile(tile, user_agent))


def download_tiles(tiles: list[Tile], cache_dir: Path) -> int:
    """
    Download the tiles that are not in the cache. Returns the number downloaded.

    At most MAX_PARALLEL_DOWNLOADS requests run at a time. On the first
    failure the queued downloads are cancelled and a TerrainError is raised;
    tiles already written stay in the cache.
    """
    missing = [t for t in tiles if not tile_path(cache_dir, t).exists()]
    if not missing:
        return 0
    user_agent = _user_agent()
    with ThreadPoolExecutor(max_workers=min(MAX_PARALLEL_DOWNLOADS, len(missing))) as executor:
        futures = [executor.submit(_download_tile, t, cache_dir, user_agent) for t in missing]
        try:
            for future in futures:
                future.result()
        except BaseException:
            executor.shutdown(wait=True, cancel_futures=True)
            raise
    return len(missing)


# --- decode, mosaic, resample ---


def decode_terrarium(rgb: NDArray[np.uint8]) -> NDArray[np.float32]:
    """Elevation in metres of Terrarium-encoded RGB pixels (..., 3)."""
    channels = rgb.astype(np.float64)
    elevation = channels[..., 0] * 256.0 + channels[..., 1] + channels[..., 2] / 256.0 - TERRARIUM_OFFSET_M
    return elevation.astype(np.float32)


def encode_terrarium(elevation: NDArray[np.floating]) -> NDArray[np.uint8]:
    """Terrarium RGB pixels (..., 3) of elevations in metres (inverse of decode_terrarium, to 1/256 m)."""
    value = np.round((np.asarray(elevation, dtype=np.float64) + TERRARIUM_OFFSET_M) * 256.0).astype(np.int64)
    value = np.clip(value, 0, 256**3 - 1)
    return np.stack([value >> 16, (value >> 8) & 0xFF, value & 0xFF], axis=-1).astype(np.uint8)


def read_tile(path: Path) -> NDArray[np.float32]:
    """Decoded (TILE_SIZE, TILE_SIZE) elevations of one cached tile."""
    try:
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    except OSError as e:
        raise TerrainError(f"Cannot read elevation tile {path}: {e}") from e
    if rgb.shape != (TILE_SIZE, TILE_SIZE, 3):
        raise TerrainError(f"Elevation tile {path} is {rgb.shape[1]}x{rgb.shape[0]}, expected {TILE_SIZE}x{TILE_SIZE}")
    return decode_terrarium(rgb)


def mosaic_tiles(tiles: list[Tile], cache_dir: Path) -> tuple[NDArray[np.float32], int, int]:
    """
    One array of the cached tiles (a full rectangle of tiles at one zoom).

    Returns (elevation, x0, y0): the array row 0 is the north edge, and
    (x0, y0) is the tile of its north-west corner.
    """
    xs = [t[1] for t in tiles]
    ys = [t[2] for t in tiles]
    x0, y0 = min(xs), min(ys)
    nx, ny = max(xs) - x0 + 1, max(ys) - y0 + 1
    out = np.empty((ny * TILE_SIZE, nx * TILE_SIZE), dtype=np.float32)
    for tile in tiles:
        col, row = (tile[1] - x0) * TILE_SIZE, (tile[2] - y0) * TILE_SIZE
        out[row : row + TILE_SIZE, col : col + TILE_SIZE] = read_tile(tile_path(cache_dir, tile))
    return out, x0, y0


def resample(
    mosaic: NDArray[np.float32], x0: int, y0: int, zoom: int, lon: NDArray[np.float64], lat: NDArray[np.float64]
) -> NDArray[np.float32]:
    """Bilinear elevation of the mosaic at lon/lat points (any shape). Points outside take the nearest edge value."""
    n = 1 << zoom
    lat_c = np.radians(np.clip(lat, -MAX_MERCATOR_LAT, MAX_MERCATOR_LAT))
    # World pixel coordinates; pixel i covers [i, i + 1), so its centre is i + 0.5.
    px = (lon + 180.0) / 360.0 * n * TILE_SIZE - x0 * TILE_SIZE - 0.5
    py = (1.0 - np.arcsinh(np.tan(lat_c)) / np.pi) / 2.0 * n * TILE_SIZE - y0 * TILE_SIZE - 0.5
    height, width = mosaic.shape
    px = np.clip(px, 0.0, width - 1.0)
    py = np.clip(py, 0.0, height - 1.0)
    i = np.minimum(np.floor(px).astype(np.intp), width - 2)
    j = np.minimum(np.floor(py).astype(np.intp), height - 2)
    fx, fy = px - i, py - j
    top = mosaic[j, i] * (1 - fx) + mosaic[j, i + 1] * fx
    bottom = mosaic[j + 1, i] * (1 - fx) + mosaic[j + 1, i + 1] * fx
    result: NDArray[np.float32] = (top * (1 - fy) + bottom * fy).astype(np.float32)
    return result


# --- grid ---


def _grid_cache_path(
    cache_dir: Path, crs: object, xlim: tuple[float, float], ylim: tuple[float, float], zoom: int, nx: int, ny: int
) -> Path:
    """Cache file of a resampled grid. The name is a hash: it has no coordinates in clear text."""
    wkt = CRS.from_user_input(crs).to_wkt()
    limits = ",".join(f"{v:.3f}" for v in (*xlim, *ylim))
    digest = hashlib.sha256(f"{GRID_CACHE_VERSION}|{wkt}|{limits}|{zoom}|{nx}x{ny}".encode()).hexdigest()[:24]
    return cache_dir / f"{GRID_CACHE_VERSION}_{digest}.npz"


def _load_grid(path: Path, zoom: int) -> TerrainGrid | None:
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            grid = TerrainGrid(data["elevation"].astype(np.float32), data["x"], data["y"], zoom)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as e:
        logger.warning("⚠ Unreadable elevation grid cache, rebuilding it: %s", e)
        return None
    logger.debug("cache hit: elevation grid")
    return grid


def _save_grid(path: Path, grid: TerrainGrid) -> None:
    """Atomic .npz write (temporary file + os.replace), as for the tiles."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with tmp.open("wb") as f:
            np.savez(f, elevation=grid.elevation, x=grid.x, y=grid.y)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def plan_terrain(
    crs: object,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    cache_dir: Path,
    cells: int = TARGET_GRID_CELLS,
    max_tiles: int = MAX_TILES,
    max_zoom: int = MAX_ZOOM,
) -> TilePlan:
    """Tile plan for a map's crop limits in its projected CRS (no download)."""
    _nx, _ny, cell = grid_shape(xlim, ylim, cells)
    return plan_tiles(bbox_of_limits(crs, xlim, ylim), cell, cache_dir, max_tiles, max_zoom)


def load_terrain(
    crs: object,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    cache_dir: Path,
    cells: int = TARGET_GRID_CELLS,
    download: bool = True,
    max_tiles: int = MAX_TILES,
    max_zoom: int = MAX_ZOOM,
) -> TerrainGrid:
    """
    Elevation grid covering the crop limits (xlim, ylim) in the projected CRS `crs`.

    Loads the cached grid if there is one; else downloads missing tiles
    (unless download=False, then missing tiles are a TerrainError),
    resamples them and caches the grid. `cells`, `max_tiles` and `max_zoom`
    set the grid size and the tile zoom (choose_zoom); the grid cache key
    has the grid size and the zoom they give.
    """
    nx, ny, cell = grid_shape(xlim, ylim, cells)
    plan = plan_tiles(bbox_of_limits(crs, xlim, ylim), cell, cache_dir, max_tiles, max_zoom)
    grid_path = _grid_cache_path(cache_dir, crs, xlim, ylim, plan.zoom, nx, ny)
    cached = _load_grid(grid_path, plan.zoom)
    if cached is not None:
        return cached

    logger.debug("Elevation: zoom %d, %d tiles (%d not cached)", plan.zoom, len(plan.tiles), len(plan.missing))
    if plan.missing:
        if not download:
            raise TerrainError(f"{len(plan.missing)} elevation tiles are not cached and downloads are off.")
        logger.info("Downloading %d elevation tiles (zoom %d)...", len(plan.missing), plan.zoom)
        download_tiles(plan.missing, cache_dir)

    mosaic, x0, y0 = mosaic_tiles(plan.tiles, cache_dir)
    # Cell centres, symmetric in the crop limits.
    x = xlim[0] + (xlim[1] - xlim[0]) * (np.arange(nx) + 0.5) / nx
    y = ylim[0] + (ylim[1] - ylim[0]) * (np.arange(ny) + 0.5) / ny
    gx, gy = np.meshgrid(x, y)
    lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(gx, gy)
    grid = TerrainGrid(resample(mosaic, x0, y0, plan.zoom, np.asarray(lon), np.asarray(lat)), x, y, plan.zoom)
    try:
        _save_grid(grid_path, grid)
    except OSError as e:
        logger.warning("⚠ Could not cache the elevation grid: %s", e)
    return grid


# --- contours ---


def auto_contour_interval(span_m: float) -> float:
    """Nice contour interval (1, 2, 2.5 or 5 x 10^n m) for an elevation span: at most MAX_AUTO_LEVELS levels."""
    if span_m <= 0:
        return MIN_AUTO_CONTOUR_INTERVAL_M
    raw = span_m / MAX_AUTO_LEVELS
    magnitude = 10.0 ** math.floor(math.log10(raw))
    interval = next(step * magnitude for step in NICE_STEPS if step * magnitude >= raw * (1 - 1e-9))
    return max(interval, MIN_AUTO_CONTOUR_INTERVAL_M)


def contour_levels(
    elevation: NDArray[np.floating], interval: float | None = None
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """
    Contour levels above 0 m within the elevation range, and which are index contours.

    Levels are positive multiples of the interval (auto_contour_interval of the
    range above 0 m if None). 0 m (the coast) and below are never levels.
    Index contours are the multiples of INDEX_CONTOUR_EVERY x interval.
    Flat, all-sea or empty input gives no levels.
    """
    finite = elevation[np.isfinite(elevation)]
    if finite.size == 0:
        return np.empty(0), np.empty(0, dtype=bool)
    low, high = max(float(finite.min()), 0.0), float(finite.max())
    if high <= low:
        return np.empty(0), np.empty(0, dtype=bool)
    if interval is None:
        interval = auto_contour_interval(high - low)
    first = max(math.floor(low / interval) + 1, 1)
    last = math.ceil(high / interval) - 1
    steps = np.arange(first, last + 1)
    levels: NDArray[np.float64] = steps.astype(np.float64) * interval
    is_index: NDArray[np.bool_] = steps % INDEX_CONTOUR_EVERY == 0
    return levels, is_index
