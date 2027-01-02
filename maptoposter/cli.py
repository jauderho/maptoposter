"""
City Map Poster Generator

This module generates beautiful, minimalist map posters for any city in the world.
It fetches OpenStreetMap data using OSMnx, applies customizable themes, and creates
high-quality poster-ready images with roads, water features, and parks.

Non-road layers (water, parks, farmland, forest, grass, rail, ...) are declared
declaratively in layers.json (falls back to an embedded default if missing).

Rendering pipeline (for performance):
  1. fetch_layers()        - concurrent network I/O (street network + every configured
                               layer), raw-pickle cached per layer. The street network
                               is built from the Overpass response by maptoposter/fetch/street_network.py
                               (no networkx graph).
  2. prepare_render_data()  - theme-independent preprocessing (projection, edge geometry
                               extraction, road classification and reverse twin flags as
                               flat road arrays, polygon layers converted to matplotlib
                               Path objects, line layers converted to Nx2 coordinate
                               arrays), cached as a single "prepared_v5" bundle file
                               (keyed in part by a hash of layers.json) so warm runs skip
                               networkx/osmnx/geopandas work entirely.
  3. render_poster()        - pure matplotlib rendering (one PathCollection per road
                               class, or one LineCollection for roads with
                               --road-render separate; LineCollection for line layers,
                               PathCollection for polygon layers), parameterized
                               by an explicit theme dict (no mutable global state), safe
                               to run in worker processes for --all-themes.

Heavy/optional dependencies (osmnx, networkx, geopy, shapely, geopandas) are PEP 810
lazy imports (declared at module level, imported on first use), so the warm path
(cached prepared bundle -> render_poster) never pays their import cost.
matplotlib and numpy are lazy imports too: when the prepared bundle (cached or
just prepared) and the capture of every poster are cached
(maptoposter/render/capture_cache.py), the native renderer draws the posters
with no matplotlib import (_render_from_captures).

Usage:
  python create_map_poster.py --city <city> --country <country> [options]
  python create_map_poster.py --list-themes
  python create_map_poster.py                 (no arguments: print usage examples)
  python -m maptoposter and the installed maptoposter command take the same switches.

Switches (short forms in parentheses):
  --city (-c) NAME            City name. Required unless --list-themes is given.
  --country (-C) NAME         Country name. Required unless --list-themes is given.
  --latitude (-lat) VALUE     Override the center latitude (skips geocoding).
  --longitude (-long) VALUE   Override the center longitude (skips geocoding).
                              Both --latitude and --longitude are needed for the override.
  --country-label TEXT        Override the country text printed on the poster.
  --display-city (-dc) TEXT   Display name for the city (i18n).
  --display-country (-dC) TEXT
                              Display name for the country (i18n).
  --theme (-t) NAME           Theme from themes/ (default: terracotta).
  --all-themes                Render one poster per theme, in parallel.
  --distance (-d) METERS      Map radius in meters (default: 18000).
  --width (-W) INCHES         Poster width in inches (default: 12, max 20).
  --height (-H) INCHES        Poster height in inches (default: 16, max 20).
  --format (-f) FMT           Output format: png (default), svg, pdf or stl. stl writes a
                              3D-printable terrain model of the map area instead of a
                              poster (see maptoposter/model3d.py): elevation as for --topo (implied),
                              roads and --gpx routes raised, water lowered. The theme,
                              text, --no-text, --road-render, --road-twins and
                              --contour-interval do not change it; --all-themes and
                              --svg-layers are errors.
  --model-width-mm MM         stl: model width (default 150; 10-1000). The depth follows
                              the --width/--height aspect.
  --mesh-resolution-mm MM     stl: grid spacing (default 0.25; 0.05-2).
  --base-mm MM                stl: solid base under the lowest point (default 3; 2-50).
  --z-exaggeration X          stl: vertical exaggeration of the relief (default 1.5; 0.1-100).
  --svg-layers                With --format svg: one Inkscape layer (named group with a
                              stable id) per road class, map layer, fade and text item,
                              for pen plotters, laser cutters and vector editors.
  --font-family NAME          Google Fonts family (default: local Roboto).
  --ocean                     Fill open sea using the OSM water-polygons dataset
                              (large one-time download into the cache directory).
  --road-render MODE          Road drawing: combined (default; one compound path per
                              road class, minor classes first) or separate (one path
                              per road edge, in edge order; slower).
  --road-twins MODE           Reverse twin road edges: drop (default; draw each two-way
                              street once, with wider thin roads to keep the same
                              weight) or keep (draw a two-way street once per
                              direction). --road-render separate --road-twins keep
                              gives the output of earlier versions.
  --no-text                   Leave out the city, country and coordinates text and
                              the divider line. The OpenStreetMap attribution stays.
  --gpx PATH                  Draw the tracks and routes of a GPX file on the map, in the
                              theme's "route" color (else its "text" color). Repeatable.
  --topo                      Draw contour lines and a subtle hillshade from AWS Terrain
                              Tiles elevation data (tiles cached in CACHE_DIR/terrain).
  --contour-interval METRES   Contour interval for --topo (> 0; default: automatic,
                              a nice value giving about 10-25 levels in view).
  --list-themes               List available themes and exit.
  --verbose (-v)              Log DEBUG detail: coordinate source, compensated distance,
                              layers hash, cache hits/misses, CRS, feature counts,
                              per-stage timings, output paths.
  --overpass-url URL          Primary Overpass API endpoint (default: osmnx's
                              https://overpass-api.de/api). A URL ending in /interpreter
                              is accepted. Fallback endpoints stay in place; see
                              maptoposter/fetch/overpass.py.
  --postpass                  Opt in to Geofabrik Postpass as the last fallback, after
                              every Overpass endpoint failed. Off by default; also
                              MAPTOPOSTER_POSTPASS=1. Respect its terms (README).
  --postpass-url URL          Postpass interpreter URL, e.g. a self-hosted instance
                              (default: https://postpass.geofabrik.de/api/interpreter).
                              Does not enable Postpass by itself.
  --dryrun                    Validate arguments, resolve themes and output names, report
                              which cache entries exist, what would be fetched or
                              written, the Overpass endpoint order (tokens never
                              shown) and whether Postpass is on, then exit 0. No network access, no cache writes,
                              no poster writes.
  --help (-h)                 Show the argparse help and exit.

Environment:
  CACHE_DIR                   Cache directory (default: ./cache).
  OVERPASS_CH_TOKEN           API key for the api.overpass.ch fallback endpoint (also
                              read from a .env file in the working directory; the
                              environment wins). Without it, that endpoint is skipped.
  MAPTOPOSTER_POSTPASS        1 (or true, yes, on): same as --postpass.
  MAPTOPOSTER_CAPTURE_CACHE   0: do not read or write the capture cache (CACHE_DIR/captures).

Overpass endpoints:
  Downloads go to the primary endpoint first. On a connection error, timeout,
  HTTP 429/5xx or an error body they fall back to ovp.dresel.systems (regional,
  only when the area is clearly inside one region), overpass.private.coffee and
  api.overpass.ch (with a token), with per-endpoint rate limits.

Output:
  Progress goes to stdout through the logging module (plain "%(message)s" format,
  configured only when run as a script). Posters are written to posters/ as
  <city>_<theme>_<timestamp>.<format>. Exit status is 0 on success and 1 on error.
"""

import argparse
import atexit
import gc
import logging
import math
import os
import sys
import time
import traceback
from collections.abc import Callable, Iterable, Sequence
from collections.abc import Set as AbstractSet
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, cast

from lat_lon_parser import parse

# Heavy third-party modules: PEP 810 lazy imports. Each name is imported on its
# first use, never at module import. The warm path (cached prepared bundle ->
# render_poster) uses only matplotlib and numpy of them, a run from the capture
# cache (_render_from_captures) none. Transformer: --format stl with --gpx only.
# Never use these names at module level: that would import them eagerly.
lazy import numpy as np
lazy from matplotlib.figure import Figure
lazy from numpy.typing import NDArray
lazy from pyproj import Transformer

from maptoposter import config
from maptoposter import fonts as font_management
from maptoposter.cache import (
    _cache_kind,
    _cache_path,
    _coords_key,
    _features_key,
    _features_path,
    _graph_key,
    _prepared_key,
    _prepared_path,
    _streets_key,
    cache_get,
)
from maptoposter.fonts import load_fonts
from maptoposter.layers import LayersConfig, _layers_config_hash, load_layers_config
from maptoposter.log import configure_logging
from maptoposter.options import RenderOptions, ThemeJob
from maptoposter.render import bands, capture_cache, capture_template
from maptoposter.render.native import render_threads
from maptoposter.render.png import png_threads
from maptoposter.road_classes import (
    ROAD_RENDER_MODES,
    ROAD_TWIN_MODES,
    RoadRender,
    RoadTwins,
)
from maptoposter.themes import (
    get_available_themes,
    list_themes,
    load_theme,
    log_loaded_theme,
    read_theme_file,
)

# Also lazy: modules that only the fetch/build path uses. tqdm is imported
# in _progress, where --all-themes uses it.
# --topo and --format stl only: elevation tiles (terrain). --format stl only:
# the 3D-printable terrain model (model3d).
lazy from maptoposter import model3d, terrain

# Downloads (prepare), --dryrun, --overpass-url and --postpass-url only: not
# for a run from the capture cache (_configure_fetch).
lazy from maptoposter.fetch import overpass as overpass_fallback
lazy from maptoposter.fetch import postpass

# --ocean only.
lazy from maptoposter.fetch.ocean import WATER_POLYGONS_ZIP_NAME

# Geocoding, unless --latitude/--longitude are given.
lazy from maptoposter.geocode import get_coordinates

# --gpx only.
lazy from maptoposter.gpx import GpxError, load_gpx

# --all-themes only: it imports concurrent.futures.
lazy from maptoposter.parallel import render_all_themes, render_cached_themes

# Not for a run from the capture cache (they import matplotlib): the prepared
# bundle and the poster renderer.
lazy from maptoposter.prepare import PreparedData, prepare_render_data
lazy from maptoposter.render.poster import (
    draw_matplotlib,
    get_crop_limits,
    render_poster,
)
lazy from maptoposter.render.roads import _combined_road_paths

if TYPE_CHECKING:
    # Only used for type hints.
    from maptoposter.model3d import ModelResult
    from maptoposter.render.capture_cache import CapturedPoster
    from maptoposter.terrain import TerrainGrid
    from maptoposter.themes import Theme


logger = logging.getLogger(__name__)


POSTERS_DIR = "posters"


def _output_path(city: str, theme_name: str, output_format: str) -> str:
    """Poster path for city/theme/format with the current timestamp. Creates nothing."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    city_slug = city.lower().replace(" ", "_")
    ext = output_format.lower()
    filename = f"{city_slug}_{theme_name}_{timestamp}.{ext}"
    return str(Path(POSTERS_DIR) / filename)


def generate_output_filename(city: str, theme_name: str, output_format: str) -> str:
    """
    Generate unique output filename with city, theme, and datetime.
    """
    if not Path(POSTERS_DIR).exists():
        Path(POSTERS_DIR).mkdir(parents=True, exist_ok=True)
    return _output_path(city, theme_name, output_format)


def write_terrain_model(
    prepared: PreparedData,
    terrain_grid: TerrainGrid,
    crop_xlim: tuple[float, float],
    crop_ylim: tuple[float, float],
    output_file: str,
    width_mm: float,
    resolution_mm: float,
    base_mm: float,
    z_exaggeration: float,
    routes: list[NDArray[np.float64]] | None = None,
) -> ModelResult:
    """
    --format stl: write the 3D-printable model of the map crop (model3d.build_model).

    Roads: the edges the default render draws (reverse twins dropped), one
    compound path per class as for --road-render combined. Water: the "water"
    polygon layer, plus "ocean" with --ocean. Routes: --gpx (lat, lon)
    polylines, projected to the map CRS.
    """
    model_start = time.perf_counter()
    grid = model3d.model_grid(crop_xlim, crop_ylim, width_mm, resolution_mm)
    roads = _combined_road_paths(
        prepared["road_coords"], prepared["road_offsets"], prepared["road_classes"], ~prepared["road_twins"]
    )
    polygons = prepared["polygons"]
    water = [path for name in ("water", "ocean") if (layer := polygons.get(name)) for path in layer.paths()]
    route_lines: list[NDArray[np.float64]] = []
    if routes:
        to_map = Transformer.from_crs("EPSG:4326", prepared["crs"], always_xy=True)
        for route in routes:
            x, y = to_map.transform(route[:, 1], route[:, 0])
            route_lines.append(np.column_stack((np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))))
    logger.info("Building 3D model (%dx%d grid)...", grid.nx, grid.ny)
    result = model3d.build_model(
        Path(output_file), grid, model3d.resample_terrain(terrain_grid, grid), roads, water, route_lines, base_mm, z_exaggeration
    )
    logger.debug("Model stage took %.2fs", time.perf_counter() - model_start)
    return result


def _log_prepared_summary(prepared: PreparedData) -> None:
    """DEBUG: CRS and segment/polygon/line counts of a prepared bundle."""
    crs = prepared["crs"]
    logger.debug("CRS: %s", crs.to_string() if hasattr(crs, "to_string") else crs)
    logger.debug("Road segments: %d (%d reverse twins)", len(prepared["road_classes"]), int(prepared["road_twins"].sum()))
    for name, paths in prepared["polygons"].items():
        logger.debug("Polygon layer %s: %d", name, len(paths or []))
    for name, line_segments in prepared["lines"].items():
        logger.debug("Line layer %s: %d", name, len(line_segments or []))


def _cache_state(key: str) -> str:
    """'cached' or 'missing' for a cache key, by file existence only (nothing is read)."""
    return "cached" if Path(_cache_path(key)).exists() else "missing"


def _dry_run_report(
    args: argparse.Namespace,
    themes_to_generate: list[str],
    layers_config: LayersConfig,
    point: tuple[float, float] | None,
    compensated_dist: float,
    gpx_routes: Sequence[tuple[str, list[NDArray[np.float64]]]] = (),
    from_max_quality: AbstractSet[str] = frozenset(),
) -> None:
    """
    Log what a real run would do, without network access or any writes.

    `from_max_quality` (from _resolve_quality) names the settings that
    --max-quality set; they are marked "(--max-quality)".

    Only file-existence checks on the cache are made (plus reading the small
    cached coordinates entry). `point` is None when the coordinates are neither
    given on the command line nor cached, i.e. a real run would geocode them.
    """
    layers_hash = _layers_config_hash(layers_config)

    def mark(name: str) -> str:
        return " (--max-quality)" if name in from_max_quality else ""

    logger.info("\nDry run: no network access, cache writes or poster writes.")
    logger.info("Cache directory: %s", config.CACHE_DIR)
    logger.info("Themes (%d): %s", len(themes_to_generate), ", ".join(themes_to_generate))
    logger.info("Poster: %sx%s in, %s, radius %s m (fetch radius %.1f m)", args.width, args.height, args.format, args.distance, compensated_dist)
    logger.info("Layers config hash: %s", layers_hash)
    if args.format == "png":
        logger.info("PNG resolution: %d dpi%s", args.dpi, mark("dpi"))
    logger.info("Road render: %s%s", args.road_render, mark("road_render"))
    logger.info("Road twins: %s%s", args.road_twins, mark("road_twins"))
    logger.info("No text: %s", "yes (attribution only)" if args.no_text else "no")
    for gpx_path, file_routes in gpx_routes:
        logger.info("GPX: %s (%d lines, %d points)", gpx_path, len(file_routes), sum(len(r) for r in file_routes))
    if args.topo:
        logger.info("Topo: on, contour interval %s", f"{args.contour_interval} m" if args.contour_interval else "automatic")
    if args.topo or args.format == "stl":
        logger.info(
            "Elevation grid: %d cells, at most %d tiles, zoom at most %d%s",
            args.terrain_cells, args.terrain_max_tiles, args.terrain_max_zoom, mark("terrain"),
        )
    if args.format == "stl":
        logger.info(
            "3D model: %.1f mm wide, mesh resolution %s mm%s, base %s mm, z exaggeration %s",
            args.model_width_mm, args.mesh_resolution_mm, mark("mesh_resolution_mm"), args.base_mm, args.z_exaggeration,
        )
        # The grid depends only on the crop aspect, which is the poster aspect.
        grid = model3d.model_grid((0.0, args.width), (0.0, args.height), args.model_width_mm, args.mesh_resolution_mm)
        logger.info(
            "3D model: %.1f x %.1f mm footprint, %dx%d grid, %d triangles (%.1f MB STL)",
            grid.width_mm, grid.depth_mm, grid.nx, grid.ny, grid.triangle_count,
            (84 + grid.triangle_count * model3d.STL_DTYPE.itemsize) / 1e6,
        )
    if args.font_family:
        logger.info("Font: Google Font '%s' would be loaded (downloaded into %s if not cached)", args.font_family, font_management.FONTS_CACHE_DIR)

    if point is None:
        logger.info("Coordinates: not cached for %s, %s; they would be geocoded (network)", args.city, args.country)
        logger.info("Graph, layers and prepared bundle: cache state unknown until coordinates are known")
        logger.info("Overpass endpoints: %s", overpass_fallback.describe_endpoints(None))
        logger.info("Postpass: %s", postpass.describe())
        if args.topo or args.format == "stl":
            logger.info("Elevation tiles: cache state unknown until coordinates are known")
    else:
        logger.info("Coordinates: %s, %s", point[0], point[1])
        prepared_key = _prepared_key(point, compensated_dist, layers_hash, args.ocean)
        prepared_state = "cached" if Path(_prepared_path(prepared_key)).exists() else "missing"
        logger.info("Prepared bundle: %s (%s)", prepared_state, _cache_kind(prepared_key))
        # fetch_streets reads either key; a legacy graph pickle needs no download.
        streets_keys = (_streets_key(point, compensated_dist), _graph_key(point, compensated_dist))
        cached_streets = [k for k in streets_keys if _cache_state(k) == "cached"]
        logger.debug("Street network cache: %s", _cache_kind(cached_streets[0]) if cached_streets else "missing")
        raw = {"street network": "cached" if cached_streets else "missing"}
        for layer in [*layers_config["polygon_layers"], *layers_config["line_layers"]]:
            # fetch_features reads the feature layer file, else a GeoDataFrame pickle of an older version.
            features_key = _features_key(point, compensated_dist, layer["tags"], layer["name"])
            cached_layer = Path(_features_path(features_key)).exists() or _cache_state(features_key) == "cached"
            raw[layer["name"]] = "cached" if cached_layer else "missing"
        logger.info("Raw data: %s", ", ".join(f"{name} {state}" for name, state in raw.items()))
        if prepared_state == "cached":
            logger.info("Would load the prepared bundle; no fetch needed.")
        else:
            missing = [name for name, state in raw.items() if state == "missing"]
            if missing:
                logger.info("Would fetch (network): %s", ", ".join(missing))
            else:
                logger.info("Would rebuild the prepared bundle from cached raw data (no network).")
            logger.info("Would write cache: prepared bundle%s", ", " + ", ".join(missing) if missing else "")
        logger.info(
            "Overpass endpoints: %s",
            overpass_fallback.describe_endpoints(overpass_fallback.bbox_around(point, compensated_dist)),
        )
        logger.info("Postpass: %s", postpass.describe())
        if args.ocean:
            zip_state = "cached" if (config.CACHE_DIR / WATER_POLYGONS_ZIP_NAME).exists() else "missing (would download ~800MB)"
            logger.info("Ocean water-polygons dataset: %s", zip_state)
        if args.topo or args.format == "stl":
            # The map CRS is in the prepared bundle, which a dry run does not
            # read: a local azimuthal equidistant CRS gives about the same tiles.
            local_crs = f"+proj=aeqd +lat_0={point[0]} +lon_0={point[1]} +units=m +datum=WGS84"
            xlim, ylim = get_crop_limits(local_crs, point, Figure(figsize=(args.width, args.height)), compensated_dist)
            plan = terrain.plan_terrain(
                local_crs, xlim, ylim, config.CACHE_DIR / "terrain", args.terrain_cells, args.terrain_max_tiles, args.terrain_max_zoom
            )
            logger.info(
                "Elevation tiles (zoom %d): %d cached, %d would be downloaded",
                plan.zoom,
                len(plan.tiles) - len(plan.missing),
                len(plan.missing),
            )

    logger.info("Would write %d poster(s):", len(themes_to_generate))
    for theme_name in themes_to_generate:
        logger.info("  %s", _output_path(args.city, theme_name, args.format))


def print_examples() -> None:
    """Print usage examples."""
    print("""
City Map Poster Generator
=========================

Usage:
  python create_map_poster.py --city <city> --country <country> [options]

Examples:
  # Iconic grid patterns
  python create_map_poster.py -c "New York" -C "USA" -t noir -d 12000           # Manhattan grid
  python create_map_poster.py -c "Barcelona" -C "Spain" -t warm_beige -d 8000   # Eixample district grid

  # Waterfront & canals
  python create_map_poster.py -c "Venice" -C "Italy" -t blueprint -d 4000       # Canal network
  python create_map_poster.py -c "Amsterdam" -C "Netherlands" -t ocean -d 6000  # Concentric canals
  python create_map_poster.py -c "Dubai" -C "UAE" -t midnight_blue -d 15000     # Palm & coastline

  # Radial patterns
  python create_map_poster.py -c "Paris" -C "France" -t pastel_dream -d 10000   # Haussmann boulevards
  python create_map_poster.py -c "Moscow" -C "Russia" -t noir -d 12000          # Ring roads

  # Organic old cities
  python create_map_poster.py -c "Tokyo" -C "Japan" -t japanese_ink -d 15000    # Dense organic streets
  python create_map_poster.py -c "Marrakech" -C "Morocco" -t terracotta -d 5000 # Medina maze
  python create_map_poster.py -c "Rome" -C "Italy" -t warm_beige -d 8000        # Ancient street layout

  # Coastal cities
  python create_map_poster.py -c "San Francisco" -C "USA" -t sunset -d 10000    # Peninsula grid
  python create_map_poster.py -c "Sydney" -C "Australia" -t ocean -d 12000      # Harbor city
  python create_map_poster.py -c "Mumbai" -C "India" -t contrast_zones -d 18000 # Coastal peninsula

  # River cities
  python create_map_poster.py -c "London" -C "UK" -t noir -d 15000              # Thames curves
  python create_map_poster.py -c "Budapest" -C "Hungary" -t copper_patina -d 8000  # Danube split

  # List themes
  python create_map_poster.py --list-themes

Options:
  --city, -c        City name (required)
  --country, -C     Country name (required)
  --country-label   Override country text displayed on poster
  --theme, -t       Theme name (default: terracotta)
  --all-themes      Generate posters for all themes
  --distance, -d    Map radius in meters (default: 18000)
  --list-themes     List all available themes
  --verbose, -v     Log DEBUG detail (cache hits, timings, CRS, counts)
  --overpass-url    Primary Overpass API endpoint (fallbacks stay in place)
  --postpass        Opt in to Geofabrik Postpass as the last fallback (respect its terms)
  --dryrun          Show what would be fetched/written, then exit (no network, no writes)

Distance guide:
  4000-6000m   Small/dense cities (Venice, Amsterdam old center)
  8000-12000m  Medium cities, focused downtown (Paris, Barcelona)
  15000-20000m Large metros, full city view (Tokyo, Mumbai)

Available themes can be found in the 'themes/' directory.
Generated posters are saved to 'posters/' directory.
""")


# --format stl command line values: defaults and limits (model3d itself has no defaults).
STL_DEFAULT_WIDTH_MM = 150.0
STL_WIDTH_MM_RANGE = (10.0, 1000.0)
STL_DEFAULT_RESOLUTION_MM = 0.25
STL_RESOLUTION_MM_RANGE = (0.05, 2.0)
STL_DEFAULT_BASE_MM = 3.0
# At least 2 mm: water stops at model3d.WATER_FLOOR_MM (1.5 mm), so it is still 0.5 mm deep on the lowest ground.
STL_BASE_MM_RANGE = (2.0, 50.0)
STL_DEFAULT_Z_EXAGGERATION = 1.5
STL_Z_EXAGGERATION_RANGE = (0.1, 100.0)
# Grid vertices at most: about 2 triangles (100 bytes of STL) each.
STL_MAX_GRID_POINTS = 25_000_000

# --dpi: PNG resolution and its limits.
DEFAULT_DPI = 300
DPI_RANGE = (72, 1200)
# PNG pixels at most (width_in x height_in x dpi^2): about 1.2 GB as an RGBA raster.
MAX_PNG_PIXELS = 300_000_000

# --max-quality: the defaults it changes (an option given on the command line still wins).
MAX_QUALITY_DPI = 600
MAX_QUALITY_ROAD_RENDER: RoadRender = "separate"
MAX_QUALITY_ROAD_TWINS: RoadTwins = "keep"
MAX_QUALITY_MESH_RESOLUTION_MM = 0.1
# Elevation grid for --topo and --format stl: cells along the longer side, tile cap, highest zoom.
MAX_QUALITY_TERRAIN_CELLS = 1024
MAX_QUALITY_TERRAIN_MAX_TILES = 256
MAX_QUALITY_TERRAIN_MAX_ZOOM = 15


def _float_in_range(low: float, high: float) -> Callable[[str], float]:
    """argparse type: a float in [low, high]."""

    def parse_value(value: str) -> float:
        try:
            number = float(value)
        except ValueError:
            raise argparse.ArgumentTypeError(f"not a number: {value!r}") from None
        if not low <= number <= high:
            raise argparse.ArgumentTypeError(f"must be from {low:g} to {high:g}: {value!r}")
        return number

    return parse_value


def _resolve_quality(args: argparse.Namespace) -> set[str]:
    """
    Set the effective values of the options --max-quality changes.

    An option given on the command line (not None) stays as given. Else it
    takes its --max-quality value with --max-quality, or its normal default.
    With --topo or --format stl, also sets args.terrain_cells,
    args.terrain_max_tiles and args.terrain_max_zoom (not command line
    options; for terrain.load_terrain). Returns the names of the settings
    that came from --max-quality and apply to this output format ("terrain"
    for the three terrain values).
    """
    stl = args.format == "stl"
    applies = {"dpi": args.format == "png", "road_render": not stl, "road_twins": not stl, "mesh_resolution_mm": stl}
    from_max_quality: set[str] = set()
    for name, default, best in (
        ("dpi", DEFAULT_DPI, MAX_QUALITY_DPI),
        ("road_render", "combined", MAX_QUALITY_ROAD_RENDER),
        ("road_twins", "drop", MAX_QUALITY_ROAD_TWINS),
        ("mesh_resolution_mm", STL_DEFAULT_RESOLUTION_MM, MAX_QUALITY_MESH_RESOLUTION_MM),
    ):
        if getattr(args, name) is None:
            setattr(args, name, best if args.max_quality else default)
            if args.max_quality and applies[name]:
                from_max_quality.add(name)
    # terrain is a lazy import: read its defaults only when the grid is used.
    if args.topo or stl:
        if args.max_quality:
            args.terrain_cells = MAX_QUALITY_TERRAIN_CELLS
            args.terrain_max_tiles = MAX_QUALITY_TERRAIN_MAX_TILES
            args.terrain_max_zoom = MAX_QUALITY_TERRAIN_MAX_ZOOM
            from_max_quality.add("terrain")
        else:
            args.terrain_cells = terrain.TARGET_GRID_CELLS
            args.terrain_max_tiles = terrain.MAX_TILES
            args.terrain_max_zoom = terrain.MAX_ZOOM
    return from_max_quality


def _max_quality_summary(args: argparse.Namespace, from_max_quality: AbstractSet[str]) -> str:
    """The settings --max-quality changed, for the start-up info line ("" if none)."""
    parts = []
    if "dpi" in from_max_quality:
        parts.append(f"--dpi {args.dpi}")
    if "road_render" in from_max_quality:
        parts.append(f"--road-render {args.road_render}")
    if "road_twins" in from_max_quality:
        parts.append(f"--road-twins {args.road_twins}")
    if "mesh_resolution_mm" in from_max_quality:
        parts.append(f"--mesh-resolution-mm {args.mesh_resolution_mm:g}")
    if "terrain" in from_max_quality:
        parts.append(
            f"elevation grid {args.terrain_cells} cells, up to {args.terrain_max_tiles} tiles, zoom {args.terrain_max_zoom}"
        )
    return ", ".join(parts)


def _int_in_range(low: int, high: int) -> Callable[[str], int]:
    """argparse type: an int in [low, high]."""

    def parse_value(value: str) -> int:
        try:
            number = int(value)
        except ValueError:
            raise argparse.ArgumentTypeError(f"not an integer: {value!r}") from None
        if not low <= number <= high:
            raise argparse.ArgumentTypeError(f"must be from {low} to {high}: {value!r}")
        return number

    return parse_value


def _positive_float(value: str) -> float:
    """argparse type: a finite float > 0."""
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {value!r}") from None
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError(f"must be greater than 0: {value!r}")
    return number


def _positive_int(value: str) -> int:
    """argparse type: an int > 0."""
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an integer: {value!r}") from None
    if number <= 0:
        raise argparse.ArgumentTypeError(f"must be greater than 0: {value!r}")
    return number


def _degrees(limit: int) -> Callable[[str], float | None]:
    """argparse type: a coordinate (lat_lon_parser) from -limit to limit degrees. Empty text is no coordinate."""

    def parse_value(value: str) -> float | None:
        if not value:
            return None
        try:
            degrees: float = parse(value)
        except (ValueError, TypeError):
            # TypeError: lat_lon_parser raises it for some malformed text.
            raise argparse.ArgumentTypeError(f"not a coordinate: {value!r}") from None
        # Not "abs() > limit": this is also false for NaN.
        if not abs(degrees) <= limit:
            raise argparse.ArgumentTypeError(f"must be from -{limit} to {limit} degrees: {value!r}")
        return degrees

    return parse_value


# argparse types of --overpass-url and --postpass-url: they import the fetch
# module only when the option is given. Same names as the functions they
# call, as argparse names the type in its error ("invalid parse_url value").
def parse_overpass_url(value: str) -> str:
    """argparse type: overpass.parse_overpass_url."""
    return overpass_fallback.parse_overpass_url(value)


def parse_url(value: str) -> str:
    """argparse type: postpass.parse_url."""
    return postpass.parse_url(value)


def _configure_fetch(args: argparse.Namespace) -> None:
    """
    Give --overpass-url, --postpass and --postpass-url to the fetch modules (imports them).

    Before a download (prepare) or --dryrun only: a run from the capture
    cache downloads nothing and does not import them.
    """
    overpass_fallback.set_primary_url(args.overpass_url)
    postpass.configure(
        args.postpass or postpass.env_enabled(), postpass.DEFAULT_URL if args.postpass_url is None else args.postpass_url
    )


def _print_complete() -> None:
    print("\n" + "=" * 50)
    print("✓ Poster generation complete!")
    print("=" * 50)


def _skip_final_collection() -> None:
    """
    At exit, freeze the objects of the process (gc.freeze): the interpreter then skips their final garbage collection.

    The objects of matplotlib, numpy and pyproj make that collection take
    about 40 ms on an Apple M2. The process ends anyway: the memory goes
    back to the system. Objects freed by reference count are freed as before.
    """
    atexit.unregister(gc.freeze)
    atexit.register(gc.freeze)


def _progress(results: Iterable[str], total: int) -> Iterable[str]:
    """The --all-themes progress bar (tqdm) over results, the output files."""
    from maptoposter.progress import tqdm

    return cast("Iterable[str]", tqdm(results, total=total, desc="Rendering themes", unit="theme"))


def _render_from_captures(
    args: argparse.Namespace,
    themes_to_generate: list[str],
    prepared_key: str,
    options: RenderOptions,
    prepare: Callable[[], PreparedData],
    *,
    bundle_cached: bool = True,
) -> bool:
    """
    Render every poster from its cached capture (render.capture_cache), with no matplotlib import; True if done.

    Only when the prepared bundle file (cached, or just written by prepare())
    and the capture of every poster are cached, or derived from the template
    of its map (render.capture_template): a hit tells the poster is native
    (PNG, an opaque theme). Else False, with nothing logged or written: the run goes on as before, and
    render_poster still renders each poster that has a cached capture from it.
    Same posters and same log lines as that run. A failed render logs a
    warning and matplotlib draws that poster from prepare(), as render_poster does.
    bundle_cached: False just after prepare() wrote the bundle (a cold run):
    prepare_render_data then did not log that it used the cached bundle.
    """
    bundle_path = _prepared_path(prepared_key)
    render_png = capture_cache.render_function()
    if render_png is None or not capture_cache.enabled() or not Path(bundle_path).is_file():
        return False
    themes: list[Theme] = []
    posters: list[CapturedPoster] = []
    map_shared: bool = args.all_themes and len(themes_to_generate) > 1
    for theme_name in themes_to_generate:
        theme = read_theme_file(theme_name)
        key = None if theme is None else capture_cache.capture_key(bundle_path, theme, options)
        poster = None if key is None or theme is None else capture_template.load_or_derive(
            key, bundle_path, theme, options, report=False
        )
        if theme is None or poster is None:
            return False
        if map_shared and not posters:
            # The map of the first poster, computed once for all of them on a thread of its own while
            # this thread loads or derives the other captures. Wasted work only if one of them fails.
            render_png = capture_cache.shared_render_function_later(
                render_png, bundle_path, poster.layout_json, bands.thread_count()
            )
        themes.append(theme)
        posters.append(poster)

    if bundle_cached:
        # The line of prepare_render_data: the cached bundle is used as is.
        logger.info("✓ Using cached prepared render data")
    prepared: list[PreparedData] = []

    def fallback(job: ThemeJob) -> None:
        if not prepared:
            prepared.append(prepare())
        draw_matplotlib(prepared[0], job.theme, job.output_file, options)

    if args.all_themes:
        logger.info("Rendering %d themes in parallel...", len(themes))
        jobs: list[ThemeJob] = []
        for theme_name, theme in zip(themes_to_generate, themes, strict=True):
            log_loaded_theme(theme, theme_name)
            jobs.append(ThemeJob(theme, generate_output_filename(args.city, theme_name, args.format)))
        results = render_cached_themes(render_png, bundle_path, jobs, posters, options, fallback, map_shared=map_shared)
        for result_file in _progress(results, len(jobs)):
            logger.info("✓ Rendered %s", result_file)
    else:
        log_loaded_theme(themes[0], args.theme)
        job = ThemeJob(themes[0], generate_output_filename(args.city, args.theme, args.format))
        native_job = capture_cache.cached_job(
            render_png, bundle_path, job.theme, job.output_file, options, posters[0], lambda: fallback(job)
        )
        native_job.render_now(render_threads(), png_threads())
    return True


def _terminal_columns() -> int:
    """
    shutil.get_terminal_size().columns.

    argparse calls it for each parser, and importing shutil loads the bz2,
    lzma and zstd modules (about 3 ms on each run).
    """
    try:
        columns = int(os.environ["COLUMNS"])
    except KeyError, ValueError:
        columns = 0
    if columns <= 0:
        try:
            columns = os.get_terminal_size(sys.__stdout__.fileno() if sys.__stdout__ else -1).columns
        except OSError, ValueError:
            columns = 0
    return columns if columns > 0 else 80


class _HelpFormatter(argparse.RawDescriptionHelpFormatter):
    """RawDescriptionHelpFormatter that finds the terminal width with no shutil import."""

    def __init__(self, prog: str) -> None:
        super().__init__(prog, width=_terminal_columns() - 2)


def main() -> None:
    """Command-line entry point (the maptoposter command, python -m maptoposter and python create_map_poster.py)."""
    parser = argparse.ArgumentParser(
        description="Generate beautiful map posters for any city",
        color=True,
        suggest_on_error=True,
        formatter_class=_HelpFormatter,
        epilog="""
Examples:
  python create_map_poster.py --city "New York" --country "USA"
  python create_map_poster.py --city "New York" --country "USA" -l 40.776676 -73.971321 --theme neon_cyberpunk
  python create_map_poster.py --city Tokyo --country Japan --theme midnight_blue
  python create_map_poster.py --city Paris --country France --theme noir --distance 15000
  python create_map_poster.py --list-themes
        """,
    )

    parser.add_argument("--city", "-c", type=str, help="City name")
    parser.add_argument("--country", "-C", type=str, help="Country name")
    parser.add_argument(
        "--latitude",
        "-lat",
        dest="latitude",
        type=_degrees(90),
        help="Override latitude center point",
    )
    parser.add_argument(
        "--longitude",
        "-long",
        dest="longitude",
        type=_degrees(180),
        help="Override longitude center point",
    )
    parser.add_argument(
        "--country-label",
        dest="country_label",
        type=str,
        help="Override country text displayed on poster",
    )
    parser.add_argument(
        "--theme",
        "-t",
        type=str,
        default="terracotta",
        help="Theme name (default: terracotta)",
    )
    parser.add_argument(
        "--all-themes",
        "--All-themes",
        dest="all_themes",
        action="store_true",
        help="Generate posters for all themes",
    )
    parser.add_argument(
        "--distance",
        "-d",
        type=_positive_int,
        default=18000,
        help="Map radius in meters (default: 18000)",
    )
    parser.add_argument(
        "--width",
        "-W",
        type=_positive_float,
        default=12,
        help="Image width in inches (default: 12, max: 20 )",
    )
    parser.add_argument(
        "--height",
        "-H",
        type=_positive_float,
        default=16,
        help="Image height in inches (default: 16, max: 20)",
    )
    parser.add_argument(
        "--list-themes", action="store_true", help="List all available themes"
    )
    parser.add_argument(
        "--ocean",
        action="store_true",
        help=(
            "Fill in open sea/ocean (OSM's natural=water tags don't cover it, so "
            "coastal posters otherwise leave it empty). On first use, downloads the "
            "global OSM water-polygons dataset (~800MB zipped) to the cache directory; "
            "subsequent runs reuse it."
        ),
    )
    parser.add_argument(
        "--road-render",
        choices=ROAD_RENDER_MODES,
        help=(
            "Road drawing: combined (default; one compound path per road class, minor classes first) "
            "or separate (one path per road edge, in edge order; slower; the --max-quality default)"
        ),
    )
    parser.add_argument(
        "--road-twins",
        choices=ROAD_TWIN_MODES,
        help=(
            "Reverse twin road edges: drop (default; draw each two-way street once, thin roads wider) "
            "or keep (draw two-way streets once per direction; the --max-quality default). "
            "--road-render separate --road-twins keep gives the output of earlier versions"
        ),
    )
    parser.add_argument(
        "--no-text",
        action="store_true",
        help="Leave out the city, country and coordinates text and the divider line (the OpenStreetMap attribution stays)",
    )
    parser.add_argument(
        "--gpx",
        action="append",
        metavar="PATH",
        help='GPX file whose tracks and routes are drawn on the map (theme color "route", else "text"); repeatable',
    )
    parser.add_argument(
        "--topo",
        action="store_true",
        help=(
            "Draw contour lines and a subtle hillshade from AWS Terrain Tiles elevation data "
            "(free, no key; tiles are downloaded once into the cache directory)"
        ),
    )
    parser.add_argument(
        "--contour-interval",
        dest="contour_interval",
        type=_positive_float,
        metavar="METRES",
        help="Contour interval in meters for --topo (default: automatic, about 10-25 levels in view)",
    )
    parser.add_argument(
        "--display-city",
        "-dc",
        type=str,
        help="Custom display name for city (for i18n support)",
    )
    parser.add_argument(
        "--display-country",
        "-dC",
        type=str,
        help="Custom display name for country (for i18n support)",
    )
    parser.add_argument(
        "--font-family",
        type=str,
        help='Google Fonts family name (e.g., "Noto Sans JP", "Open Sans"). If not specified, uses local Roboto fonts.',
    )
    parser.add_argument(
        "--format",
        "-f",
        default="png",
        choices=["png", "svg", "pdf", "stl"],
        help="Output format for the poster (default: png); stl writes a 3D-printable terrain model of the map area instead",
    )
    parser.add_argument(
        "--dpi",
        type=_int_in_range(*DPI_RANGE),
        metavar="N",
        help=(
            f"PNG resolution in dots per inch (default: {DEFAULT_DPI}, {MAX_QUALITY_DPI} with --max-quality; "
            f"{DPI_RANGE[0]} to {DPI_RANGE[1]}); ignored for svg and pdf"
        ),
    )
    parser.add_argument(
        "--max-quality",
        action="store_true",
        help=(
            f"Best quality, more time and larger files: changes the defaults to --dpi {MAX_QUALITY_DPI}, "
            f"--road-render {MAX_QUALITY_ROAD_RENDER}, --road-twins {MAX_QUALITY_ROAD_TWINS}, "
            f"--mesh-resolution-mm {MAX_QUALITY_MESH_RESOLUTION_MM:g} and a finer elevation grid "
            f"({MAX_QUALITY_TERRAIN_CELLS} cells, up to {MAX_QUALITY_TERRAIN_MAX_TILES} tiles, zoom {MAX_QUALITY_TERRAIN_MAX_ZOOM}) "
            "for --topo and --format stl; options you give still win"
        ),
    )
    parser.add_argument(
        "--model-width-mm",
        type=_float_in_range(*STL_WIDTH_MM_RANGE),
        default=STL_DEFAULT_WIDTH_MM,
        metavar="MM",
        help=f"With --format stl: model width in mm (default: {STL_DEFAULT_WIDTH_MM:g}); the depth follows the poster aspect",
    )
    parser.add_argument(
        "--mesh-resolution-mm",
        type=_float_in_range(*STL_RESOLUTION_MM_RANGE),
        metavar="MM",
        help=(
            f"With --format stl: grid spacing in mm (default: {STL_DEFAULT_RESOLUTION_MM:g}, "
            f"{MAX_QUALITY_MESH_RESOLUTION_MM:g} with --max-quality; 0.05 to 2)"
        ),
    )
    parser.add_argument(
        "--base-mm",
        type=_float_in_range(*STL_BASE_MM_RANGE),
        default=STL_DEFAULT_BASE_MM,
        metavar="MM",
        help=f"With --format stl: solid base under the lowest point, in mm (default: {STL_DEFAULT_BASE_MM:g}; 2 to 50)",
    )
    parser.add_argument(
        "--z-exaggeration",
        type=_float_in_range(*STL_Z_EXAGGERATION_RANGE),
        default=STL_DEFAULT_Z_EXAGGERATION,
        metavar="X",
        help=f"With --format stl: vertical exaggeration of the relief (default: {STL_DEFAULT_Z_EXAGGERATION:g}; 0.1 to 100)",
    )
    parser.add_argument(
        "--svg-layers",
        action="store_true",
        help="With --format svg: one named Inkscape layer per road class and map layer (for plotters, cutters, editors)",
    )

    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Log DEBUG detail: cache hits/misses, CRS, counts, per-stage timings",
    )
    parser.add_argument(
        "--overpass-url",
        dest="overpass_url",
        type=parse_overpass_url,
        metavar="URL",
        help="Primary Overpass API endpoint (default: osmnx's https://overpass-api.de/api); fallbacks stay in place",
    )
    parser.add_argument(
        "--postpass",
        action="store_true",
        help="Opt in to Geofabrik Postpass as the last fallback after every Overpass endpoint (also MAPTOPOSTER_POSTPASS=1)",
    )
    parser.add_argument(
        "--postpass-url",
        dest="postpass_url",
        type=parse_url,
        metavar="URL",
        # The default is postpass.DEFAULT_URL (_configure_fetch): not read here, so that the parser does not import postpass.
        help="Postpass interpreter URL (default: https://postpass.geofabrik.de/api/interpreter); does not enable Postpass by itself",
    )
    parser.add_argument(
        "--dryrun",
        action="store_true",
        help="Validate arguments and report what would be fetched/written, then exit (no network, no writes)",
    )

    args = parser.parse_args()
    from_max_quality = _resolve_quality(args)
    if args.svg_layers and args.format != "svg":
        parser.error("--svg-layers needs --format svg")
    if args.format == "stl":
        if args.all_themes:
            parser.error("--all-themes does not apply to --format stl (the theme does not change the model)")
        # The grid depends only on the poster aspect (--width/--height are capped at 20 below).
        limits = (0.0, min(args.width, 20.0)), (0.0, min(args.height, 20.0))
        model_grid = model3d.model_grid(*limits, args.model_width_mm, args.mesh_resolution_mm)
        grid_points = model_grid.nx * model_grid.ny
        if grid_points > STL_MAX_GRID_POINTS:
            parser.error(
                f"the 3D model grid would have {grid_points:,} points (at most {STL_MAX_GRID_POINTS:,}); "
                "raise --mesh-resolution-mm or lower --model-width-mm"
                + (f" (--max-quality sets --mesh-resolution-mm {args.mesh_resolution_mm:g})"
                   if "mesh_resolution_mm" in from_max_quality else "")
            )
    if args.format == "png":
        # Same clamp as below: --width/--height are capped at 20.
        png_pixels = min(args.width, 20.0) * min(args.height, 20.0) * args.dpi**2
        if png_pixels > MAX_PNG_PIXELS:
            parser.error(
                f"the PNG would have about {png_pixels:,.0f} pixels (at most {MAX_PNG_PIXELS:,}); "
                "lower --dpi or the poster size"
            )
    configure_logging(args.verbose)
    _skip_final_collection()

    # If no arguments provided, show examples
    if len(sys.argv) == 1:
        print_examples()
        sys.exit(0)

    # List themes if requested
    if args.list_themes:
        list_themes()
        sys.exit(0)

    # Validate required arguments
    if not args.city or not args.country:
        logger.error("Error: --city and --country are required.\n")
        print_examples()
        sys.exit(1)

    # Enforce maximum dimensions
    if args.width > 20:
        logger.warning("⚠ Width %s exceeds the maximum allowed limit of 20. It's enforced as max limit 20.", args.width)
        args.width = 20.0
    if args.height > 20:
        logger.warning("⚠ Height %s exceeds the maximum allowed limit of 20. It's enforced as max limit 20.", args.height)
        args.height = 20.0

    available_themes = get_available_themes()
    if not available_themes:
        logger.error("No themes found in 'themes/' directory.")
        sys.exit(1)

    if args.all_themes:
        themes_to_generate = available_themes
    else:
        if args.theme not in available_themes:
            logger.error("Error: Theme '%s' not found.", args.theme)
            logger.error("Available themes: %s", ", ".join(available_themes))
            sys.exit(1)
        themes_to_generate = [args.theme]

    # Parse --gpx files before any fetch, so a bad file fails early.
    gpx_routes: list[tuple[str, list[NDArray[np.float64]]]] = []
    for gpx_path in args.gpx or []:
        try:
            gpx_routes.append((gpx_path, load_gpx(gpx_path)))
        except GpxError as e:
            logger.error("Error: %s", e)
            sys.exit(1)
    routes = [route for _, file_routes in gpx_routes for route in file_routes] or None

    print("=" * 50)
    print("City Map Poster Generator")
    print("=" * 50)
    if args.max_quality:
        logger.info("Max quality: %s", _max_quality_summary(args, from_max_quality) or "no default changed (all options given)")

    # Load custom fonts if specified (skipped by --dryrun: it may download)
    custom_fonts = None
    if args.font_family and not args.dryrun:
        custom_fonts = load_fonts(args.font_family)
        if not custom_fonts:
            logger.warning("⚠ Failed to load '%s', falling back to Roboto", args.font_family)

    # Get coordinates and generate poster
    try:
        compensated_dist = args.distance * (max(args.height, args.width) / min(args.height, args.width)) / 4

        if args.dryrun:
            dry_point: tuple[float, float] | None = None
            if args.latitude is not None and args.longitude is not None:
                dry_point = (args.latitude, args.longitude)
            else:
                # Read-only peek at the geocode cache; never geocodes.
                dry_cached = cache_get(_coords_key(args.city, args.country))
                if dry_cached:
                    dry_point = cast("tuple[float, float]", dry_cached)
            _configure_fetch(args)
            _dry_run_report(
                args, themes_to_generate, load_layers_config(), dry_point, compensated_dist, gpx_routes, from_max_quality
            )
            print("\n" + "=" * 50)
            print("✓ Dry run complete (nothing fetched or written)")
            print("=" * 50)
            sys.exit(0)

        if args.latitude is not None and args.longitude is not None:
            coords = (args.latitude, args.longitude)
            logger.info("✓ Coordinates: %s", ", ".join(str(i) for i in coords))
            logger.debug("Coordinate source: --latitude/--longitude")
        else:
            coords = get_coordinates(args.city, args.country)

        logger.info("\nGenerating map for %s, %s...", args.city, args.country)

        # Compensate the fetch radius so cropping to the poster aspect ratio still
        # covers the full requested viewport (same formula/keys as before, so
        # existing raw caches remain valid).
        logger.debug("Distance: requested %s m, compensated fetch radius %s m", args.distance, compensated_dist)

        layers_config = load_layers_config()
        layers_hash = _layers_config_hash(layers_config)
        logger.debug(
            "Layers config hash: %s (%d polygon layers, %d line layers)",
            layers_hash,
            len(layers_config["polygon_layers"]),
            len(layers_config["line_layers"]),
        )

        prepared_key = _prepared_key(coords, compensated_dist, layers_hash, args.ocean)

        # Ocean is not an Overpass-fetched layer, so it's never added to
        # layers.json/DEFAULT_LAYERS_CONFIG (that would create a bogus fetch_layers
        # job and shift layers_hash, invalidating every existing prepared cache).
        # Instead, inject it into a render-only copy of the polygon layer list here,
        # before dispatch, so it flows into both the single-theme render_poster call
        # and every --all-themes worker automatically via `render_layers_config`.
        # prepare_render_data() special-cased fetching/projecting it above and
        # stashed the result in the bundle's polygons["ocean"].
        render_layers_config: LayersConfig = layers_config
        if args.ocean:
            render_layers_config = {
                **layers_config,
                "polygon_layers": [
                    {
                        "name": "ocean",
                        "color_key": "ocean",
                        "fallback_key": "water",
                        "zorder": 0.45,
                    },
                    *layers_config["polygon_layers"],
                ],
            }

        def render_options(terrain_grid: TerrainGrid | None) -> RenderOptions:
            """The render settings of the run: the same for every theme."""
            return RenderOptions(
                coords,
                compensated_dist,
                args.format,
                render_layers_config,
                width=args.width,
                height=args.height,
                city=args.city,
                country=args.country,
                country_label=args.country_label,
                display_city=args.display_city,
                display_country=args.display_country,
                fonts=custom_fonts,
                road_render=args.road_render,
                road_twins=args.road_twins,
                no_text=args.no_text,
                svg_layers=args.svg_layers,
                routes=routes,
                terrain_grid=terrain_grid,
                contour_interval=args.contour_interval,
                dpi=args.dpi,
            )

        def prepare() -> PreparedData:
            _configure_fetch(args)
            return prepare_render_data(coords, compensated_dist, layers_config, ocean=args.ocean)

        # --topo needs the bundle's CRS for the elevation grid: not from the capture cache.
        capture_route = not args.topo and args.format == "png"
        bundle_cached = Path(_prepared_path(prepared_key)).is_file()
        if capture_route and _render_from_captures(
            args, themes_to_generate, prepared_key, render_options(None), prepare
        ):
            _print_complete()
            return

        prepared_start = time.perf_counter()
        prepared = prepare()
        logger.debug("Fetch + prepare total: %.2fs", time.perf_counter() - prepared_start)
        _log_prepared_summary(prepared)

        # A cold run: prepare() wrote the bundle; the captures can now come from a template.
        if capture_route and not bundle_cached and _render_from_captures(
            args, themes_to_generate, prepared_key, render_options(None), lambda: prepared, bundle_cached=False
        ):
            _print_complete()
            return

        # --topo: elevation grid over the same crop limits render_poster uses
        # (they depend only on the figure size), loaded once for every theme.
        terrain_grid: TerrainGrid | None = None
        # --format stl loads the same grid (topo implied), then writes the model instead of a poster.
        if args.topo or args.format == "stl":
            crop_xlim, crop_ylim = get_crop_limits(
                prepared["crs"], coords, Figure(figsize=(args.width, args.height)), compensated_dist,
                prepared.get("center_xy"),
            )
            terrain_grid = terrain.load_terrain(
                prepared["crs"], crop_xlim, crop_ylim, config.CACHE_DIR / "terrain", args.terrain_cells,
                max_tiles=args.terrain_max_tiles, max_zoom=args.terrain_max_zoom,
            )
            logger.info(
                "✓ Elevation grid ready (zoom %d, %dx%d cells)", terrain_grid.zoom, len(terrain_grid.x), len(terrain_grid.y)
            )
            if args.format == "stl":
                output_file = generate_output_filename(args.city, args.theme, args.format)
                model = write_terrain_model(
                    prepared, terrain_grid, crop_xlim, crop_ylim, output_file,
                    args.model_width_mm, args.mesh_resolution_mm, args.base_mm, args.z_exaggeration, routes,
                )
                logger.info(
                    "✓ Done! 3D model saved as %s: %.1f x %.1f x %.1f mm, %d triangles, %.1f MB",
                    output_file, model.width_mm, model.depth_mm, model.height_mm, model.triangles, model.file_bytes / 1e6,
                )
                print("\n" + "=" * 50)
                print("✓ Model generation complete!")
                print("=" * 50)
                return

        options = render_options(terrain_grid)

        if args.all_themes and not Path(_prepared_path(prepared_key)).exists():
            # Workers load the bundle from the cache file, which is not written
            # when a layer fetch failed (or the cache write failed). Render from
            # the in-memory bundle in this process instead.
            logger.info("Rendering %d themes sequentially (prepared data not cached)...", len(themes_to_generate))
            for theme_name in themes_to_generate:
                output_file = generate_output_filename(args.city, theme_name, args.format)
                render_poster(prepared, load_theme(theme_name), output_file, options)
                logger.info("✓ Rendered %s", output_file)
        elif args.all_themes:
            logger.info("Rendering %d themes in parallel...", len(themes_to_generate))
            # Load every theme JSON once in this process and pass the dict
            # itself to each render (and process-pool worker), instead of a
            # theme name each would have to re-read from disk.
            jobs = [
                ThemeJob(load_theme(theme_name), generate_output_filename(args.city, theme_name, args.format))
                for theme_name in themes_to_generate
            ]
            for result_file in _progress(render_all_themes(prepared_key, jobs, options, args.verbose), len(jobs)):
                logger.info("✓ Rendered %s", result_file)
        else:
            theme = load_theme(args.theme)
            output_file = generate_output_filename(args.city, args.theme, args.format)
            render_poster(prepared, theme, output_file, options)

        _print_complete()

    except Exception as e:  # noqa: BLE001 - top level: report any error and exit 1
        logger.error("\n✗ Error: %s", e)
        traceback.print_exc()
        sys.exit(1)
