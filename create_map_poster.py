#!/usr/bin/env python3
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
                               is built from the Overpass response by street_network.py
                               (no networkx graph).
  2. prepare_render_data()  - theme-independent preprocessing (projection, edge geometry
                               extraction, road classification and reverse twin flags as
                               flat road arrays, polygon layers converted to matplotlib
                               Path objects, line layers converted to Nx2 coordinate
                               arrays), cached as a single "prepared_v4" bundle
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

Usage:
  python create_map_poster.py --city <city> --country <country> [options]
  python create_map_poster.py --list-themes
  python create_map_poster.py                 (no arguments: print usage examples)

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
                              poster (see model3d.py): elevation as for --topo (implied),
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
                              overpass_fallback.py.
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
import hashlib
import io
import json
import logging
import math
import os
import pickle
import shutil
import struct
import sys
import threading
import time
import traceback
import zlib
from concurrent.futures import as_completed
from datetime import datetime
from pathlib import Path
from collections.abc import Buffer, Callable, Mapping, Sequence, Set as AbstractSet
from typing import TYPE_CHECKING, Any, Literal, NotRequired, ReadOnly, TypedDict, cast, override

# Heavy third-party modules: PEP 810 lazy imports. Each name is imported on its
# first use, never at module import. Warm-path rule: the warm path (cached
# prepared bundle -> render_poster) may use only pyproj's Transformer
# (get_crop_limits); every other name here is for the fetch/build path only.
# Never use these names at module level: that would import them eagerly.
lazy import geopandas as gpd
lazy import osmnx as ox
lazy import pyogrio
lazy import requests
lazy from geopy.geocoders import Nominatim
# osmnx 2.2.0 does not re-export this as ox.InsufficientResponseError.
lazy from osmnx._errors import InsufficientResponseError
lazy from pyproj import Transformer
lazy from shapely.geometry import box
# Also lazy: modules that only the fetch/build path uses. tqdm and
# ProcessPoolExecutor are imported where they are used, not here: the __main__
# block uses them, and flake8 (F851) flags a lazy name used at module level.
lazy from concurrent.futures import ThreadPoolExecutor
lazy from maptoposter.fetch import street_network
# --svg-layers (post-processing of the saved SVG file) and --gpx only.
lazy import xml.etree.ElementTree as ET
# --topo only: elevation tiles, contours and hillshade.
lazy from maptoposter import terrain
# --format stl only: the 3D-printable terrain model.
lazy from maptoposter import model3d

from maptoposter import config

import matplotlib

matplotlib.use("Agg")  # noqa: E402 - must be set before importing pyplot; also needed by spawned workers

# Slightly more aggressive path simplification than the 0.111 default. Measured
# effect on this project's output: RMSE 0.0 vs default (0 pixels differ) and a
# small (~2%, within run-to-run noise here) warm single-theme render time win.
# Set at module level so spawned --all-themes worker processes inherit it too.
matplotlib.rcParams["path.simplify_threshold"] = 1.0

import matplotlib.colors as mcolors  # noqa: E402
import numpy as np  # noqa: E402
from numpy.typing import ArrayLike, NDArray  # noqa: E402
from lat_lon_parser import parse  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg, RendererAgg  # noqa: E402
from matplotlib.collections import LineCollection, PathCollection  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.image import AxesImage  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.path import Path as MplPath  # noqa: E402
from matplotlib.transforms import Bbox, TransformedBbox  # noqa: E402
from PIL import Image  # noqa: E402
from zlib_ng import zlib_ng  # noqa: E402

from maptoposter import fonts as font_management  # noqa: E402
from maptoposter.fetch import overpass as overpass_fallback  # noqa: E402
from maptoposter.fetch import postpass  # noqa: E402
from maptoposter.fonts import load_fonts  # noqa: E402

if TYPE_CHECKING:
    # Only used for type hints. Not lazy imports: the FetchedLayers TypedDict
    # evaluates its annotations at class creation, which would import
    # networkx and geopandas at module import time.
    from geopandas import GeoDataFrame
    from matplotlib.backend_bases import RendererBase
    from networkx import MultiDiGraph
    from pyproj import CRS

    from maptoposter.model3d import ModelResult
    from maptoposter.terrain import TerrainGrid


logger = logging.getLogger(__name__)

_LOG_HANDLER_NAME = "maptoposter-stdout"


class _StdoutHandler(logging.Handler):
    """
    Log handler that writes the bare message to the *current* sys.stdout.

    sys.stdout is looked up on every emit (not captured at construction), so it
    keeps working when a caller (pytest capsys, contextlib.redirect_stdout)
    swaps sys.stdout after logging was configured.
    """

    @override
    def emit(self, record: logging.LogRecord) -> None:
        try:
            sys.stdout.write(self.format(record) + "\n")
            sys.stdout.flush()
        except Exception:
            self.handleError(record)


def configure_logging(verbose: bool = False) -> None:
    """
    Send this program's log records (this module's, font_management's, overpass_fallback's, postpass's and terrain's) to stdout.

    Call only from an entry point (the __main__ block, a worker-process
    initializer, a test fixture); importing this module never configures logging.
    Attaches one "%(message)s" handler to the two program loggers only, never to
    the root logger, so third-party libraries (matplotlib, urllib3, osmnx) stay
    quiet even with verbose=True. Idempotent: replaces a previous handler.

    Args:
        verbose: DEBUG level when True, INFO otherwise.
    """
    # The terrain logger by name: terrain.logger would import the --topo-only module.
    for log in (logger, font_management.logger, overpass_fallback.logger, postpass.logger, logging.getLogger("maptoposter.terrain")):
        # Match by name, not isinstance: re-running this file as __main__ (runpy)
        # defines a new _StdoutHandler class each time.
        for old in [h for h in log.handlers if h.get_name() == _LOG_HANDLER_NAME]:
            log.removeHandler(old)
        handler = _StdoutHandler()
        handler.set_name(_LOG_HANDLER_NAME)
        handler.setFormatter(logging.Formatter("%(message)s"))
        log.addHandler(handler)
        log.setLevel(logging.DEBUG if verbose else logging.INFO)


def _init_worker_logging(verbose: bool) -> None:
    """ProcessPoolExecutor initializer: spawned workers do not inherit logging config."""
    configure_logging(verbose)


class CacheError(Exception):
    """Raised when a cache operation fails."""


THEMES_DIR = font_management.resource_path("themes")
FONTS_DIR = "fonts"
POSTERS_DIR = "posters"
LAYERS_CONFIG_FILE = font_management.resource_path("layers.json")

FILE_ENCODING = "utf-8"

PREPARED_CACHE_VERSION = "prepared_v4"
# Bump whenever a street_network.StreetNetwork field changes.
STREETS_CACHE_VERSION = "streets_v1"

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

type OsmTags = dict[str, bool | str | list[str]]
"""OSM tag filter as passed to osmnx.features_from_point (key -> value or list of values)."""


class Theme(TypedDict):
    """Theme JSON (themes/*.json). Colors are any matplotlib color string."""

    bg: ReadOnly[str]
    text: ReadOnly[str]
    gradient_color: ReadOnly[str]
    water: ReadOnly[str]
    parks: ReadOnly[str]
    road_motorway: ReadOnly[str]
    road_primary: ReadOnly[str]
    road_secondary: ReadOnly[str]
    road_tertiary: ReadOnly[str]
    road_residential: ReadOnly[str]
    road_default: ReadOnly[str]
    name: NotRequired[ReadOnly[str]]
    description: NotRequired[ReadOnly[str]]
    # Optional layer colors, looked up through PolygonLayer/LineLayer color_key,
    # fallback_key and core_key.
    farmland: NotRequired[ReadOnly[str]]
    forest: NotRequired[ReadOnly[str]]
    grass: NotRequired[ReadOnly[str]]
    rail: NotRequired[ReadOnly[str]]
    rail_core: NotRequired[ReadOnly[str]]
    ocean: NotRequired[ReadOnly[str]]
    # Optional --gpx route color; falls back to "text".
    route: NotRequired[ReadOnly[str]]
    # --topo colors; both fall back to "text".
    contour: NotRequired[ReadOnly[str]]
    hillshade: NotRequired[ReadOnly[str]]


class PolygonLayer(TypedDict):
    """One entry of layers.json "polygon_layers"."""

    name: ReadOnly[str]
    # Missing only for the render-only "ocean" layer injected in __main__, which
    # is not Overpass-fetched.
    tags: NotRequired[ReadOnly[OsmTags]]
    color_key: ReadOnly[str]
    fallback_key: NotRequired[ReadOnly[str | None]]
    zorder: ReadOnly[float]


class LineLayer(TypedDict):
    """One entry of layers.json "line_layers"."""

    name: ReadOnly[str]
    tags: ReadOnly[OsmTags]
    color_key: ReadOnly[str]
    fallback_key: NotRequired[ReadOnly[str | None]]
    zorder: ReadOnly[float]
    linewidth: ReadOnly[float]
    core_key: NotRequired[ReadOnly[str | None]]
    core_width_ratio: NotRequired[ReadOnly[float]]


class LayersConfig(TypedDict):
    """Parsed layers.json."""

    polygon_layers: list[PolygonLayer]
    line_layers: list[LineLayer]


# Embedded fallback used when layers.json is missing (same pattern as
# load_theme's embedded terracotta fallback). Keep the "water" and "parks"
# entries' tags identical to their historical hard-coded values so their raw
# fetch_features() cache keys (derived from tag dict keys) stay valid.
DEFAULT_LAYERS_CONFIG: LayersConfig = {
    "polygon_layers": [
        {
            "name": "water",
            "tags": {"natural": ["water", "bay", "strait"], "waterway": "riverbank"},
            "color_key": "water",
            "fallback_key": None,
            "zorder": 0.5,
        },
        {
            "name": "farmland",
            "tags": {"landuse": ["farmland", "orchard", "vineyard"]},
            "color_key": "farmland",
            "fallback_key": "parks",
            "zorder": 0.6,
        },
        {
            "name": "forest",
            "tags": {"landuse": ["forest"], "natural": ["wood"]},
            "color_key": "forest",
            "fallback_key": "parks",
            "zorder": 0.65,
        },
        {
            "name": "grass",
            "tags": {"landuse": ["meadow", "village_green", "recreation_ground"], "natural": ["grassland"]},
            "color_key": "grass",
            "fallback_key": "parks",
            "zorder": 0.75,
        },
        {
            "name": "parks",
            "tags": {"leisure": "park", "landuse": "grass"},
            "color_key": "parks",
            "fallback_key": None,
            "zorder": 0.8,
        },
    ],
    "line_layers": [
        {
            "name": "rail",
            "tags": {"railway": ["rail", "subway", "tram", "light_rail"]},
            "color_key": "rail",
            "fallback_key": "road_secondary",
            "zorder": 1.05,
            "linewidth": 0.5,
            "core_key": "rail_core",
            "core_width_ratio": 0.4,
        },
    ],
}

# Road classification hierarchy shared by width + color assignment.
# Order matters and mirrors the original get_edge_colors_by_type/get_edge_widths_by_type.
_BASE_ROAD_WIDTHS: frozendict[str, float] = frozendict({
    "motorway": 1.2,
    "primary": 1.0,
    "secondary": 0.8,
    "tertiary": 0.6,
    "residential": 0.4,
    "default": 0.4,
})
# Road class codes of PreparedData["road_classes"]: index into this tuple.
ROAD_CLASSES: tuple[str, ...] = tuple(_BASE_ROAD_WIDTHS)

# --road-render modes. "separate": one LineCollection with one path per edge,
# in edge order (classes interleaved). "combined": one compound path per road
# class (see _combined_road_paths); faster, but not pixel-identical.
type RoadRender = Literal["separate", "combined"]
ROAD_RENDER_MODES: tuple[RoadRender, ...] = ("separate", "combined")
# Class draw order of "combined" mode: minor roads first, major roads on top.
# "default" goes under "residential" (same width; residential is the more
# specific class).
_COMBINED_ROAD_ORDER: tuple[str, ...] = ("default", "residential", "tertiary", "secondary", "primary", "motorway")
# --road-twins modes. The street network has one edge per direction of a
# two-way street (u->v and v->u, same coordinates reversed). "keep" draws both;
# "drop" draws the first of each pair only (see _road_twin_flags).
type RoadTwins = Literal["keep", "drop"]
ROAD_TWIN_MODES: tuple[RoadTwins, ...] = ("keep", "drop")
# Width multipliers for --road-twins drop, in both road render modes. A two-way
# street drawn twice (keep) blends its anti-aliased edges twice and looks
# heavier; drawn once it loses ink. Measured on Boston, Hong Kong, New York and
# Tokyo (noir and forest, road ink = sum of |poster - poster without roads|):
# without these factors drop keeps 0.86 of the ink of thin roads (mostly
# two-way), 0.95-0.97 of mid roads and 1.00 of major roads (mostly oneway).
# With them each class is within 1.2% of keep. Not applied with keep: combined
# keep is already 2-7% heavier than separate keep.
_TWIN_DROP_WIDTH_SCALE: frozendict[str, float] = frozendict({
    "motorway": 1.00,
    "primary": 1.00,
    "secondary": 1.04,
    "tertiary": 1.04,
    "residential": 1.18,
    "default": 1.18,
})

FONTS = load_fonts()


class PreparedData(TypedDict):
    """Theme-independent, pre-processed render data for a single (point, dist)."""

    # Road edges as flat arrays, in draw (edge) order: edge i is
    # road_coords[road_offsets[i]:road_offsets[i + 1]] (an Nx2 float64 view).
    # Flat arrays, not one ndarray per edge: a Tokyo bundle loads in 0.02 s, not 0.6 s.
    road_coords: np.ndarray  # (V, 2) float64
    road_offsets: np.ndarray  # (E + 1,) int64, starts at 0
    road_classes: np.ndarray  # (E,) uint8, index into ROAD_CLASSES
    # True for the reverse twin of an earlier edge (see _road_twin_flags);
    # --road-twins drop leaves these edges out.
    road_twins: np.ndarray  # (E,) bool
    # Matplotlib-native Path objects (exterior + interior rings as one compound
    # path each, mirroring geopandas' _PolygonPatch) so the warm render path can
    # draw them with a plain PathCollection without importing geopandas at all.
    # Keyed by polygon_layers[*].name (e.g. "water", "parks", "farmland", ...).
    polygons: dict[str, list[MplPath] | None]
    # Keyed by line_layers[*].name (e.g. "rail"); each value is a list of Nx2
    # numpy coordinate arrays, same shape as one road edge above.
    lines: dict[str, list[np.ndarray] | None]
    crs: Any


def _cache_path(key: str) -> str:
    """
    Generate a safe cache file path from a cache key.

    Args:
        key: Cache key identifier

    Returns:
        Path to cache file with .pkl extension
    """
    safe = key.replace(os.sep, "_")
    return str(Path(config.CACHE_DIR) / f"{safe}.pkl")


def _coords_key(city: str, country: str) -> str:
    """Cache key of a geocoded (city, country) center point."""
    return f"coords_{city.lower()}_{country.lower()}"


def _graph_key(point: tuple[float, float], dist: float) -> str:
    """Cache key of the raw osmnx street graph (legacy and fallback) for (point, compensated dist)."""
    return f"graph_{point[0]}_{point[1]}_{dist}"


def _streets_key(point: tuple[float, float], dist: float) -> str:
    """Cache key of the raw street network (street_network.StreetNetwork) for (point, compensated dist)."""
    return f"{STREETS_CACHE_VERSION}_{point[0]}_{point[1]}_{dist}"


def _features_key(point: tuple[float, float], dist: float, tags: OsmTags, name: str) -> str:
    """Cache key of one raw feature layer (derived from the tag dict keys)."""
    return f"{name}_{point[0]}_{point[1]}_{dist}_{'_'.join(tags.keys())}"


def _prepared_key(point: tuple[float, float], dist: float, layers_hash: str, ocean: bool) -> str:
    """Cache key of the prepared render bundle."""
    return f"{PREPARED_CACHE_VERSION}_{point[0]}_{point[1]}_{dist}_{layers_hash}" + ("_ocean" if ocean else "")


def _cache_kind(key: str) -> str:
    """
    Kind of a cache key, for log lines.

    Returns a fixed label, not part of the key: keys contain the map
    coordinates, which must not go to the log in clear text (CodeQL
    py/clear-text-logging-sensitive-data).
    """
    for kind in ("coords", "graph", STREETS_CACHE_VERSION, PREPARED_CACHE_VERSION):
        if key.startswith(f"{kind}_"):
            return kind
    return "feature layer"


# Module names in cache entries written before the modules moved into the
# maptoposter package (for example street_network.StreetNetwork), and their new names.
_PICKLE_MODULE_RENAMES: dict[str, str] = {
    "font_management": "maptoposter.fonts",
    "model3d": "maptoposter.model3d",
    "overpass_fallback": "maptoposter.fetch.overpass",
    "postpass": "maptoposter.fetch.postpass",
    "street_network": "maptoposter.fetch.street_network",
    "terrain": "maptoposter.terrain",
}


class _CacheUnpickler(pickle.Unpickler):
    """Unpickler that loads old cache entries: it maps the old module names to the package modules."""

    @override
    def find_class(self, module_name: str, global_name: str, /) -> object:
        # Called once per distinct global in a pickle (the pickler memoizes them), not per object.
        return super().find_class(_PICKLE_MODULE_RENAMES.get(module_name, module_name), global_name)


def cache_get(key: str) -> object:
    """
    Retrieve a cached object by key.

    Args:
        key: Cache key identifier

    Returns:
        Cached object if found, None otherwise

    Raises:
        CacheError: If cache read operation fails
    """
    try:
        path = _cache_path(key)
        if not Path(path).exists():
            logger.debug("cache miss: %s", _cache_kind(key))
            return None
        with Path(path).open("rb") as f:
            value = _CacheUnpickler(f).load()
        logger.debug("cache hit: %s", _cache_kind(key))
        return value
    except Exception as e:
        raise CacheError(f"Cache read failed: {e}") from e


def cache_set(key: str, value: object) -> None:
    """
    Store an object in the cache.

    Atomic: the pickle goes to a temporary file in the cache directory, which
    then replaces the entry (os.replace). A crash or a failed dump never
    leaves a partial entry that cache_get would then fail on, and a reader
    never sees a half-written file. No fsync: the cache can always be
    rebuilt, so durability on power loss is not worth the cost.

    Args:
        key: Cache key identifier
        value: Object to cache (must be picklable)

    Raises:
        CacheError: If cache write operation fails
    """
    try:
        if not Path(config.CACHE_DIR).exists():
            Path(config.CACHE_DIR).mkdir(parents=True, exist_ok=True)
        path = Path(_cache_path(key))
        # Unique per process and thread; not a .pkl name, so never read as an entry.
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            with tmp.open("wb") as f:
                pickle.dump(value, f, protocol=pickle.HIGHEST_PROTOCOL)
            tmp.replace(path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    except Exception as e:
        raise CacheError(f"Cache write failed: {e}") from e


# Font loading now handled by font_management.py module


def is_latin_script(text: str) -> bool:
    """
    Check if text is primarily Latin script.
    Used to determine if letter-spacing should be applied to city names.

    :param text: Text to analyze
    :return: True if text is primarily Latin script, False otherwise
    """
    if not text:
        return True

    latin_count = 0
    total_alpha = 0

    for char in text:
        if char.isalpha():
            total_alpha += 1
            # Latin Unicode ranges:
            # - Basic Latin: U+0000 to U+007F
            # - Latin-1 Supplement: U+0080 to U+00FF
            # - Latin Extended-A: U+0100 to U+017F
            # - Latin Extended-B: U+0180 to U+024F
            if ord(char) < 0x250:
                latin_count += 1

    # If no alphabetic characters, default to Latin (numbers, symbols, etc.)
    if total_alpha == 0:
        return True

    # Consider it Latin if >80% of alphabetic characters are Latin
    return (latin_count / total_alpha) > 0.8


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


def get_available_themes() -> list[str]:
    """
    Scans the themes directory and returns a list of available theme names.
    """
    if not Path(THEMES_DIR).exists():
        Path(THEMES_DIR).mkdir(parents=True, exist_ok=True)
        return []

    themes: list[str] = []
    for file in sorted(p.name for p in Path(THEMES_DIR).iterdir()):
        if file.endswith(".json"):
            theme_name = file[:-5]  # Remove .json extension
            themes.append(theme_name)
    return themes


def load_theme(theme_name: str = "terracotta") -> Theme:
    """
    Load theme from JSON file in themes directory.
    """
    theme_file = str(Path(THEMES_DIR) / f"{theme_name}.json")

    if not Path(theme_file).exists():
        logger.warning("⚠ Theme file '%s' not found. Using default terracotta theme.", theme_file)
        # Fallback to embedded terracotta theme
        return {
            "name": "Terracotta",
            "description": "Mediterranean warmth - burnt orange and clay tones on cream",
            "bg": "#F5EDE4",
            "text": "#8B4513",
            "gradient_color": "#F5EDE4",
            "water": "#A8C4C4",
            "parks": "#E8E0D0",
            "road_motorway": "#A0522D",
            "road_primary": "#B8653A",
            "road_secondary": "#C9846A",
            "road_tertiary": "#D9A08A",
            "road_residential": "#E5C4B0",
            "road_default": "#D9A08A",
        }

    with Path(theme_file).open(encoding=FILE_ENCODING) as f:
        theme = cast("Theme", json.load(f))
        logger.info("✓ Loaded theme: %s", theme.get("name", theme_name))
        if "description" in theme:
            logger.info("  %s", theme["description"])
        return theme


def load_layers_config() -> LayersConfig:
    """
    Load the declarative non-road layer configuration from layers.json.

    Falls back to the embedded DEFAULT_LAYERS_CONFIG (same pattern as
    load_theme's embedded terracotta fallback) if the file is missing.
    """
    if not Path(LAYERS_CONFIG_FILE).exists():
        logger.warning("⚠ Layers file '%s' not found. Using default layer configuration.", LAYERS_CONFIG_FILE)
        return DEFAULT_LAYERS_CONFIG

    with Path(LAYERS_CONFIG_FILE).open(encoding=FILE_ENCODING) as f:
        return cast("LayersConfig", json.load(f))


def _layers_config_hash(layers_config: Mapping[str, object]) -> str:
    """
    Short stable hash of the layers config, used in the prepared cache key so
    editing layers.json invalidates prepared_v4 bundles built from the old config.
    """
    canonical = json.dumps(layers_config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:8]


def _agg_buffer(renderer: RendererAgg) -> NDArray[np.uint8]:
    """The RGBA pixel buffer of an Agg renderer, top row first (writable view)."""
    # buffer_rgba has no type hints: bind it to a typed name before the call.
    buffer_rgba: Callable[[], memoryview] = renderer.buffer_rgba
    return np.asarray(buffer_rgba())


def _agg_over(color: NDArray[np.int32], alpha: NDArray[np.int32], pixel: NDArray[np.int32]) -> NDArray[np.int32]:
    """
    Agg's draw_image result for a straight-alpha RGBA image (color, alpha) over opaque pixels, with the same rounding.

    out = (((c << 8) - 255 p) a + (255 p << 8)) // (65280 + a); alpha 255 copies the color.
    """
    blended: NDArray[np.int32] = ((color * 256 - pixel * 255) * alpha + pixel * 65280) // (65280 + alpha)
    return np.where(alpha == 255, color, blended)


# _FadeImage: matplotlib resamples strips of this width (pixels). The last
# column of a strip can differ from the full image, unless it is the image's
# right edge; the other columns are the same.
FADE_STRIP_WIDTH = 4
# Columns at each image edge that can differ from the other columns (for
# example transparent when the image edge is near a pixel centre).
FADE_EDGE_COLUMNS = 2
# Below this image width (pixels) the plain drawing is used.
FADE_MIN_FAST_WIDTH = 4 * FADE_STRIP_WIDTH


class _FadeImage(AxesImage):
    """
    A gradient fade (create_gradient_fade): one color and one alpha per pixel row.

    On the Agg canvas, matplotlib resamples only three narrow strips of the
    image: at the left edge, at the centre and at the right edge. The edge
    columns come from the edge strips; all other columns are the same as the
    centre one. Each pixel row of the centre column is blended over the full
    width with a lookup table and Agg's integer formula (_agg_over). The
    pixels are the same as the plain AxesImage drawing, which resamples the
    full width. Other renderers (SVG, PDF) use the plain drawing.
    """

    @override
    def draw(self, renderer: RendererBase) -> None:
        if not self.get_visible():
            return
        if isinstance(renderer, RendererAgg) and self._draw_agg(renderer):
            return
        super().draw(renderer)

    def _draw_agg(self, renderer: RendererAgg) -> bool:
        """Blend into the Agg buffer. False if the plain drawing must be used instead."""
        clip = self.get_clip_box()
        if clip is None or not self.get_clip_on() or self.get_clip_path() is not None or self.get_alpha() is not None:
            return False
        buf = _agg_buffer(renderer)
        height, width = buf.shape[:2]
        left, right, bottom, top = self.get_extent()
        in_bbox = Bbox(np.array([[left, bottom], [right, top]]))
        out_bbox = TransformedBbox(in_bbox, self.get_transform())
        clipped = Bbox.intersection(out_bbox, clip)
        if clipped is None:
            return True
        source = self.get_array()
        if clipped.width < FADE_MIN_FAST_WIDTH or source is None:
            return False
        # _make_image (matplotlib's resampling) has no type hints: bind it to a typed name before the call.
        make_image: Callable[[ArrayLike, Bbox, TransformedBbox, Bbox], tuple[NDArray[np.uint8] | None, float, float, object]]
        make_image = getattr(self, "_make_image")
        # (pixels top row first, left pixel column, top pixel row) of each strip.
        strips: list[tuple[NDArray[np.uint8], int, int]] = []
        for x in (clipped.x0, (clipped.x0 + clipped.x1 - FADE_STRIP_WIDTH) / 2, clipped.x1 - FADE_STRIP_WIDTH):
            strip = Bbox(np.array([[x, clip.y0], [x + FADE_STRIP_WIDTH, clip.y1]]))
            image, image_x, image_y, _ = make_image(source, in_bbox, out_bbox, strip)
            if image is None:
                return True
            # Image row 0 is the bottom pixel row. Agg's draw_image truncates the position (C casts).
            strips.append((np.asarray(image)[::-1], int(image_x), int(height - (image_y + image.shape[0]))))
        (left_strip, image_x0, image_top), (centre, _, _), (right_strip, right_x, _) = strips
        image_x1 = right_x + right_strip.shape[1]
        # The image pixels inside Agg's clip box (rounded, inclusive).
        x0 = max(image_x0, math.floor(clip.x0 + 0.5), 0)
        x1 = min(image_x1, math.floor(clip.x1 + 0.5) + 1, width)
        y0 = max(image_top, math.floor(height - clip.y1 + 0.5), 0)
        y1 = min(image_top + centre.shape[0], math.floor(height - clip.y0 + 0.5) + 1, height)
        if x1 <= x0 or y1 <= y0:
            return True
        if not (buf[y0:y1, x0:x1, 3] == 255).all():
            return False
        rows = slice(y0 - image_top, y1 - image_top)
        inner_x0 = image_x0 + FADE_EDGE_COLUMNS
        inner_x1 = image_x1 - FADE_EDGE_COLUMNS
        edges = ((image_x0, left_strip[:, :FADE_EDGE_COLUMNS]), (inner_x1, right_strip[:, -FADE_EDGE_COLUMNS:]))
        for edge_x, edge in edges:
            e0 = max(edge_x, x0)
            e1 = min(edge_x + FADE_EDGE_COLUMNS, x1)
            if e1 > e0:
                pixels = edge[rows, e0 - edge_x:e1 - edge_x].astype(np.int32)
                block = buf[y0:y1, e0:e1, :3]
                block[...] = _agg_over(pixels[..., :3], pixels[..., 3:], block.astype(np.int32))
        # Between the edge columns: one lookup table per run of equal rows.
        region = buf[y0:y1, max(x0, inner_x0):min(x1, inner_x1)]
        src = centre[rows, 0]
        starts = np.flatnonzero(np.r_[True, (src[1:] != src[:-1]).any(axis=1)])
        pixel = np.arange(256, dtype=np.int32)[None, :, None]
        tables = _agg_over(src[starts, None, :3].astype(np.int32), src[starts, None, 3:].astype(np.int32), pixel).astype(np.uint8)
        for index, (start, end) in enumerate(zip(starts, [*starts[1:], len(src)])):
            block = region[start:end]
            for channel in range(3):
                block[..., channel] = tables[index, :, channel][block[..., channel]]
        return True


def create_gradient_fade(ax: Axes, color: str, location: str = "bottom", zorder: float = 10) -> None:
    """
    Creates a fade effect at the top or bottom of the map.

    The image is one column of 256 RGBA rows, one row per 8-bit alpha level,
    drawn with nearest-neighbour resampling. Each pixel row then changes by at
    most one level: no colour banding. A colormapped image with the default
    interpolation gives steps of two levels and costs more CPU.

    On the Agg canvas (PNG) the image is a _FadeImage: the same pixels as the
    plain AxesImage drawing for less CPU, because matplotlib resamples three
    narrow strips instead of the full width, and each pixel row (one color and
    alpha) is blended with a lookup table. SVG and PDF use the plain drawing.
    """
    rgb = np.round(np.array(mcolors.to_rgb(color)) * 255)
    gradient = np.empty((256, 1, 4), dtype=np.uint8)
    gradient[:, :, :3] = rgb

    if location == "bottom":
        gradient[:, 0, 3] = np.arange(255, -1, -1)
        extent_y_start: float = 0
        extent_y_end = 0.25
    else:
        gradient[:, 0, 3] = np.arange(256)
        extent_y_start = 0.75
        extent_y_end = 1.0

    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    y_range = ylim[1] - ylim[0]

    y_bottom = ylim[0] + y_range * extent_y_start
    y_top = ylim[0] + y_range * extent_y_end

    image = ax.imshow(
        gradient,
        extent=(xlim[0], xlim[1], y_bottom, y_top),
        aspect="auto",
        interpolation="nearest",
        zorder=zorder,
        origin="lower",
    )
    # Same image; only the PNG drawing is faster (see _FadeImage).
    image.__class__ = _FadeImage


def _classify_highway(highway: str | list[str] | None) -> str:
    """
    Classify a highway tag into a road-class label.

    Mirrors the priority order used by the original get_edge_colors_by_type /
    get_edge_widths_by_type functions, but produces a single label used to look
    up both width and (theme-dependent) color.
    """
    if isinstance(highway, list):
        highway = highway[0] if highway else "unclassified"
    if highway is None:
        highway = "unclassified"

    if highway in ("motorway", "motorway_link"):
        return "motorway"
    if highway in ("trunk", "trunk_link", "primary", "primary_link"):
        return "primary"
    if highway in ("secondary", "secondary_link"):
        return "secondary"
    if highway in ("tertiary", "tertiary_link"):
        return "tertiary"
    if highway in ("residential", "living_street", "unclassified"):
        return "residential"
    return "default"


def _theme_road_colors(theme: Theme) -> dict[str, str]:
    """Map road-class labels to this theme's colors."""
    return {
        "motorway": theme["road_motorway"],
        "primary": theme["road_primary"],
        "secondary": theme["road_secondary"],
        "tertiary": theme["road_tertiary"],
        "residential": theme["road_residential"],
        "default": theme["road_default"],
    }


def get_coordinates(city: str, country: str) -> tuple[float, float]:
    """
    Fetches coordinates for a given city and country using geopy.
    Includes rate limiting to be respectful to the geocoding service.
    """
    coords = _coords_key(city, country)
    cached = cache_get(coords)
    if cached:
        logger.info("✓ Using cached coordinates for %s, %s", city, country)
        logger.debug("Coordinate source: cache (%s) -> %s", coords, cached)
        return cast("tuple[float, float]", cached)

    logger.info("Looking up coordinates...")
    logger.debug("Coordinate source: Nominatim geocoder (cache key %s)", coords)
    geolocator = Nominatim(user_agent="city_map_poster", timeout=10)

    # Add a small delay to respect Nominatim's usage policy
    time.sleep(1)

    try:
        location = geolocator.geocode(f"{city}, {country}")
    except Exception as e:
        raise ValueError(f"Geocoding failed for {city}, {country}: {e}") from e

    if location:
        # Use getattr to safely access address (helps static analyzers)
        addr = getattr(location, "address", None)
        if addr:
            logger.info("✓ Found: %s", addr)
        else:
            logger.info("✓ Found location (address not available)")
        logger.info("✓ Coordinates: %s, %s", location.latitude, location.longitude)
        try:
            cache_set(coords, (location.latitude, location.longitude))
        except CacheError as e:
            logger.warning("%s", e)
        return (location.latitude, location.longitude)

    raise ValueError(f"Could not find coordinates for {city}, {country}")


def get_crop_limits(
    crs: Any, center_lat_lon: tuple[float, float], fig: Figure, dist: float
) -> tuple[tuple[float, float], tuple[float, float]]:
    """
    Crop inward to preserve aspect ratio while guaranteeing
    full coverage of the requested radius.

    Args:
        crs: Projected CRS (as used by the graph/prepared bundle) to project the
            center point into.
        center_lat_lon: (latitude, longitude) of the map center.
        fig: Matplotlib figure (used for its aspect ratio).
        dist: Requested radius in meters.
    """
    lat, lon = center_lat_lon

    # Project center point into the prepared data's CRS. Uses pyproj directly
    # (already a transitive dependency via geopandas) instead of osmnx, so this
    # warm-path call doesn't need to import osmnx.
    center_x, center_y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon, lat)

    fig_width, fig_height = fig.get_size_inches()
    aspect = fig_width / fig_height

    # Start from the *requested* radius
    half_x = dist
    half_y = dist

    # Cut inward to match aspect
    if aspect > 1:  # landscape → reduce height
        half_y = half_x / aspect
    else:  # portrait → reduce width
        half_x = half_y * aspect

    return (
        (center_x - half_x, center_x + half_x),
        (center_y - half_y, center_y + half_y),
    )


type Streets = street_network.StreetNetwork | MultiDiGraph
"""Street data of one area: a StreetNetwork, or an osmnx graph (legacy cache or fallback)."""


def _cached_streets(key: str) -> object:
    """cache_get for a street network key; an unreadable entry is a miss, with a warning."""
    try:
        return cache_get(key)
    except CacheError as e:
        # The cause only: a file error's message has the path, which has the coordinates.
        cause = e.__cause__ or e
        logger.warning("⚠ Ignoring an unreadable street network cache (%s): %s", _cache_kind(key), type(cause).__name__)
        return None


def _build_streets(point: tuple[float, float], dist: float) -> street_network.StreetNetwork | None:
    """
    Download and build the StreetNetwork, or None (with a warning) when the
    caller must use ox.graph_from_point: the builder is unavailable, or it
    failed with an internal error on a valid response.

    Raises:
        Download errors, and StreetNetworkError for bad street data.
    """
    unavailable = street_network.builder_unavailable_reason()
    if unavailable is not None:
        logger.warning("⚠ Street network builder unavailable (%s); using osmnx.graph_from_point.", unavailable)
        return None
    polygon, buffered = street_network.query_polygons(point, dist)
    try:
        responses = street_network.download_overpass_network(buffered)
    except Exception as e:
        if not postpass.active():
            raise
        logger.warning("⚠ Overpass failed for the street network (%s); trying Postpass", type(e).__name__)
        try:
            responses = postpass.street_responses(buffered)
        except postpass.PostpassError as pe:
            logger.warning("⚠ Postpass failed for the street network: %s", pe)
            raise e from None
    try:
        return street_network.build_street_network(responses, buffered, polygon, _highway_rank)
    except street_network.StreetNetworkError:
        raise
    except Exception as e:
        # A builder bug, not bad data. With ox.settings.use_cache (the
        # default) osmnx reads the same response from its own cache.
        logger.warning("⚠ Street network builder failed (%s: %s); using osmnx.graph_from_point.", type(e).__name__, e)
        return None


def fetch_streets(point: tuple[float, float], dist: float) -> Streets | None:
    """
    Fetch the street network from OpenStreetMap.

    Same network as ox.graph_from_point(point, dist, dist_type='bbox',
    network_type='all', truncate_by_edge=True), built by street_network from
    the Overpass response that osmnx's own downloader returns, and cached as a
    compact StreetNetwork (streets_v1 key). A graph pickle cached by an older
    version (graph key) is used as is, without a new download. If the
    installed osmnx lacks what the builder needs, or the builder fails with an
    internal error on a valid response, this falls back to ox.graph_from_point
    (cached under the graph key) with a warning. An unreadable cache entry is
    a miss, with a warning.

    Args:
        point: (latitude, longitude) tuple for center point
        dist: Distance in meters from center point

    Returns:
        StreetNetwork or MultiDiGraph, or None if the fetch fails (nothing is
        cached then, so the next run retries)
    """
    streets_key = _streets_key(point, dist)
    cached = _cached_streets(streets_key)
    if isinstance(cached, street_network.StreetNetwork):
        logger.info("✓ Using cached street network")
        return cached
    if cached is not None:
        logger.warning("⚠ Ignoring the cached street network: not a StreetNetwork")
    graph_key = _graph_key(point, dist)
    legacy = _cached_streets(graph_key)
    if legacy is not None:
        logger.info("✓ Using cached street network")
        return cast("MultiDiGraph", legacy)

    streets: Streets | None
    try:
        streets = _build_streets(point, dist)
        key = streets_key
        if streets is None:
            streets = ox.graph_from_point(point, dist=dist, dist_type='bbox', network_type='all', truncate_by_edge=True)
            key = graph_key
    except Exception as e:
        logger.error("Error while fetching the street network: %s", e)
        return None
    # Rate limit between requests
    time.sleep(0.5)
    try:
        cache_set(key, streets)
    except CacheError as e:
        logger.warning("%s", e)
    return streets


def fetch_features(point: tuple[float, float], dist: float, tags: OsmTags, name: str) -> GeoDataFrame | None:
    """
    Fetch geographic features (water, parks, etc.) from OpenStreetMap.

    Uses caching to avoid redundant downloads. Fetches features matching
    the specified OSM tags within distance from center point.

    Args:
        point: (latitude, longitude) tuple for center point
        dist: Distance in meters from center point
        tags: Dictionary of OSM tags to filter features
        name: Name for this feature type (for caching and logging)

    Returns:
        GeoDataFrame of features (empty if the area has none; cached like any
        other result), or None if the fetch fails (not cached, so it retries)
    """
    features = _features_key(point, dist, tags, name)
    cached = cache_get(features)
    if cached is not None:
        logger.info("✓ Using cached %s", name)
        return cast("GeoDataFrame", cached)

    try:
        data = _download_features(point, dist, tags, name)
        # Rate limit between requests
        time.sleep(0.3)
        try:
            cache_set(features, data)
        except CacheError as e:
            logger.warning("%s", e)
        return data
    except InsufficientResponseError as e:
        # osmnx also raises this for a malformed Overpass response (non-JSON or
        # non-dict body), which is a real failure. Only its "No matching
        # features" message means the area has no features for these tags.
        if not str(e).startswith("No matching features"):
            logger.error("OSMnx error while fetching features: %s", e)
            return None
        time.sleep(0.3)
        empty = gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
        logger.info("✓ No %s features in this area", name)
        try:
            cache_set(features, empty)
        except CacheError as cache_err:
            logger.warning("%s", cache_err)
        return empty
    except Exception as e:
        logger.error("OSMnx error while fetching features: %s", e)
        return None


def _download_features(point: tuple[float, float], dist: float, tags: OsmTags, name: str) -> GeoDataFrame:
    """
    ox.features_from_point, then Postpass (if on) when it fails.

    Raises:
        osmnx's error (Postpass off or failed too), or the "No matching
        features" InsufficientResponseError (real data: never Postpass).
    """
    try:
        return ox.features_from_point(point, tags=tags, dist=dist)
    except Exception as e:
        no_match = isinstance(e, InsufficientResponseError) and str(e).startswith("No matching features")
        if no_match or not postpass.active():
            raise
        logger.warning("⚠ Overpass failed for %s (%s); trying Postpass", name, type(e).__name__)
        try:
            return postpass.features(point, dist, tags)
        except postpass.PostpassError as pe:
            logger.warning("⚠ Postpass failed for %s: %s", name, pe)
            raise e from None


class FetchedLayers(TypedDict):
    """Raw (un-prepared) fetch results: the street network plus every configured layer."""

    streets: Streets | None
    polygons: dict[str, GeoDataFrame | None]
    lines: dict[str, GeoDataFrame | None]


def fetch_layers(point: tuple[float, float], dist: float, layers_config: LayersConfig) -> FetchedLayers:
    """
    Fetch the street network and every configured polygon/line layer concurrently.

    Each fetch still checks its own raw pickle cache first (cache_get), so this
    is cheap on warm runs and only hits the network for missing pieces. The
    per-request rate-limit sleeps in fetch_streets/fetch_features only run on
    actual network fetches, and now happen inside worker threads.

    ThreadPoolExecutor is capped at max_workers=3 (rather than one worker per
    job) to stay polite to the Overpass API now that the layer count is
    configurable and can grow past a handful.

    While the pool runs, osmnx's Overpass requests go through
    overpass_fallback (installed here, in the main thread, before the pool
    starts): fallback endpoints, per-endpoint limits and a circuit breaker.
    With Postpass on (opt-in), a fetch that fails on every Overpass endpoint
    then tries Postpass: one combined query for all layers of the area,
    one request at a time.

    Args:
        point: (latitude, longitude) tuple for center point
        dist: Distance in meters from center point (already "compensated" for crop)
        layers_config: Parsed layers.json (or DEFAULT_LAYERS_CONFIG), with
            "polygon_layers" and "line_layers" lists.

    Returns:
        FetchedLayers with the street network and one GeoDataFrame (or None on failure)
        per configured layer, keyed by layer name.
    """
    # Pre-warm the osmnx/geopandas/shapely import chain in this (main) thread
    # before dispatching the pool below. osmnx and geopandas are first used
    # inside fetch_streets/fetch_features/cache_get's unpickling, and importing the
    # same heavy extension-module chain for the first time concurrently from
    # multiple threads can deadlock Python's per-module import lock. `ox` is a
    # lazy import: this attribute access reifies it (imports osmnx and its
    # chain) here, before the pool starts. It is a no-op cost-wise once cached
    # in sys.modules. street_network (also lazy, used by fetch_streets) likewise.
    _ = ox.__name__, street_network.__name__
    from tqdm import tqdm

    polygon_layers = layers_config["polygon_layers"]
    line_layers = layers_config["line_layers"]

    jobs: dict[str, tuple[Callable[..., object], tuple[object, ...]]] = {"street network": (fetch_streets, (point, dist))}
    for layer in polygon_layers:
        jobs[f"polygon:{layer['name']}"] = (fetch_features, (point, dist, layer["tags"], layer["name"]))
    for layer in line_layers:
        jobs[f"line:{layer['name']}"] = (fetch_features, (point, dist, layer["tags"], layer["name"]))

    results: dict[str, Any] = {}
    with tqdm(
        total=len(jobs),
        desc="Fetching map data",
        unit="step",
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt}",
    ) as pbar:
        layer_tags = [layer["tags"] for layer in [*polygon_layers, *line_layers]]
        with (
            overpass_fallback.installed(),
            postpass.session(point, dist, layer_tags),
            ThreadPoolExecutor(max_workers=3) as executor,
        ):
            future_to_name = {executor.submit(fn, *fn_args): name for name, (fn, fn_args) in jobs.items()}
            for future in as_completed(future_to_name):
                name = future_to_name[future]
                results[name] = future.result()
                pbar.set_description(f"Downloaded {name}")
                pbar.update(1)

    return {
        "streets": results["street network"],
        "polygons": {layer["name"]: results[f"polygon:{layer['name']}"] for layer in polygon_layers},
        "lines": {layer["name"]: results[f"line:{layer['name']}"] for layer in line_layers},
    }


def _polygon_paths(gdf: GeoDataFrame | None, crs: Any) -> list[MplPath] | None:
    """
    Filter a features GeoDataFrame to Polygon/MultiPolygon geometries, project it
    into the given CRS, and convert every polygon into a matplotlib-native `Path`
    (exterior ring + interior/hole rings combined into one compound path each).

    This exactly mirrors how geopandas builds polygon patches internally
    (geopandas.plotting._PolygonPatch / _plot_polygon_collection), so the
    rendered fill is identical, but the result is a plain list of `Path`
    objects: pickling/unpickling it and drawing it via `PathCollection` never
    needs geopandas to be imported, unlike a GeoDataFrame.

    Returns None if there's nothing to draw.
    """
    if gdf is None or gdf.empty:
        return None

    polys = gdf[gdf.geometry.type.isin(["Polygon", "MultiPolygon"])]
    if polys.empty:
        return None

    polys = polys.to_crs(crs)

    paths: list[MplPath] = []
    for geom in polys.geometry:
        if geom is None or geom.is_empty:
            continue
        # geopandas' _sanitize_geoms() normalizes geometries before extracting
        # components (canonical ring start point/winding). Match that exactly:
        # it doesn't change the shape, but it does change per-vertex ordering,
        # which shows up as sub-pixel antialiasing differences at fill edges
        # if skipped.
        geom = geom.normalize()
        sub_polygons = geom.geoms if geom.geom_type == "MultiPolygon" else (geom,)
        for poly in sub_polygons:
            paths.append(
                MplPath.make_compound_path(
                    MplPath(np.asarray(poly.exterior.coords)[:, :2], closed=True),
                    *[
                        MplPath(np.asarray(ring.coords)[:, :2], closed=True)
                        for ring in poly.interiors
                    ],
                )
            )

    return paths or None


def _line_segments(gdf: GeoDataFrame | None, crs: Any) -> list[np.ndarray] | None:
    """
    Filter a features GeoDataFrame to LineString/MultiLineString geometries,
    project it into the given CRS, and flatten it into a list of Nx2 numpy
    coordinate arrays - the same plain-numpy shape used for road segments, so
    the render path can draw it with a LineCollection without geopandas.

    Returns None if there's nothing to draw.
    """
    if gdf is None or gdf.empty:
        return None

    lines = gdf[gdf.geometry.type.isin(["LineString", "MultiLineString"])]
    if lines.empty:
        return None

    lines = lines.to_crs(crs)

    segments: list[np.ndarray] = []
    for geom in lines.geometry:
        if geom is None or geom.is_empty:
            continue
        parts = geom.geoms if geom.geom_type == "MultiLineString" else (geom,)
        for line in parts:
            segments.append(np.asarray(line.coords)[:, :2])

    return segments or None


def _project_road_segments(g: MultiDiGraph) -> tuple[list[np.ndarray], list[str], Any]:
    """
    Project the street graph's edges and classify them by highway tag.

    Returns (segments, classes, crs): one Nx2 coordinate array and one road-class
    label per edge, and the projected CRS. The result is identical to running
    ox.project_graph(g) and walking the projected graph's edges, but it skips
    the graph -> GeoDataFrames -> graph round trip, which is most of the
    prepare-stage time. Edge geometries are projected in one pyproj call.
    """
    src_crs = g.graph["crs"]
    node_ids = list(g.nodes)
    node_attrs = [g.nodes[n] for n in node_ids]

    # Same CRS choice as ox.project_graph: project_gdf(to_crs=None) on the node points.
    node_gdf = gpd.GeoDataFrame(
        geometry=gpd.points_from_xy([d["x"] for d in node_attrs], [d["y"] for d in node_attrs]),
        crs=src_crs,
    )
    nodes_proj = ox.projection.project_gdf(node_gdf)
    crs = nodes_proj.crs
    node_coords = dict(zip(node_ids, zip(nodes_proj.geometry.x, nodes_proj.geometry.y)))

    # Keep the edge order of ox.project_graph's output (draw order affects pixels).
    # Its graph_from_gdfs adds the edges, in g.edges order, to an empty graph, so
    # node order becomes the order in which each node first appears as u or v,
    # and edges iterate grouped by u in that node order (stable within each u).
    edges = list(g.edges(keys=True, data=True))
    rank: dict[Any, int] = {}
    for u, v, _k, _data in edges:
        rank.setdefault(u, len(rank))
        rank.setdefault(v, len(rank))
    edges.sort(key=lambda e: rank[e[0]])

    segments: list[np.ndarray] = []
    classes: list[str] = []
    geom_index: list[int] = []
    geom_coords: list[np.ndarray] = []
    for u, v, _k, data in edges:
        geom = data.get("geometry")
        if geom is not None:
            geom_index.append(len(segments))
            geom_coords.append(np.asarray(geom.coords))
            segments.append(geom_coords[-1])  # placeholder, replaced by the projected coordinates below
        else:
            segments.append(np.array([node_coords[u], node_coords[v]]))
        classes.append(_classify_highway(data.get("highway", "unclassified")))

    if geom_coords:
        flat = np.concatenate(geom_coords)
        x, y = Transformer.from_crs(src_crs, crs, always_xy=True).transform(flat[:, 0], flat[:, 1])
        bounds = np.cumsum([len(c) for c in geom_coords])[:-1]
        for i, coords in zip(geom_index, np.split(np.column_stack((x, y)), bounds)):
            segments[i] = coords

    return segments, classes, crs


_ROAD_CLASS_RANK: frozendict[str, int] = frozendict({c: i for i, c in enumerate(_BASE_ROAD_WIDTHS)})


def _highway_rank(highway: str) -> int:
    """Road-class rank of a highway value (0 = motorway), for street_network's merged edges."""
    return _ROAD_CLASS_RANK[_classify_highway(highway)]


# Latitude limits of ox.projection.project_gdf's UTM choice (UPS beyond them).
_UTM_SOUTH_LIMIT = -80
_UTM_NORTH_LIMIT = 84
_UTM_LIMIT_MARGIN = 1e-6


def _street_crs(lon: np.ndarray, lat: np.ndarray) -> CRS:
    """
    CRS that ox.projection.project_gdf picks for these node points, as in
    _project_road_segments.

    project_gdf takes UPS if the points' centroid is beyond the UTM latitude
    limits, else gdf.estimate_utm_crs(), which reads only the total bounds. A
    centroid lies within the bounds, so when the bounds are inside the limits
    (with a margin for rounding) the two corner points give the same CRS
    without building a GeoDataFrame of every node.
    """
    lat_min, lat_max = float(lat.min()), float(lat.max())
    if _UTM_SOUTH_LIMIT + _UTM_LIMIT_MARGIN < lat_min and lat_max < _UTM_NORTH_LIMIT - _UTM_LIMIT_MARGIN:
        lon, lat = np.array([lon.min(), lon.max()]), np.array([lat_min, lat_max])
    node_gdf = gpd.GeoDataFrame(geometry=gpd.points_from_xy(lon, lat), crs=street_network.SOURCE_CRS)
    crs: CRS = ox.projection.project_gdf(node_gdf).crs  # geopandas has no type hints
    return crs


def _project_street_network(net: street_network.StreetNetwork) -> tuple[list[np.ndarray], list[str], CRS]:
    """
    Project a StreetNetwork and classify its edges by highway tag.

    Same result as _project_road_segments on the osmnx graph the network
    mirrors: same CRS, edge order and float64 coordinates (one pyproj call
    over every coordinate row, as for edge geometries there). Only the class
    of merged edges with mixed highway values can differ (see street_network).
    """
    n = net.n_nodes
    crs = _street_crs(net.lon[:n], net.lat[:n])
    x, y = Transformer.from_crs(street_network.SOURCE_CRS, crs, always_xy=True).transform(net.lon, net.lat)
    coords = np.column_stack((x, y))[net.edge_coords]
    # Slicing is ~3x faster than np.split here and gives the same views.
    bounds = net.edge_offsets.tolist()
    segments = [coords[a:b] for a, b in zip(bounds[:-1], bounds[1:])]
    class_of = [_classify_highway(h) for h in net.highway_values] + [_classify_highway("unclassified")]
    classes = [class_of[c] for c in net.highway.tolist()]
    return segments, classes, crs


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

    from tqdm import tqdm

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
    Reads directly out of the downloaded zip via GDAL's virtual filesystem
    (no extraction needed). The dataset's polygons can be enormous (a single
    sea can span an entire ocean basin) and the bbox= read is only an
    intersects() prefilter, so this clips geometries down to the exact bbox
    here, before projection - projecting a basin-spanning geometry first
    would be far more expensive.
    """
    zip_path = _ensure_water_polygons_zip()

    minx, miny, maxx, maxy = _ocean_bbox(point, dist)
    shp_uri = f"zip://{zip_path.resolve()}!/{WATER_POLYGONS_INTERNAL_SHP}"

    logger.info("Reading ocean/sea polygons for the requested area...")
    gdf = pyogrio.read_dataframe(shp_uri, bbox=(minx, miny, maxx, maxy))
    if gdf is None or gdf.empty:
        return None

    bbox_poly = box(minx, miny, maxx, maxy)
    gdf = gdf.copy()
    gdf["geometry"] = gdf.geometry.intersection(bbox_poly)
    gdf = gdf[~gdf.geometry.is_empty]
    if gdf.empty:
        return None

    return cast("GeoDataFrame", gdf)


def prepare_render_data(
    point: tuple[float, float], dist: float, layers_config: LayersConfig, ocean: bool = False
) -> PreparedData:
    """
    Build (or load from cache) the theme-independent data needed to render a poster.

    On a warm run this loads a single pickled bundle and does no networkx unpickling,
    no ox.project_graph, no ox.plot_graph, and no geopandas import (water/parks are
    stored as plain matplotlib Path lists, not GeoDataFrames). If the prepared cache
    is missing but the raw street network/water/parks caches exist, this rebuilds the bundle
    from those without any network access.

    Args:
        point: (latitude, longitude) tuple for map center
        dist: Compensated map radius in meters (same value used for the raw fetch caches)
        layers_config: Parsed layers.json (or DEFAULT_LAYERS_CONFIG). A short hash of
            this config is folded into the cache key so editing layers.json invalidates
            stale bundles. Deliberately never includes an "ocean" entry - ocean isn't
            an Overpass-fetched layer, so it's kept out of fetch_layers()'s job list
            and handled separately via the `ocean` flag below.
        ocean: When True, additionally fetch/clip/project the OSM water-polygons
            dataset for this area and store it in the bundle's polygons dict under
            "ocean" (see _fetch_ocean_gdf). Downloads a large dataset to CACHE_DIR
            on first use. Folded into the cache key (suffix "_ocean") so bundles
            built with and without it never collide. When False (default), this
            function's behavior, cache key, and warm-path imports are byte-for-byte
            unchanged from before --ocean existed.

    Returns:
        PreparedData bundle with projected road edges (flat arrays), classes and
        reverse twin flags and, per
        configured layer, matplotlib Path lists (polygons) or Nx2 coordinate
        arrays (lines).
    """
    layers_hash = _layers_config_hash(layers_config)
    key = _prepared_key(point, dist, layers_hash, ocean)
    cached = cache_get(key)
    if cached is not None:
        logger.info("✓ Using cached prepared render data")
        return cast(PreparedData, cached)

    fetch_start = time.perf_counter()
    fetched = fetch_layers(point, dist, layers_config)
    logger.debug("Fetch stage took %.2fs", time.perf_counter() - fetch_start)
    streets = fetched["streets"]
    if streets is None:
        raise RuntimeError("Failed to retrieve street network data.")
    logger.info("✓ All data retrieved successfully!")

    logger.info("Preparing render data (projecting + classifying roads)...")
    prepare_start = time.perf_counter()
    if isinstance(streets, street_network.StreetNetwork):
        segments, classes, crs = _project_street_network(streets)
    else:
        segments, classes, crs = _project_road_segments(streets)
    road_coords, road_offsets, road_classes = _flat_roads(segments, classes)

    polygons = {
        layer["name"]: _polygon_paths(fetched["polygons"].get(layer["name"]), crs)
        for layer in layers_config["polygon_layers"]
    }
    lines = {
        layer["name"]: _line_segments(fetched["lines"].get(layer["name"]), crs)
        for layer in layers_config["line_layers"]
    }

    if ocean:
        polygons["ocean"] = _polygon_paths(_fetch_ocean_gdf(point, dist), crs)

    bundle: PreparedData = {
        "road_coords": road_coords,
        "road_offsets": road_offsets,
        "road_classes": road_classes,
        "road_twins": _road_twin_flags(road_coords, road_offsets, road_classes),
        "polygons": polygons,
        "lines": lines,
        "crs": crs,
    }

    # None means the fetch failed (an area with no features gives an empty
    # GeoDataFrame). Do not cache a bundle with a missing layer, or the layer
    # stays missing from every later poster for this area.
    failed = [
        layer["name"] for layer in layers_config["polygon_layers"] if fetched["polygons"].get(layer["name"]) is None
    ] + [layer["name"] for layer in layers_config["line_layers"] if fetched["lines"].get(layer["name"]) is None]
    if failed:
        logger.warning(
            "⚠ Could not fetch: %s. The poster will not include them; prepared data not cached so the next run retries.",
            ", ".join(failed),
        )
        return bundle

    logger.debug("Prepare stage took %.2fs", time.perf_counter() - prepare_start)
    try:
        cache_set(key, bundle)
    except CacheError as e:
        logger.warning("%s", e)

    return bundle


# Fast (but still lossless) PNG compression: pixel content is identical, this
# only trades a slightly larger file for materially faster encoding.
PNG_COMPRESS_LEVEL = 1

# Rows per RGBA -> RGB step in _save_png_rgb: the RGB copy of a step is
# small next to the full image (256 rows x 7200 px is 5.5 MB) and stays in
# the CPU cache, so the steps are also a little faster than one full convert.
PNG_CONVERT_ROWS = 256


class _RawView(io.BytesIO):
    """
    File for savefig(format="raw"): keeps a view of the Agg buffer, not a copy.

    matplotlib's print_raw writes the whole buffer in one write() call; the
    view keeps the buffer alive after the renderer is dropped.
    """

    view = memoryview(b"")

    @override
    def write(self, buffer: Buffer, /) -> int:
        self.view = memoryview(buffer)
        return self.view.nbytes


def _save_png_rgb(fig: Figure, output_file: str, facecolor: str, bbox: Bbox, dpi: int) -> None:
    """
    Save the figure as an RGB PNG (no alpha channel).

    Only for an opaque facecolor: then every pixel is opaque and dropping alpha
    is lossless. An RGB PNG encodes faster and is smaller than matplotlib's
    RGBA PNG. Same single draw pass and crop as savefig(bbox_inches=bbox), and
    the same pixels, dpi and "Software" text chunk as matplotlib's PNG writer.

    Encoded here with zlib, not with Pillow's PNG encoder: every row has PNG filter
    type 0 (None), then one zlib stream at PNG_COMPRESS_LEVEL. Pillow picks a
    filter per row (adaptive), which costs time and on these posters (flat
    areas, thin anti-aliased lines) gives larger files. Tokyo -d 18000, noir,
    encode after the draw: 0.31 s CPU and 13.6 MB with Pillow, 0.23 s and
    8.7 MB here (zlib 1.2.12). The pixels are the same.

    The zlib stream comes from zlib-ng (the zlib_ng package), not from the
    zlib module: same format, about half the CPU time at level 1 (Tokyo:
    0.20 s -> 0.10 s), files about 30% larger (8.7 MB -> 11.4 MB).

    Memory: the scanlines are the only full-size copy. savefig(format="raw")
    gives a view of the Agg buffer (_RawView, no copy), Pillow converts it to
    RGB in steps of PNG_CONVERT_ROWS rows into the scanlines, then the view
    is released before the compress. The stream is compressed in one call:
    a zlib-ng compressobj fed in steps gives different (valid) bytes.
    Tokyo -d 18000 peak RSS: 543 MB -> 388 MB, --dpi 600: 1.64 GB -> 0.93 GB.
    """
    buf = _RawView()
    fig.savefig(buf, format="raw", facecolor=facecolor, bbox_inches=bbox, dpi=dpi)
    # The pixel size the Agg canvas used for the cropped figure: same rounding
    # as matplotlib's FigureCanvasBase.get_width_height (truncate, +1e-8 tolerance).
    width, height = int(bbox.width * dpi + 1e-8), int(bbox.height * dpi + 1e-8)
    if buf.view.nbytes != width * height * 4:
        raise RuntimeError(f"raw buffer is {buf.view.nbytes} bytes, expected {width}x{height} RGBA")
    raw = np.frombuffer(buf.view, dtype=np.uint8).reshape(height, 4 * width)  # No copy.
    del buf
    # One scanline per row: the filter type byte (0), then the RGB bytes.
    scanlines = np.empty((height, 1 + 3 * width), dtype=np.uint8)
    scanlines[:, 0] = 0
    for top in range(0, height, PNG_CONVERT_ROWS):
        rows = min(PNG_CONVERT_ROWS, height - top)
        rgba = Image.frombuffer("RGBA", (width, rows), raw[top:top + rows], "raw", "RGBA", 0, 1)
        # Pillow drops alpha about 6x faster than a strided numpy copy.
        scanlines[top:top + rows, 1:] = np.asarray(rgba.convert("RGB")).reshape(rows, 3 * width)
    del raw, rgba
    idat = zlib_ng.compress(scanlines, PNG_COMPRESS_LEVEL)
    del scanlines
    software = f"Matplotlib version{matplotlib.__version__}, https://matplotlib.org/"
    pixels_per_meter = int(dpi / 0.0254 + 0.5)  # Same rounding as Pillow's pHYs chunk.
    with Path(output_file).open("wb") as f:
        f.write(_PNG_SIGNATURE)
        f.write(_png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)))  # 8-bit RGB
        f.write(_png_chunk(b"tEXt", b"Software\0" + software.encode("latin-1")))
        f.write(_png_chunk(b"pHYs", struct.pack(">IIB", pixels_per_meter, pixels_per_meter, 1)))  # 1: per meter
        f.write(_png_chunk(b"IDAT", idat))
        f.write(_png_chunk(b"IEND", b""))


_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    """One PNG chunk: length, type, data and the CRC-32 of type and data."""
    crc = zlib.crc32(data, zlib.crc32(chunk_type))
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


_SVG_NS = "http://www.w3.org/2000/svg"
_INKSCAPE_NS = "http://www.inkscape.org/namespaces/inkscape"


def _road_layer_id(road_class: str) -> str:
    """SVG layer id of a road class (--svg-layers), e.g. "roads-motorway"."""
    return f"roads-{road_class}"


def _add_svg_layers(svg_file: str, labels: Mapping[str, str]) -> None:
    """
    Make the labelled groups of a saved SVG file Inkscape layers (--svg-layers).

    Matplotlib writes an artist's gid as the id of its <g>. Each <g> with an id
    in labels gets inkscape:groupmode="layer" and inkscape:label. An image
    keeps its gid on the <image> element: its clip group (a <g> with no id and
    only the image) becomes the layer, or a new <g> is put around the image;
    the image id gets an "-image" suffix. Everything else stays as matplotlib
    wrote it (same prefixes, XML declaration and DOCTYPE). Only for our own
    (trusted) SVG output. Atomic: written to a temporary file, then os.replace.

    Args:
        svg_file: SVG file written by fig.savefig(format="svg").
        labels: Layer label by group id.
    """
    path = Path(svg_file)
    text = path.read_text(encoding=FILE_ENCODING)
    for _event, (prefix, uri) in ET.iterparse(io.StringIO(text), events=("start-ns",)):
        ET.register_namespace(prefix, uri)
    ET.register_namespace("inkscape", _INKSCAPE_NS)
    root = ET.fromstring(text)
    group_tag = f"{{{_SVG_NS}}}g"
    layers: list[ET.Element] = []
    for parent in list(root.iter()):
        for index, child in enumerate(parent):
            gid = child.get("id", "")
            if gid not in labels:
                continue
            if child.tag == group_tag:
                layers.append(child)
                continue
            child.set("id", f"{gid}-image")
            if parent.tag == group_tag and parent.get("id") is None and len(parent) == 1:
                layer = parent
            else:
                layer = ET.Element(group_tag)
                layer.tail = child.tail
                parent[index] = layer
                layer.append(child)
            layer.set("id", gid)
            layers.append(layer)
    for layer in layers:
        layer.set(f"{{{_INKSCAPE_NS}}}groupmode", "layer")
        layer.set(f"{{{_INKSCAPE_NS}}}label", labels[layer.get("id", "")])
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(text[: text.index("<svg")] + ET.tostring(root, encoding="unicode") + "\n", encoding=FILE_ENCODING)
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _flat_roads(segments: list[np.ndarray], classes: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Road edges as (coords (V, 2) float64, offsets (E + 1,) int64, class codes (E,) uint8)."""
    lengths = np.fromiter(map(len, segments), dtype=np.int64, count=len(segments))
    offsets = np.zeros(len(segments) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    coords = np.concatenate(segments).reshape(-1, 2) if segments else np.zeros((0, 2))
    code_of = {c: i for i, c in enumerate(ROAD_CLASSES)}
    codes = np.fromiter(map(code_of.__getitem__, classes), dtype=np.uint8, count=len(classes))
    return np.ascontiguousarray(coords, dtype=np.float64), offsets, codes


def _road_segments(prepared: PreparedData, edges: NDArray[np.intp] | None = None) -> list[np.ndarray]:
    """Nx2 views of the road edges (all edges, or the given edge indices), for LineCollection."""
    coords = prepared["road_coords"]
    bounds = prepared["road_offsets"].tolist()
    if edges is None:
        return [coords[a:b] for a, b in zip(bounds[:-1], bounds[1:])]
    return [coords[bounds[i]:bounds[i + 1]] for i in edges.tolist()]


def _mix64(x: NDArray[np.uint64]) -> NDArray[np.uint64]:
    """splitmix64 finalizer, element-wise (uint64 arithmetic wraps)."""
    x = x ^ (x >> np.uint64(30))
    x = x * np.uint64(0xBF58476D1CE4E5B9)
    x = x ^ (x >> np.uint64(27))
    x = x * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


# Twin pairing by orientation of the hash: 0 (forward < reverse) pairs with 1
# and 1 with 0; 2 (a segment equal to its own reverse) pairs with another 2.
_TWIN_ORIENTATION_PARTNER = (1, 0, 2)


def _road_twin_flags(coords: np.ndarray, offsets: np.ndarray, classes: np.ndarray) -> NDArray[np.bool_]:
    """
    Reverse twin flag of each road edge, for --road-twins drop.

    A twin is an edge whose coordinates are exactly (bit for bit) the reverse
    of an earlier edge of the same road class. Pairs are one to one: the
    earlier edge of each pair is not a twin, the later one is, so the result
    depends only on edge order. Edges without an exact reversed twin (oneway
    edges, parallel edges with other geometry, self-loops) are not twins.
    Exact duplicates in the same direction are not twins.

    Vectorized: a 64-bit hash of each edge, forward and reversed, groups the
    candidates by one key of (class, length, hash pair); every pair is then
    confirmed by an exact compare, so a hash collision can only keep an edge.
    Only groups of more than two candidates (rare) use a Python loop.

    Args:
        coords: (V, 2) float64 road coordinates (PreparedData["road_coords"]).
        offsets: (E + 1,) edge offsets into coords.
        classes: (E,) road class codes.
    """
    n = len(offsets) - 1
    twins = np.zeros(n, dtype=bool)
    lengths = np.diff(offsets)
    nonempty = np.flatnonzero(lengths)
    if len(nonempty) < 2:
        return twins
    starts = offsets[:-1]
    bits = np.ascontiguousarray(coords, dtype=np.float64).view(np.uint64)
    seg_of_vertex = np.repeat(np.arange(n), lengths)
    pos = (np.arange(len(bits)) - starts[seg_of_vertex]).astype(np.uint64)
    rpos = (lengths[seg_of_vertex] - 1).astype(np.uint64) - pos
    point = _mix64(bits[:, 0] ^ _mix64(bits[:, 1]))
    step = np.uint64(0x9E3779B97F4A7C15)
    fwd = np.add.reduceat(_mix64(point + pos * step), starts[nonempty])
    rev = np.add.reduceat(_mix64(point + rpos * step), starts[nonempty])
    cls = classes[nonempty]
    orientation = np.where(fwd < rev, 0, np.where(fwd > rev, 1, 2))
    low, high = np.minimum(fwd, rev), np.maximum(fwd, rev)
    length = lengths[nonempty]
    meta = (cls.astype(np.uint64) << np.uint64(32)) | length.astype(np.uint64)
    group_key = _mix64(low + _mix64(high + _mix64(meta)))
    # A stable sort keeps edge order inside a group (nonempty is ascending).
    order = np.argsort(group_key, kind="stable")
    sorted_key = group_key[order]
    new_group = np.ones(len(order), dtype=bool)
    new_group[1:] = sorted_key[1:] != sorted_key[:-1]
    group_start = np.flatnonzero(new_group)
    group_size = np.diff(np.append(group_start, len(order)))

    # Groups of two: the later segment is the twin if the orientations pair.
    first = order[group_start[group_size == 2]]
    second = order[group_start[group_size == 2] + 1]
    pairs = orientation[second] == np.asarray(_TWIN_ORIENTATION_PARTNER)[orientation[first]]
    kept_more: list[int] = []
    dropped_more: list[int] = []
    # Larger groups: greedy one-to-one pairing in edge order.
    for start, size in zip(group_start[group_size > 2].tolist(), group_size[group_size > 2].tolist()):
        unpaired: tuple[list[int], list[int], list[int]] = ([], [], [])
        for member in order[start:start + size].tolist():
            waiting = unpaired[_TWIN_ORIENTATION_PARTNER[orientation[member]]]
            if waiting:
                kept_more.append(waiting.pop(0))
                dropped_more.append(member)
            else:
                unpaired[orientation[member]].append(member)
    kept = np.concatenate([first[pairs], np.array(kept_more, dtype=np.intp)])
    dropped = np.concatenate([second[pairs], np.array(dropped_more, dtype=np.intp)])
    # Confirm: same class, same length and segment b is exactly segment a reversed.
    same = (cls[kept] == cls[dropped]) & (length[kept] == length[dropped])
    a, b = nonempty[kept][same], nonempty[dropped][same]
    if len(b) == 0:
        return twins
    pair_len = lengths[b]
    pair_start = np.cumsum(pair_len) - pair_len
    pair_of = np.repeat(np.arange(len(b)), pair_len)
    k = np.arange(int(pair_len.sum())) - pair_start[pair_of]
    equal = (bits[starts[b][pair_of] + k] == bits[starts[a][pair_of] + pair_len[pair_of] - 1 - k]).all(axis=1)
    twins[b[np.logical_and.reduceat(equal, pair_start)]] = True
    return twins


def _combined_road_paths(
    coords: np.ndarray, offsets: np.ndarray, classes: np.ndarray, edges: NDArray[np.bool_]
) -> list[tuple[str, MplPath]]:
    """
    Build one compound path per road class, for --road-render combined.

    Each selected edge becomes one MOVETO followed by LINETOs. Edges keep their
    order inside a class. Classes come in _COMBINED_ROAD_ORDER; classes with no
    vertices are left out. Edges with fewer than two points draw nothing (as
    in a LineCollection). NaN vertices are kept: Agg breaks the line at them,
    as it does for the per-edge paths. Built with numpy only (no per-edge
    objects).

    Args:
        coords: (V, 2) road coordinates (PreparedData["road_coords"]).
        offsets: (E + 1,) edge offsets into coords.
        classes: (E,) road class codes (index into ROAD_CLASSES).
        edges: (E,) True for the edges to draw.

    Returns:
        (road class, compound path) pairs in draw order.
    """
    lengths = np.diff(offsets)
    codes = np.full(len(coords), MplPath.LINETO, dtype=MplPath.code_type)
    codes[offsets[:-1][lengths > 0]] = MplPath.MOVETO
    # Per vertex: class code of its edge, or a code no class has for edges not drawn.
    vertex_class = np.repeat(np.where(edges, classes, len(ROAD_CLASSES)), lengths)
    paths: list[tuple[str, MplPath]] = []
    for road_class in _COMBINED_ROAD_ORDER:
        mask = vertex_class == ROAD_CLASSES.index(road_class)
        if mask.any():
            paths.append((road_class, MplPath(coords[mask], codes[mask])))
    return paths


def _add_road_artists(
    ax: Axes,
    prepared: PreparedData,
    theme: Theme,
    scale_factor: float,
    road_render: RoadRender,
    road_twins: RoadTwins,
    svg_layers: bool = False,
) -> None:
    """
    Add the road layer at zorder 1.

    "separate": one LineCollection, one path per edge in edge order. With
    svg_layers, one LineCollection per road class instead (edge order inside
    a class, classes in _COMBINED_ROAD_ORDER), so each class is one SVG group.
    "combined": one PathCollection per road class (one compound path each),
    drawn in _COMBINED_ROAD_ORDER. Same colors, widths and default
    cap/join style and antialiasing as the LineCollection. Pixels differ only
    where segments overlap (Agg rasterizes the class once, so overlaps blend
    once) and where the class draw order changes which road is on top.
    road_twins "drop" leaves out the edges flagged in PreparedData["road_twins"]
    and scales the widths by _TWIN_DROP_WIDTH_SCALE.

    A PathCollection, not a PathPatch: Agg's draw_path simplifies paths of 128
    or more vertices (path.simplify_threshold) and moves road pixels;
    draw_path_collection does not simplify, as for the LineCollection.
    agg.path.chunksize does not apply to collections.

    svg_layers sets the gid of each per-class artist to _road_layer_id(class).
    """
    road_colors_by_class = _theme_road_colors(theme)
    widths = {c: w * (_TWIN_DROP_WIDTH_SCALE[c] if road_twins == "drop" else 1.0) for c, w in _BASE_ROAD_WIDTHS.items()}
    classes = prepared["road_classes"]
    draw = ~prepared["road_twins"] if road_twins == "drop" else np.ones(len(classes), dtype=bool)
    logger.debug("Road edges: drawing %d of %d (road twins: %s)", int(draw.sum()), len(classes), road_twins)
    if road_render == "combined":
        paths = _combined_road_paths(prepared["road_coords"], prepared["road_offsets"], classes, draw)
        for road_class, path in paths:
            ax.add_collection(
                PathCollection(
                    [path],
                    facecolors="none",
                    edgecolors=road_colors_by_class[road_class],
                    linewidths=widths[road_class] * scale_factor,
                    # A PathCollection defaults to patch.antialiased, a LineCollection to lines.antialiased.
                    antialiaseds=matplotlib.rcParams["lines.antialiased"],
                    zorder=1,
                    gid=_road_layer_id(road_class) if svg_layers else None,
                ),
                autolim=False,
            )
        return

    edges = None if road_twins == "keep" else np.flatnonzero(draw)
    if svg_layers:
        edge_codes = classes if edges is None else classes[edges]
        segments = _road_segments(prepared, edges)
        for road_class in _COMBINED_ROAD_ORDER:
            picked = np.flatnonzero(edge_codes == ROAD_CLASSES.index(road_class)).tolist()
            if picked:
                ax.add_collection(
                    LineCollection(
                        [segments[i] for i in picked],
                        colors=road_colors_by_class[road_class],
                        linewidths=widths[road_class] * scale_factor,
                        zorder=1,
                        gid=_road_layer_id(road_class),
                    ),
                    autolim=False,
                )
        return

    edge_classes = classes if edges is None else classes[edges]
    # One RGBA row per edge from the class colors: to_rgba_array converts each
    # class color once, not once per edge.
    edge_colors = mcolors.to_rgba_array([road_colors_by_class[c] for c in ROAD_CLASSES])[edge_classes]
    edge_widths = np.array([widths[c] for c in ROAD_CLASSES])[edge_classes] * scale_factor

    line_collection = LineCollection(_road_segments(prepared, edges), colors=edge_colors, zorder=1)
    # Set after construction: the collection scales the dash pattern once per
    # linewidth at each set_linewidth/set_linestyle call; the constructor
    # calls both.
    line_collection.set_linewidth(edge_widths)
    ax.add_collection(line_collection, autolim=False)


# --gpx: namespaces of GPX 1.1 and 1.0; "" is a file without a namespace.
GPX_NAMESPACES = frozenset({"http://www.topografix.com/GPX/1/1", "http://www.topografix.com/GPX/1/0", ""})
# Route line width in points at the 12 in reference size (scaled like roads).
ROUTE_LINEWIDTH = 2.0
# Above roads (1) and line layers (~1.05), below the gradient fades (10) and text (11).
ROUTE_ZORDER = 9


class GpxError(ValueError):
    """A --gpx file that cannot be used. The message names the file and is one line."""


def load_gpx(path: str) -> list[NDArray[np.float64]]:
    """
    Parse one GPX file into polylines of (lat, lon) points.

    Each track segment (trk/trkseg/trkpt) and each route (rte/rtept) gives one
    (N, 2) float64 array with N >= 2; a one-point segment is skipped (it draws
    no line). Waypoints (wpt) are ignored. GPX 1.1, GPX 1.0 and files without a
    namespace are accepted.

    The file is untrusted input. A DOCTYPE declaration is rejected when expat
    reports its start, before its internal subset is read, so no entity is
    defined or expanded ("billion laughs"); a GPX file never needs one. expat
    does not fetch external entities.

    Raises:
        GpxError: The file cannot be read, is not GPX XML, has a DOCTYPE, has a
            point with a missing, non-numeric, non-finite or out-of-range lat/lon,
            or has no track segment or route with two or more points.
    """
    try:
        data = Path(path).read_bytes()
    except OSError as e:
        raise GpxError(f"GPX file '{path}': cannot read it: {e.strerror or e}") from e

    class _NoDoctypeBuilder(ET.TreeBuilder):
        def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
            raise GpxError(f"GPX file '{path}': DOCTYPE declarations are not allowed")

    parser = ET.XMLParser(target=_NoDoctypeBuilder())
    try:
        parser.feed(data)
        root: ET.Element = parser.close()
    except ET.ParseError as e:
        raise GpxError(f"GPX file '{path}': not valid XML: {e}") from e

    ns, _, local = root.tag.rpartition("}")
    ns = ns.removeprefix("{")
    if local != "gpx" or ns not in GPX_NAMESPACES:
        raise GpxError(f"GPX file '{path}': not a GPX 1.0 or 1.1 file (root element {root.tag[:80]!r})")
    p = f"{{{ns}}}" if ns else ""
    polylines = [seg.findall(f"{p}trkpt") for seg in root.iterfind(f"{p}trk/{p}trkseg")]
    polylines += [rte.findall(f"{p}rtept") for rte in root.iterfind(f"{p}rte")]
    if not any(polylines):
        raise GpxError(f"GPX file '{path}': no track or route points")

    routes: list[NDArray[np.float64]] = []
    for points in polylines:
        coords = np.empty((len(points), 2), dtype=np.float64)
        for i, point in enumerate(points):
            for j, (name, limit) in enumerate((("lat", 90.0), ("lon", 180.0))):
                raw = point.get(name)
                if raw is None:
                    raise GpxError(f"GPX file '{path}': a point has no {name} attribute")
                try:
                    value = float(raw)
                except ValueError:
                    raise GpxError(f"GPX file '{path}': {name} {raw[:40]!r} is not a number") from None
                if not math.isfinite(value) or abs(value) > limit:
                    raise GpxError(f"GPX file '{path}': {name} {raw[:40]!r} is out of range")
                coords[i, j] = value
        if len(coords) >= 2:
            routes.append(coords)
    if not routes:
        raise GpxError(f"GPX file '{path}': no track segment or route with two or more points")
    return routes


def _add_route_artists(
    ax: Axes,
    routes: list[NDArray[np.float64]],
    crs: Any,
    theme: Theme,
    scale_factor: float,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    gid: str | None = None,
) -> None:
    """
    Add the --gpx routes ((lat, lon) arrays from load_gpx) as one LineCollection at ROUTE_ZORDER.

    Color: theme "route", else theme "text". Logs a warning when no route point
    is inside xlim/ylim (the map area); the routes are still drawn.
    """
    lat = np.concatenate([route[:, 0] for route in routes])
    lon = np.concatenate([route[:, 1] for route in routes])
    x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon, lat)
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    inside = (x >= xlim[0]) & (x <= xlim[1]) & (y >= ylim[0]) & (y <= ylim[1])
    if not inside.any():
        logger.warning("⚠ No GPX route point is inside the map area; check the map center and --distance.")
    segments = np.split(np.column_stack((x, y)), np.cumsum([len(route) for route in routes])[:-1])
    ax.add_collection(
        LineCollection(
            segments,
            colors=theme.get("route") or theme["text"],
            linewidths=ROUTE_LINEWIDTH * scale_factor,
            capstyle="round",
            joinstyle="round",
            zorder=ROUTE_ZORDER,
            gid=gid,
        ),
        autolim=False,
    )


# --topo drawing. Hillshade: a single-color overlay whose alpha grows with the
# shade (0 on flat ground and slopes facing the light), above the background
# and below water (0.5). Contours: above the polygon layers, below roads (1).
HILLSHADE_AZIMUTH_DEG = 315.0
HILLSHADE_ALTITUDE_DEG = 45.0
HILLSHADE_MAX_ALPHA = 0.25
# Real slopes at poster scale are shallow; exaggerate them so hills show.
HILLSHADE_VERT_EXAG = 3.0
HILLSHADE_ZORDER = 0.4
# Rows of the hillshade blended at once on the Agg canvas (bounds the temporary arrays).
HILLSHADE_BAND_ROWS = 64
CONTOUR_ZORDER = 0.9
# Alpha of contours drawn in the theme "text" color (no "contour" key).
CONTOUR_FALLBACK_ALPHA = 0.35
# Line widths before scale_factor, as for roads.
CONTOUR_WIDTH = 0.25
INDEX_CONTOUR_WIDTH = 0.5


def _hillshade_alpha(grid: TerrainGrid) -> NDArray[np.float64]:
    """
    Overlay alpha (0..HILLSHADE_MAX_ALPHA) of a terrain grid: shade relative to flat ground.

    Same normals and light direction as matplotlib's LightSource.hillshade,
    without its per-image contrast stretch (which would tint flat ground).
    Sea (< 0 m) is drawn flat.
    """
    light = mcolors.LightSource(azdeg=HILLSHADE_AZIMUTH_DEG, altdeg=HILLSHADE_ALTITUDE_DEG)
    elevation = np.maximum(grid.elevation.astype(np.float64), 0.0) * HILLSHADE_VERT_EXAG
    # Row 0 is south, so the y spacing is positive (LightSource assumes north-up rows).
    e_dy, e_dx = np.gradient(elevation, float(grid.y[1] - grid.y[0]), float(grid.x[1] - grid.x[0]))
    normal = np.stack([-e_dx, -e_dy, np.ones_like(elevation)], axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    direction = light.direction
    intensity = normal @ direction
    shade = np.clip(1.0 - intensity / direction[2], 0.0, 1.0)
    alpha: NDArray[np.float64] = shade * HILLSHADE_MAX_ALPHA
    return alpha


def _upsample_bilinear(grid: NDArray[np.float32], u: NDArray[np.float64], v: NDArray[np.float64]) -> NDArray[np.float32]:
    """grid sampled at fractional columns u and rows v (bilinear, edges clamped): shape (len(v), len(u))."""
    ny, nx = grid.shape
    u = np.clip(u, 0.0, nx - 1.0)
    v = np.clip(v, 0.0, ny - 1.0)
    c0 = np.minimum(u.astype(np.intp), max(nx - 2, 0))
    r0 = np.minimum(v.astype(np.intp), max(ny - 2, 0))
    fu = (u - c0).astype(np.float32)
    fv = (v - r0).astype(np.float32)[:, None]
    c1 = np.minimum(c0 + 1, nx - 1)
    r1 = np.minimum(r0 + 1, ny - 1)
    rows = grid[r0] * (1 - fv) + grid[r1] * fv
    out: NDArray[np.float32] = rows[:, c0] * (1 - fu) + rows[:, c1] * fu
    return out


class _HillshadeImage(AxesImage):
    """
    The --topo hillshade: one color whose alpha follows the shade (hillshade_alpha).

    On the Agg canvas (PNG) it is drawn by blending the color into the pixel
    buffer with numpy: a bilinear upsample of the alpha grid to the device
    pixels, then out = pixel + (color - pixel) * alpha in integer math.
    matplotlib's image path resamples and color-converts a full-poster RGBA
    float image instead: about 0.5 s CPU on a 12x16 in poster, against about
    0.1 s here. Other renderers (SVG, PDF) and pixels that are not opaque
    (a transparent theme background) use the plain AxesImage drawing.
    """

    hillshade_alpha: NDArray[np.float32]
    hillshade_rgb: tuple[int, int, int]

    @override
    def draw(self, renderer: RendererBase) -> None:
        if not self.get_visible():
            return
        if isinstance(renderer, RendererAgg) and self._draw_agg(renderer):
            return
        super().draw(renderer)

    def _draw_agg(self, renderer: RendererAgg) -> bool:
        """Blend into the Agg buffer. False if the plain drawing must be used instead."""
        buf = _agg_buffer(renderer)
        height, width = buf.shape[:2]
        left, right, bottom, top = self.get_extent()
        (dx0, dy0), (dx1, dy1) = self.get_transform().transform(np.array([[left, bottom], [right, top]]))
        clip = self.get_clip_box() or self.axes.bbox
        x0 = max(math.floor(max(min(dx0, dx1), clip.x0)), 0)
        x1 = min(math.ceil(min(max(dx0, dx1), clip.x1)), width)
        y0 = max(math.floor(max(min(dy0, dy1), clip.y0)), 0)
        y1 = min(math.ceil(min(max(dy0, dy1), clip.y1)), height)
        if x1 <= x0 or y1 <= y0:
            return True
        region = buf[height - y1:height - y0, x0:x1]
        if not (region[..., 3] == 255).all():
            return False
        # The same pixels as 32-bit words (one RGBA pixel each); the buffer is C-contiguous.
        region32 = buf.view(np.uint32)[height - y1:height - y0, x0:x1, 0]
        ny, nx = self.hillshade_alpha.shape
        # Pixel centres in grid cell units (cell centres at 0..n-1); buffer rows go top-down.
        u = (np.arange(x0, x1) + 0.5 - dx0) / (dx1 - dx0) * nx - 0.5
        v = (np.arange(y1 - 1, y0 - 1, -1) + 0.5 - dy0) / (dy1 - dy0) * ny - 0.5
        first = region32[0, 0]
        uniform = (region32 == first).all()
        if uniform:
            # Usual case: only the axes background is below (zorder < HILLSHADE_ZORDER),
            # so every pixel is one color. One table lookup per pixel: 257 alpha levels.
            levels = np.arange(257, dtype=np.int32)[:, None]
            pixel = region[0, 0].astype(np.int32)
            table = pixel + (((np.array(self.hillshade_rgb + (255,), dtype=np.int32) - pixel) * levels) >> 8)
            table[:, 3] = pixel[3]
            words = np.ascontiguousarray(table.astype(np.uint8)).view(np.uint32)[:, 0]
        # Bands of rows keep the float and index temporaries small at high dpi.
        for start in range(0, len(v), HILLSHADE_BAND_ROWS):
            rows = slice(start, start + HILLSHADE_BAND_ROWS)
            alpha = (_upsample_bilinear(self.hillshade_alpha, u, v[rows]) * 256 + 0.5).astype(np.intp)
            if uniform:
                region32[rows] = words[alpha]
                continue
            for channel, value in enumerate(self.hillshade_rgb):
                pixel = region[rows, :, channel].astype(np.int32)
                region[rows, :, channel] = pixel + (((value - pixel) * alpha) >> 8)
        return True


def _add_terrain_artists(
    ax: Axes,
    grid: TerrainGrid,
    theme: Theme,
    scale_factor: float,
    contour_interval: float | None,
    gids: tuple[str | None, str | None] = (None, None),
) -> None:
    """Hillshade image and contour lines of a terrain grid (--topo). gids: SVG ids (hillshade, contours)."""
    color = mcolors.to_rgb(theme.get("hillshade") or theme["text"])
    alpha = _hillshade_alpha(grid)
    rgba = np.empty((*grid.elevation.shape, 4))
    rgba[..., :3] = color
    rgba[..., 3] = alpha
    image = ax.imshow(rgba, extent=grid.extent, origin="lower", interpolation="bilinear", zorder=HILLSHADE_ZORDER, gid=gids[0])
    # Same image; only the PNG drawing is faster (see _HillshadeImage).
    image.__class__ = _HillshadeImage
    hillshade = cast(_HillshadeImage, image)
    hillshade.hillshade_alpha = alpha.astype(np.float32)
    hillshade.hillshade_rgb = (round(color[0] * 255), round(color[1] * 255), round(color[2] * 255))

    levels, is_index = terrain.contour_levels(grid.elevation, contour_interval)
    if not levels.size:
        return
    contour_color = theme.get("contour")
    ax.contour(
        grid.x,
        grid.y,
        grid.elevation,
        levels=levels,
        colors=contour_color or theme["text"],
        alpha=1.0 if contour_color else CONTOUR_FALLBACK_ALPHA,
        linewidths=np.where(is_index, INDEX_CONTOUR_WIDTH, CONTOUR_WIDTH) * scale_factor,
        zorder=CONTOUR_ZORDER,
        gid=gids[1],
    )


def render_poster(
    prepared: PreparedData,
    theme: Theme,
    point: tuple[float, float],
    dist: float,
    output_file: str,
    output_format: str,
    layers_config: LayersConfig,
    width: float = 12,
    height: float = 16,
    city: str = "",
    country: str = "",
    country_label: str | None = None,
    name_label: str | None = None,
    display_city: str | None = None,
    display_country: str | None = None,
    fonts: dict[str, str] | None = None,
    road_render: RoadRender = "combined",
    road_twins: RoadTwins = "drop",
    no_text: bool = False,
    svg_layers: bool = False,
    routes: list[NDArray[np.float64]] | None = None,
    terrain_grid: TerrainGrid | None = None,
    contour_interval: float | None = None,
    dpi: int = 300,
) -> None:
    """
    Render a complete map poster (roads, polygon/line layers, typography) from
    prepared data.

    Pure rendering step: no network I/O and no graph projection. Safe to call from a
    worker process since `theme` is passed explicitly rather than read from a global.

    Args:
        prepared: Bundle returned by prepare_render_data().
        theme: Theme dict (as returned by load_theme()).
        point: (latitude, longitude) tuple for map center.
        dist: Compensated map radius in meters (same value passed to prepare_render_data).
        output_file: Path where poster will be saved.
        output_format: File format ('png', 'svg', or 'pdf').
        layers_config: Parsed layers.json (or DEFAULT_LAYERS_CONFIG). Cheap JSON, so it's
            re-read/passed in at render time rather than baked into the prepared bundle;
            supplies per-layer zorder/color-key/linewidth/core config.
        width: Poster width in inches (default: 12).
        height: Poster height in inches (default: 16).
        city: City name for display on poster.
        country: Country name for display on poster.
        country_label: Optional override for country text on poster.
        name_label: Optional override for city name.
        display_city: Optional explicit display name for city (i18n).
        display_country: Optional explicit display name for country (i18n).
        fonts: Optional font paths dict; falls back to module-level FONTS.
        road_render: "combined" (default) or "separate"; see _add_road_artists.
        road_twins: "drop" (default) or "keep"; see _road_twin_flags.
        no_text: Leave out the city, country and coordinates text and the divider line.
            The OpenStreetMap attribution always stays.
        svg_layers: SVG only: one Inkscape layer (labelled <g>, stable id) per
            drawn layer (each road class, polygon and line layer, fade and text).
            Ignored for png and pdf.
        routes: Optional --gpx polylines of (lat, lon) points (load_gpx); see _add_route_artists.
        terrain_grid: Elevation grid for --topo (terrain.load_terrain); None
            (default) draws no hillshade or contours.
        contour_interval: Contour interval in meters; None picks one from the
            elevation range (terrain.auto_contour_interval).
        dpi: PNG resolution (default: 300). Ignored for svg and pdf.
    """
    # --svg-layers: gid (SVG group id) and layer label of each artist.
    svg_layers = svg_layers and output_format.lower() == "svg"
    svg_labels: dict[str, str] = {}

    def svg_gid(gid: str, label: str) -> str | None:
        """Gid for an artist (its label recorded), or None without svg_layers."""
        if not svg_layers:
            return None
        svg_labels[gid] = label
        return gid

    # Handle display names for i18n support
    # Priority: display_city/display_country > name_label/country_label > city/country
    display_city = display_city or name_label or city
    display_country = display_country or country_label or country

    render_start = time.perf_counter()
    logger.info("Rendering '%s' poster for %s, %s...", theme.get("name", "theme"), city, country)
    logger.debug("Render: format=%s size=%sx%s in output=%s", output_format, width, height, output_file)

    # A Figure on an Agg canvas, not pyplot: same figure as plt.subplots with
    # the Agg backend, without importing pyplot or keeping a figure manager.
    fig = Figure(figsize=(width, height), facecolor=theme["bg"])
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    ax.set_facecolor(theme["bg"])
    ax.set_position((0.0, 0.0, 1.0, 1.0))
    fig.set_gid(svg_gid("poster", "Poster"))
    fig.patch.set_gid(svg_gid("background", "Background"))
    ax.set_gid(svg_gid("map", "Map"))
    ax.patch.set_gid(svg_gid("map-background", "Map background"))

    # Match osmnx's ox.plot_graph/_config_ax axes configuration: no margins, no
    # visible spines/ticks/axis. Without this, matplotlib's default tick labels
    # (large projected-CRS coordinate numbers) extend well past the plot area and
    # get included in the bbox_inches="tight" crop, inflating the saved image.
    ax.margins(0)
    ax.tick_params(which="both", direction="in")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)

    # Layer 1: Polygons (matplotlib-native PathCollection - no geopandas import
    # needed on the render path; paths were built once in prepare_render_data).
    # Color resolution: theme[color_key], falling back to theme[fallback_key] if
    # given, else the layer is skipped entirely (e.g. the 17 existing themes have
    # no farmland/forest/grass keys, so those layers fall back to "parks").
    polygons = prepared["polygons"]
    for layer in layers_config["polygon_layers"]:
        paths = polygons.get(layer["name"])
        if not paths:
            continue
        fallback_key = layer.get("fallback_key")
        color = theme.get(layer["color_key"]) or (theme.get(fallback_key) if fallback_key else None)
        if not color:
            continue
        # autolim=False here and below: the axes limits are set explicitly
        # (set_xlim/set_ylim) after all layers are added, so the per-collection
        # data-limit scan is wasted work.
        ax.add_collection(
            PathCollection(
                paths, facecolor=color, edgecolor="none", zorder=layer["zorder"],
                gid=svg_gid(layer["name"], layer["name"].capitalize()),
            ),
            autolim=False,
        )

    # Calculate scale factor based on smaller dimension (reference 12 inches).
    # Used both for text sizing and for road/line-layer linewidth scaling (issue #125).
    scale_factor = min(height, width) / 12.0

    # Layer 1b: --topo hillshade and contours
    if terrain_grid is not None:
        _add_terrain_artists(
            ax, terrain_grid, theme, scale_factor, contour_interval,
            (svg_gid("hillshade", "Hillshade"), svg_gid("contours", "Contours")),
        )

    # Layer 2: Roads with hierarchy coloring
    _add_road_artists(ax, prepared, theme, scale_factor, road_render, road_twins, svg_layers)
    for road_class in ROAD_CLASSES:
        svg_gid(_road_layer_id(road_class), f"Roads: {road_class}")

    # Layer 2b: configurable line layers (e.g. rail), each as its own
    # LineCollection at its configured zorder. If the theme defines the layer's
    # core_key (e.g. "rail_core"), draw a second, narrower LineCollection on top
    # in that color for a dual-stroke "neon" look; themes without the core key
    # (all 17 existing themes) just get the single-stroke line.
    line_data = prepared["lines"]
    for layer in layers_config["line_layers"]:
        segments = line_data.get(layer["name"])
        if not segments:
            continue
        fallback_key = layer.get("fallback_key")
        color = theme.get(layer["color_key"]) or (theme.get(fallback_key) if fallback_key else None)
        if not color:
            continue
        linewidth = layer["linewidth"] * scale_factor
        ax.add_collection(
            LineCollection(
                segments, colors=color, linewidths=linewidth, zorder=layer["zorder"],
                gid=svg_gid(layer["name"], layer["name"].capitalize()),
            ),
            autolim=False,
        )

        core_key = layer.get("core_key")
        core_color = theme.get(core_key) if core_key else None
        if core_color:
            core_width = linewidth * layer.get("core_width_ratio", 0.4)
            ax.add_collection(
                LineCollection(
                    segments,
                    colors=core_color,
                    linewidths=core_width,
                    zorder=layer["zorder"] + 0.01,
                    gid=svg_gid(f"{layer['name']}-core", f"{layer['name'].capitalize()}: core"),
                ),
                autolim=False,
            )

    # Determine cropping limits to maintain the poster aspect ratio
    crop_xlim, crop_ylim = get_crop_limits(prepared["crs"], point, fig, dist)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(crop_xlim)
    ax.set_ylim(crop_ylim)

    # Layer 2c: --gpx routes
    if routes:
        _add_route_artists(ax, routes, prepared["crs"], theme, scale_factor, crop_xlim, crop_ylim, svg_gid("route", "Route"))

    # Layer 3: Gradients (Top and Bottom)
    create_gradient_fade(ax, theme["gradient_color"], location="bottom", zorder=10)
    ax.images[-1].set_gid(svg_gid("fade-bottom", "Fade: bottom"))
    create_gradient_fade(ax, theme["gradient_color"], location="top", zorder=10)
    ax.images[-1].set_gid(svg_gid("fade-top", "Fade: top"))

    # The text is skipped for --no-text; the attribution below stays (OSM licence).
    if not no_text:
        # Base font sizes (at 12 inches width)
        base_main = 60
        base_sub = 22
        base_coords = 14
        base_attr = 8

        # 4. Typography - use custom fonts if provided, otherwise use default FONTS
        active_fonts = fonts or FONTS
        if active_fonts:
            # font_main is calculated dynamically later based on length
            font_sub = FontProperties(
                fname=active_fonts["light"], size=base_sub * scale_factor
            )
            font_coords = FontProperties(
                fname=active_fonts["regular"], size=base_coords * scale_factor
            )
            font_attr = FontProperties(
                fname=active_fonts["light"], size=base_attr * scale_factor
            )
        else:
            # Fallback to system fonts
            font_sub = FontProperties(
                family="monospace", weight="normal", size=base_sub * scale_factor
            )
            font_coords = FontProperties(
                family="monospace", size=base_coords * scale_factor
            )
            font_attr = FontProperties(family="monospace", size=base_attr * scale_factor)

        # Format city name based on script type
        # Latin scripts: apply uppercase and letter spacing for aesthetic
        # Non-Latin scripts (CJK, Thai, Arabic, etc.): no spacing, preserve case structure
        if is_latin_script(display_city):
            # Latin script: uppercase with letter spacing (e.g., "P  A  R  I  S")
            spaced_city = "  ".join(list(display_city.upper()))
        else:
            # Non-Latin script: no spacing, no forced uppercase
            # For scripts like Arabic, Thai, Japanese, etc.
            spaced_city = display_city

        # Dynamically adjust font size based on city name length to prevent truncation
        # We use the already scaled "main" font size as the starting point.
        base_adjusted_main = base_main * scale_factor
        city_char_count = len(display_city)

        # Heuristic: If length is > 10, start reducing.
        if city_char_count > 10:
            length_factor = 10 / city_char_count
            adjusted_font_size = max(base_adjusted_main * length_factor, 10 * scale_factor)
        else:
            adjusted_font_size = base_adjusted_main

        if active_fonts:
            font_main_adjusted = FontProperties(
                fname=active_fonts["bold"], size=adjusted_font_size
            )
        else:
            font_main_adjusted = FontProperties(
                family="monospace", weight="bold", size=adjusted_font_size
            )

        # --- BOTTOM TEXT ---
        ax.text(
            0.5,
            0.14,
            spaced_city,
            transform=ax.transAxes,
            color=theme["text"],
            ha="center",
            fontproperties=font_main_adjusted,
            zorder=11,
            gid=svg_gid("text-city", "Text: city"),
        )

        ax.text(
            0.5,
            0.10,
            display_country.upper(),
            transform=ax.transAxes,
            color=theme["text"],
            ha="center",
            fontproperties=font_sub,
            zorder=11,
            gid=svg_gid("text-country", "Text: country"),
        )

        lat, lon = point
        coords = (
            f"{lat:.4f}° N / {lon:.4f}° E"
            if lat >= 0
            else f"{abs(lat):.4f}° S / {lon:.4f}° E"
        )
        if lon < 0:
            coords = coords.replace("E", "W")

        ax.text(
            0.5,
            0.07,
            coords,
            transform=ax.transAxes,
            color=theme["text"],
            alpha=0.7,
            ha="center",
            fontproperties=font_coords,
            zorder=11,
            gid=svg_gid("text-coordinates", "Text: coordinates"),
        )

        ax.plot(
            [0.4, 0.6],
            [0.125, 0.125],
            transform=ax.transAxes,
            color=theme["text"],
            linewidth=1 * scale_factor,
            zorder=11,
            gid=svg_gid("text-divider", "Text: divider"),
        )

    # --- ATTRIBUTION (bottom right) ---
    if FONTS:
        font_attr = FontProperties(fname=FONTS["light"], size=8)
    else:
        font_attr = FontProperties(family="monospace", size=8)

    credit = "© OpenStreetMap contributors"
    if terrain_grid is not None:
        credit += f" · {terrain.ATTRIBUTION}"
    ax.text(
        0.98,
        0.02,
        credit,
        transform=ax.transAxes,
        color=theme["text"],
        alpha=0.5,
        ha="right",
        va="bottom",
        fontproperties=font_attr,
        zorder=11,
        gid=svg_gid("text-attribution", "Text: attribution"),
    )

    # 5. Save
    logger.info("Saving to %s...", output_file)

    fmt = output_format.lower()

    if fmt == "png":
        # Avoid bbox_inches="tight": it re-draws the figure at screen DPI to
        # measure content, then draws AGAIN at the target DPI. Setting the
        # figure's DPI to the print DPI first and measuring once with
        # get_tightbbox() gives an identical crop for a single draw pass.
        # Calling fig.savefig() directly (instead of plt.savefig()) also
        # avoids pyplot's post-save draw_idle() redraw.
        fig.set_dpi(dpi)
        bbox = fig.get_tightbbox().padded(0.05)
        if mcolors.to_rgba(theme["bg"])[3] == 1.0:
            # Opaque background: every pixel is opaque, so an RGB PNG is lossless.
            _save_png_rgb(fig, output_file, theme["bg"], bbox, dpi)
        else:
            fig.savefig(
                output_file,
                format=fmt,
                facecolor=theme["bg"],
                bbox_inches=bbox,
                dpi=dpi,
                pil_kwargs={"compress_level": PNG_COMPRESS_LEVEL},
            )
    else:
        if svg_layers:
            # Draw each image (fade) on its own, with its gid: the SVG backend
            # otherwise merges the two fades into one image with no id.
            fig.suppressComposite = True
        # Vector formats (svg/pdf) aren't the hot path; keep the original,
        # well-tested bbox_inches="tight" behavior for them to avoid parity risk.
        fig.savefig(
            output_file,
            format=fmt,
            facecolor=theme["bg"],
            bbox_inches="tight",
            pad_inches=0.05,
        )
        if svg_layers:
            _add_svg_layers(output_file, svg_labels)

    logger.info("✓ Done! Poster saved as %s", output_file)
    logger.debug("Render stage took %.2fs", time.perf_counter() - render_start)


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
    water = [*(polygons.get("water") or []), *(polygons.get("ocean") or [])]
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


# Per-worker-process memo of the prepared bundle, keyed by prepared_key. A
# ProcessPoolExecutor reuses each worker process across multiple submitted
# tasks, so without this a worker handling several themes would re-unpickle
# the ~5.7MB prepared bundle (~0.2s) from disk on every single theme.
_PREPARED_CACHE_MEMO: dict[str, PreparedData] = {}


def _render_worker(
    theme: Theme,
    prepared_key: str,
    point: tuple[float, float],
    dist: float,
    output_file: str,
    output_format: str,
    layers_config: LayersConfig,
    width: float,
    height: float,
    city: str,
    country: str,
    country_label: str | None,
    display_city: str | None,
    display_country: str | None,
    fonts: dict[str, str] | None,
    road_render: RoadRender,
    road_twins: RoadTwins,
    no_text: bool,
    svg_layers: bool = False,
    routes: list[NDArray[np.float64]] | None = None,
    terrain_grid: TerrainGrid | None = None,
    contour_interval: float | None = None,
    dpi: int = 300,
) -> str:
    """
    Module-level worker for ProcessPoolExecutor (--all-themes).

    Must be a top-level function (not a closure) so it can be pickled by reference
    under macOS's "spawn" start method. It loads the prepared bundle from the cache
    file itself rather than having it pickled into every submit() call, and memoizes
    it in-process so a reused worker only unpickles it once across all the themes
    it ends up rendering.

    `theme` is the already-loaded theme dict (not a name): the parent process loads
    every theme JSON once up front, so workers skip that file I/O and the
    "✓ Loaded theme: ..." print entirely. `layers_config` is likewise the already-
    parsed layers.json, passed through instead of re-read per worker.
    `terrain_grid` (--topo) is small (about 1 MB) and pickled into each task.
    """
    prepared = _PREPARED_CACHE_MEMO.get(prepared_key)
    if prepared is None:
        loaded = cache_get(prepared_key)
        if loaded is None:
            raise RuntimeError(f"Prepared render cache '{prepared_key}' not found in worker process")
        prepared = cast(PreparedData, loaded)
        _PREPARED_CACHE_MEMO[prepared_key] = prepared

    render_poster(
        prepared,
        theme,
        point,
        dist,
        output_file,
        output_format,
        layers_config,
        width=width,
        height=height,
        city=city,
        country=country,
        country_label=country_label,
        display_city=display_city,
        display_country=display_country,
        fonts=fonts,
        road_render=road_render,
        road_twins=road_twins,
        no_text=no_text,
        svg_layers=svg_layers,
        routes=routes,
        terrain_grid=terrain_grid,
        contour_interval=contour_interval,
        dpi=dpi,
    )
    return output_file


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
        prepared_state = _cache_state(prepared_key)
        logger.info("Prepared bundle: %s (%s)", prepared_state, _cache_kind(prepared_key))
        # fetch_streets reads either key; a legacy graph pickle needs no download.
        streets_keys = (_streets_key(point, compensated_dist), _graph_key(point, compensated_dist))
        cached_streets = [k for k in streets_keys if _cache_state(k) == "cached"]
        logger.debug("Street network cache: %s", _cache_kind(cached_streets[0]) if cached_streets else "missing")
        raw = {"street network": "cached" if cached_streets else "missing"}
        for layer in [*layers_config["polygon_layers"], *layers_config["line_layers"]]:
            raw[layer["name"]] = _cache_state(_features_key(point, compensated_dist, layer["tags"], layer["name"]))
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


def list_themes() -> None:
    """List all available themes with descriptions."""
    available_themes = get_available_themes()
    if not available_themes:
        print("No themes found in 'themes/' directory.")
        return

    print("\nAvailable Themes:")
    print("-" * 60)
    for theme_name in available_themes:
        theme_path = str(Path(THEMES_DIR) / f"{theme_name}.json")
        try:
            with Path(theme_path).open(encoding=FILE_ENCODING) as f:
                theme_data = json.load(f)
                display_name = theme_data.get('name', theme_name)
                description = theme_data.get('description', '')
        except (OSError, json.JSONDecodeError):
            display_name = theme_name
            description = ""
        print(f"  {theme_name}")
        print(f"    {display_name}")
        if description:
            print(f"    {description}")
        print()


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


def main() -> None:
    """Command-line entry point (the maptoposter command and python create_map_poster.py)."""
    parser = argparse.ArgumentParser(
        description="Generate beautiful map posters for any city",
        color=True,
        suggest_on_error=True,
        formatter_class=argparse.RawDescriptionHelpFormatter,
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
        type=str,
        help="Override latitude center point",
    )
    parser.add_argument(
        "--longitude",
        "-long",
        dest="longitude",
        type=str,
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
        type=int,
        default=18000,
        help="Map radius in meters (default: 18000)",
    )
    parser.add_argument(
        "--width",
        "-W",
        type=float,
        default=12,
        help="Image width in inches (default: 12, max: 20 )",
    )
    parser.add_argument(
        "--height",
        "-H",
        type=float,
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
        type=overpass_fallback.parse_overpass_url,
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
        type=postpass.parse_url,
        default=postpass.DEFAULT_URL,
        metavar="URL",
        help=f"Postpass interpreter URL (default: {postpass.DEFAULT_URL}); does not enable Postpass by itself",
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
    overpass_fallback.set_primary_url(args.overpass_url)
    postpass.configure(args.postpass or postpass.env_enabled(), args.postpass_url)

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
            if args.latitude and args.longitude:
                dry_point = (parse(args.latitude), parse(args.longitude))
            else:
                # Read-only peek at the geocode cache; never geocodes.
                dry_cached = cache_get(_coords_key(args.city, args.country))
                if dry_cached:
                    dry_point = cast("tuple[float, float]", dry_cached)
            _dry_run_report(
                args, themes_to_generate, load_layers_config(), dry_point, compensated_dist, gpx_routes, from_max_quality
            )
            print("\n" + "=" * 50)
            print("✓ Dry run complete (nothing fetched or written)")
            print("=" * 50)
            sys.exit(0)

        if args.latitude and args.longitude:
            lat = parse(args.latitude)
            lon = parse(args.longitude)
            coords = (lat, lon)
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

        prepared_start = time.perf_counter()
        prepared = prepare_render_data(coords, compensated_dist, layers_config, ocean=args.ocean)
        logger.debug("Fetch + prepare total: %.2fs", time.perf_counter() - prepared_start)
        _log_prepared_summary(prepared)
        prepared_key = _prepared_key(coords, compensated_dist, layers_hash, args.ocean)

        # --topo: elevation grid over the same crop limits render_poster uses
        # (they depend only on the figure size), loaded once for every theme.
        terrain_grid: TerrainGrid | None = None
        # --format stl loads the same grid (topo implied), then writes the model instead of a poster.
        if args.topo or args.format == "stl":
            crop_xlim, crop_ylim = get_crop_limits(
                prepared["crs"], coords, Figure(figsize=(args.width, args.height)), compensated_dist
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

        if args.all_themes and not Path(_cache_path(prepared_key)).exists():
            # Workers load the bundle from the cache file, which is not written
            # when a layer fetch failed (or the cache write failed). Render from
            # the in-memory bundle in this process instead.
            logger.info("Rendering %d themes sequentially (prepared data not cached)...", len(themes_to_generate))
            for theme_name in themes_to_generate:
                output_file = generate_output_filename(args.city, theme_name, args.format)
                render_poster(
                    prepared,
                    load_theme(theme_name),
                    coords,
                    compensated_dist,
                    output_file,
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
                logger.info("✓ Rendered %s", output_file)
        elif args.all_themes:
            from concurrent.futures import ProcessPoolExecutor

            from tqdm import tqdm

            logger.info("Rendering %d themes in parallel...", len(themes_to_generate))
            # Load every theme JSON once in the parent process and pass the dict
            # itself to each worker, instead of a theme name each worker would
            # have to re-read from disk.
            theme_objs = {theme_name: load_theme(theme_name) for theme_name in themes_to_generate}
            with ProcessPoolExecutor(initializer=_init_worker_logging, initargs=(args.verbose,)) as executor:
                futures = []
                for theme_name in themes_to_generate:
                    output_file = generate_output_filename(args.city, theme_name, args.format)
                    futures.append(
                        executor.submit(
                            _render_worker,
                            theme_objs[theme_name],
                            prepared_key,
                            coords,
                            compensated_dist,
                            output_file,
                            args.format,
                            render_layers_config,
                            args.width,
                            args.height,
                            args.city,
                            args.country,
                            args.country_label,
                            args.display_city,
                            args.display_country,
                            custom_fonts,
                            args.road_render,
                            args.road_twins,
                            args.no_text,
                            args.svg_layers,
                            routes,
                            terrain_grid,
                            args.contour_interval,
                            args.dpi,
                        )
                    )

                for future in tqdm(
                    as_completed(futures),
                    total=len(futures),
                    desc="Rendering themes",
                    unit="theme",
                ):
                    result_file = future.result()
                    logger.info("✓ Rendered %s", result_file)
        else:
            theme = load_theme(args.theme)
            output_file = generate_output_filename(args.city, args.theme, args.format)
            render_poster(
                prepared,
                theme,
                coords,
                compensated_dist,
                output_file,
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

        print("\n" + "=" * 50)
        print("✓ Poster generation complete!")
        print("=" * 50)

    except Exception as e:
        logger.error("\n✗ Error: %s", e)
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
