"""
Map layer configuration: the layers.json types, its embedded default, the
loader and the short hash that goes into the prepared cache key.

layers.json declares the non-road layers (water, parks, rail, ...). Readers
use LAYERS_CONFIG_FILE of this module, so a test that patches it here reaches
every reader.
"""

import hashlib
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final, NotRequired, ReadOnly, TypedDict, cast

from maptoposter.config import FILE_ENCODING
from maptoposter.fonts import resource_path

logger = logging.getLogger(__name__)

LAYERS_CONFIG_FILE = resource_path("layers.json")

type OsmTags = dict[str, bool | str | list[str]]
"""OSM tag filter as passed to osmnx.features_from_point (key -> value or list of values)."""


class PolygonLayer(TypedDict):
    """One entry of layers.json "polygon_layers"."""

    name: ReadOnly[str]
    # Missing only for the render-only "ocean" layer injected in cli.main(), which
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
    """Parsed layers.json. Read-only for the type checkers: no code changes a loaded config."""

    polygon_layers: ReadOnly[Sequence[PolygonLayer]]
    line_layers: ReadOnly[Sequence[LineLayer]]


# Embedded fallback used when layers.json is missing (same pattern as
# load_theme's embedded terracotta fallback). Keep the "water" and "parks"
# entries' tags identical to their historical hard-coded values so their raw
# fetch_features() cache keys (derived from tag dict keys) stay valid.
DEFAULT_LAYERS_CONFIG: Final[LayersConfig] = {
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
