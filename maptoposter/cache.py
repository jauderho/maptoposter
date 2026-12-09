"""
Pickle cache: cache keys and paths, atomic cache_get/cache_set.

Entries are pickle files in config.CACHE_DIR, one per key. cache_get maps the
module names of entries written before the move into the maptoposter package
(_PICKLE_MODULE_RENAMES), so old caches load with no rebuild.

The prepared render bundle is not a pickle: maptoposter.bundle writes and reads
it (BUNDLE_FORMAT.md) at _prepared_path(key), through _atomic_write. Nor is a
raw feature layer: maptoposter.features writes and reads it at
_features_path(key); older versions cached it as a GeoDataFrame pickle.
"""

import logging
import os
import pickle
import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import BinaryIO, override

from maptoposter import config

logger = logging.getLogger(__name__)


class CacheError(Exception):
    """Raised when a cache operation fails."""


# Bump whenever the bundle format (maptoposter.bundle) or a PreparedData field changes.
PREPARED_CACHE_VERSION = "prepared_v5"
# Bump whenever a street_network.StreetNetwork field changes.
STREETS_CACHE_VERSION = "streets_v1"
# Bump whenever the feature layer file format (maptoposter.features) changes.
FEATURES_CACHE_VERSION = "features_v1"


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


def _prepared_path(key: str) -> str:
    """Path of a prepared render bundle (maptoposter.bundle format, not a pickle) for a _prepared_key."""
    safe = key.replace(os.sep, "_")
    return str(Path(config.CACHE_DIR) / f"{safe}.mtpb")


def _features_path(key: str) -> str:
    """Path of a raw feature layer file (maptoposter.features format, not a pickle) for a _features_key."""
    safe = key.replace(os.sep, "_")
    return str(Path(config.CACHE_DIR) / f"{safe}.{FEATURES_CACHE_VERSION}.mtpf")


def _coords_key(city: str, country: str) -> str:
    """Cache key of a geocoded (city, country) center point."""
    return f"coords_{city.lower()}_{country.lower()}"


def _graph_key(point: tuple[float, float], dist: float) -> str:
    """Cache key of the raw osmnx street graph (legacy and fallback) for (point, compensated dist)."""
    return f"graph_{point[0]}_{point[1]}_{dist}"


def _streets_key(point: tuple[float, float], dist: float) -> str:
    """Cache key of the raw street network (street_network.StreetNetwork) for (point, compensated dist)."""
    return f"{STREETS_CACHE_VERSION}_{point[0]}_{point[1]}_{dist}"


def _features_key(point: tuple[float, float], dist: float, tags: Mapping[str, object], name: str) -> str:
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
        _atomic_write(Path(_cache_path(key)), lambda f: pickle.dump(value, f, protocol=pickle.HIGHEST_PROTOCOL))
    except Exception as e:
        raise CacheError(f"Cache write failed: {e}") from e


def _atomic_write(path: Path, write: Callable[[BinaryIO], None]) -> None:
    """
    Write a cache file atomically: write(f) fills a temporary file in the same
    directory, which then replaces path (os.replace). Creates the cache
    directory if needed. A failed write leaves no file behind.
    """
    if not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
    # Unique per process and thread; a dot name that no cache lookup reads.
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with tmp.open("wb") as f:
            write(f)
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
