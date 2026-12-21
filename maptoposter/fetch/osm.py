"""
OpenStreetMap downloads: the street network and the feature layers.

fetch_layers runs every fetch of one area concurrently. Each fetch reads its
raw cache first (a pickle; a feature layer file, maptoposter.features, for
the feature layers) and downloads only on a miss, through the Overpass
fallback endpoints (fetch.overpass) and, when it is on, Postpass
(fetch.postpass). Build path only: a warm run (cached prepared bundle) does
not import this module.
"""

import gc
import logging
import threading
import time
from collections.abc import Callable, Generator
from concurrent.futures import as_completed
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict, cast
lazy from concurrent.futures import ThreadPoolExecutor

lazy import geopandas as gpd
lazy import osmnx as ox

# osmnx 2.2.0 does not re-export this as ox.InsufficientResponseError.
lazy from osmnx._errors import InsufficientResponseError

from maptoposter import features
from maptoposter.cache import (
    CacheError,
    _cache_kind,
    _cache_path,
    _features_key,
    _graph_key,
    _streets_key,
    cache_get,
    cache_set,
)
from maptoposter.features import FeatureLayer
from maptoposter.fetch import overpass as overpass_fallback
from maptoposter.fetch import postpass
from maptoposter.layers import LayersConfig, OsmTags
from maptoposter.road_classes import _highway_rank
lazy from maptoposter.fetch import street_network

if TYPE_CHECKING:
    # Only used for type hints. Not lazy imports: the FetchedLayers TypedDict
    # evaluates its annotations at class creation, which would import
    # networkx and geopandas at module import time.
    from geopandas import GeoDataFrame
    from networkx import MultiDiGraph

logger = logging.getLogger(__name__)


# Pause between two downloads of one worker thread of fetch_layers.
STREETS_PAUSE_S = 0.5
FEATURES_PAUSE_S = 0.3
_pacing = threading.local()


def _wait_for_pause() -> None:
    """Rate limit between requests: wait for the end of the pause after this thread's last download."""
    wait = getattr(_pacing, "pause_end", 0.0) - time.monotonic()
    if wait > 0:
        time.sleep(wait)


def _start_pause(seconds: float) -> None:
    """Start the pause after a download. Only a next download waits for it (_wait_for_pause), not the end of the run."""
    _pacing.pause_end = time.monotonic() + seconds


@contextmanager
def _paused_garbage_collection() -> Generator[None]:
    """
    No cyclic garbage collection while the block runs.

    A decoded Overpass response is up to millions of dicts and lists with no
    reference cycles. Each collection walks all of them and frees almost
    nothing: about 8% of the CPU time of a large fetch. Reference counting
    still frees the responses.
    """
    if not gc.isenabled():
        yield
        return
    gc.disable()
    try:
        yield
    finally:
        gc.enable()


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


def _cached_street_network(key: str) -> street_network.StreetNetwork | None:
    """The StreetNetwork cached under a streets_v1 key, or None; any other cached value is ignored, with a warning."""
    cached = _cached_streets(key)
    if isinstance(cached, street_network.StreetNetwork):
        logger.info("✓ Using cached street network")
        return cached
    if cached is not None:
        logger.warning("⚠ Ignoring the cached street network: not a StreetNetwork")
    return None


def _drain(responses: list[street_network.OverpassResponse]) -> Generator[street_network.OverpassResponse]:
    """Take the responses out of the list one by one: each can then be freed as soon as it is parsed."""
    responses.reverse()
    while responses:
        yield responses.pop()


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
        return street_network.build_street_network(_drain(responses), buffered, polygon, _highway_rank)
    except street_network.StreetNetworkError:
        raise
    except Exception as e:  # noqa: BLE001 - any builder bug falls back to osmnx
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
    cached = _cached_street_network(streets_key)
    if cached is not None:
        return cached
    graph_key = _graph_key(point, dist)
    legacy = _cached_streets(graph_key)
    if legacy is not None:
        logger.info("✓ Using cached street network")
        return cast("MultiDiGraph", legacy)

    streets: Streets | None
    _wait_for_pause()
    try:
        streets = _build_streets(point, dist)
        key = streets_key
        if streets is None:
            streets = ox.graph_from_point(point, dist=dist, dist_type='bbox', network_type='all', truncate_by_edge=True)
            key = graph_key
    except Exception as e:  # noqa: BLE001 - any fetch error is logged; the caller handles None
        logger.error("Error while fetching the street network: %s", e)
        return None
    _start_pause(STREETS_PAUSE_S)
    try:
        cache_set(key, streets)
    except CacheError as e:
        logger.warning("%s", e)
    return streets


def _cached_features(key: str, name: str) -> FeatureLayer | None:
    """
    The cached feature layer of a _features_key, or None on a miss.

    Reads the feature layer file (maptoposter.features). An unreadable file
    is a miss, with a warning. Without a file, reads a GeoDataFrame pickle
    cached by an older version (this imports geopandas) and also writes it
    as a feature layer file, so the next run reads that; the pickle stays.

    Raises:
        CacheError: the pickle cannot be read.
    """
    try:
        layer = features.load_features(key)
    except features.FeatureCacheError as e:
        layer = None
        logger.warning("⚠ Ignoring an unreadable %s cache: %s", name, e)
    if layer is not None:
        return layer
    legacy = cache_get(key)
    if legacy is None:
        return None
    layer = FeatureLayer.from_frame(cast("GeoDataFrame", legacy))
    _store_features(key, layer)
    return layer


def _store_features(key: str, layer: FeatureLayer) -> None:
    try:
        features.store_features(key, layer)
    except CacheError as e:
        logger.warning("%s", e)


def fetch_features(point: tuple[float, float], dist: float, tags: OsmTags, name: str) -> FeatureLayer | None:
    """
    Fetch geographic features (water, parks, etc.) from OpenStreetMap.

    Uses caching to avoid redundant downloads (_cached_features). Fetches
    features matching the specified OSM tags within distance from center
    point, and caches them as a feature layer file.

    Args:
        point: (latitude, longitude) tuple for center point
        dist: Distance in meters from center point
        tags: Dictionary of OSM tags to filter features
        name: Name for this feature type (for caching and logging)

    Returns:
        FeatureLayer of the features (empty if the area has none; cached like
        any other result), or None if the fetch fails (not cached, so it retries)
    """
    key = _features_key(point, dist, tags, name)
    cached = _cached_features(key, name)
    if cached is not None:
        logger.info("✓ Using cached %s", name)
        return cached

    _wait_for_pause()
    try:
        data = FeatureLayer.from_frame(_download_features(point, dist, tags, name))
        _start_pause(FEATURES_PAUSE_S)
        _store_features(key, data)
        return data
    except InsufficientResponseError as e:
        # osmnx also raises this for a malformed Overpass response (non-JSON or
        # non-dict body), which is a real failure. Only its "No matching
        # features" message means the area has no features for these tags.
        if not str(e).startswith("No matching features"):
            logger.error("OSMnx error while fetching features: %s", e)
            return None
        _start_pause(FEATURES_PAUSE_S)
        empty = FeatureLayer.empty("EPSG:4326")
        logger.info("✓ No %s features in this area", name)
        _store_features(key, empty)
        return empty
    except Exception as e:  # noqa: BLE001 - any fetch error is logged; the caller handles None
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


def _value(value: object) -> object:
    """A job that returns a value read before the pool started."""
    return value


class FetchedLayers(TypedDict):
    """Raw (un-prepared) fetch results: the street network plus every configured layer."""

    streets: Streets | None
    polygons: dict[str, FeatureLayer | None]
    lines: dict[str, FeatureLayer | None]


def fetch_layers(point: tuple[float, float], dist: float, layers_config: LayersConfig) -> FetchedLayers:
    """
    Fetch the street network and every configured polygon/line layer concurrently.

    Each fetch still checks its own raw cache first, so this is cheap on warm
    runs and only hits the network for missing pieces. Feature layer files
    (maptoposter.features) that read cleanly are read here, in the main
    thread, before the pool; the other layers go to fetch_features. The
    rate-limit pauses in fetch_streets/fetch_features only run between
    actual network fetches of the same worker thread.

    ThreadPoolExecutor is capped at max_workers=3 (rather than one worker per
    job) to stay polite to the Overpass API now that the layer count is
    configurable and can grow past a handful.

    While the pool runs, osmnx's Overpass requests go through
    fetch.overpass (installed here, in the main thread, before the pool
    starts, unless no job downloads): fallback endpoints, per-endpoint
    limits and a circuit breaker.
    With Postpass on (opt-in), a fetch that fails on every Overpass endpoint
    then tries Postpass: one combined query for all layers of the area,
    one request at a time.

    Args:
        point: (latitude, longitude) tuple for center point
        dist: Distance in meters from center point (already "compensated" for crop)
        layers_config: Parsed layers.json (or DEFAULT_LAYERS_CONFIG), with
            "polygon_layers" and "line_layers" lists.

    Returns:
        FetchedLayers with the street network and one FeatureLayer (or None on failure)
        per configured layer, keyed by layer name.
    """
    polygon_layers = layers_config["polygon_layers"]
    line_layers = layers_config["line_layers"]

    layer_jobs = [(f"polygon:{layer['name']}", layer) for layer in polygon_layers]
    layer_jobs += [(f"line:{layer['name']}", layer) for layer in line_layers]
    keys = {job: _features_key(point, dist, layer["tags"], layer["name"]) for job, layer in layer_jobs}
    cached: dict[str, FeatureLayer] = {}
    for job, layer in layer_jobs:
        try:
            layer_data = features.load_features(keys[job])
        except features.FeatureCacheError:
            continue  # fetch_features reads it again, warns, and uses the pickle or downloads
        if layer_data is not None:
            logger.info("✓ Using cached %s", layer["name"])
            cached[job] = layer_data
    pending = [job for job, _layer in layer_jobs if job not in cached]

    # When every feature layer and the StreetNetwork are cached, no job
    # downloads, so osmnx (and the Overpass fallback, which imports it) is not
    # needed. The StreetNetwork is read here, as only a read tells whether
    # fetch_streets would use it; fetch_features never downloads when a
    # GeoDataFrame pickle of an older version is cached.
    streets = None
    if all(Path(_cache_path(keys[job])).exists() for job in pending):
        streets = _cached_street_network(_streets_key(point, dist))
    # Pre-warm the import chain that the jobs need in this (main) thread
    # before dispatching the pool below. geopandas is first used inside
    # fetch_features: the unpickling of a legacy feature layer pickle (which
    # then imports no other module) or a download; osmnx inside
    # fetch_streets/fetch_features (downloads, legacy graph pickles), and
    # importing the same heavy extension-module chain for the first time
    # concurrently from multiple threads can deadlock Python's per-module
    # import lock. `gpd` and `ox` are lazy imports: this attribute access
    # reifies them (imports the module and its chain) here, before the pool
    # starts. It is a no-op cost-wise once cached in sys.modules.
    # street_network (also lazy, used by fetch_streets) likewise. shapely
    # (features) is not lazy. With every feature layer file read above and
    # the StreetNetwork cached, no job imports geopandas, so it stays out.
    _ = street_network.__name__
    if pending:
        _ = gpd.__name__
    if streets is None:
        _ = ox.__name__
    from maptoposter.progress import tqdm

    jobs: dict[str, tuple[Callable[..., object], tuple[object, ...]]] = {
        "street network": (fetch_streets, (point, dist)) if streets is None else (lambda: streets, ())
    }
    for job, layer in layer_jobs:
        if job in cached:
            jobs[job] = (_value, (cached[job],))
        else:
            jobs[job] = (fetch_features, (point, dist, layer["tags"], layer["name"]))

    results: dict[str, Any] = {}
    with tqdm(
        total=len(jobs),
        desc="Fetching map data",
        unit="step",
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt}",
    ) as pbar:
        layer_tags = [layer["tags"] for layer in [*polygon_layers, *line_layers]]
        with (
            _paused_garbage_collection() if pending or streets is None else nullcontext(),
            overpass_fallback.installed() if streets is None else nullcontext(),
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
