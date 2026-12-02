"""
Theme-independent render data: projection, road classification, the flat road
arrays and their reverse twin flags, and the polygon and line layers as
matplotlib-native data, cached as one "prepared_v5" bundle file (PreparedData;
format: maptoposter.bundle, BUNDLE_FORMAT.md).

A warm run loads the cached bundle in prepare_render_data and uses none of
the fetch or build modules: they are lazy imports, used on a cache miss only.
"""

import logging
import time
from typing import TYPE_CHECKING, Any, NotRequired, TypedDict

lazy import geopandas as gpd
lazy import osmnx as ox
lazy import shapely
lazy from pyproj import CRS as ProjCRS
lazy from pyproj import Transformer
lazy from maptoposter.render.bands import thread_count
lazy from maptoposter.fetch import street_network
lazy from maptoposter.fetch.osm import fetch_layers
# --ocean only.
lazy from maptoposter.fetch.ocean import _fetch_ocean_gdf

import numpy as np
from matplotlib.path import Path as MplPath
from numpy.typing import NDArray

from maptoposter.bundle import load_prepared, store_prepared
from maptoposter.cache import CacheError, _prepared_key
from maptoposter.layers import LayersConfig, _layers_config_hash
from maptoposter.render.native import native_module
from maptoposter.road_classes import ROAD_CLASSES, _classify_highway

if TYPE_CHECKING:
    # Only used for type hints.
    from geopandas import GeoDataFrame
    from networkx import MultiDiGraph
    from pyproj import CRS

logger = logging.getLogger(__name__)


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
    # The prepared bundle file that holds this data (read from or written to
    # the cache); absent if it is in memory only (a failed layer fetch or
    # cache write). The native PNG renderer maps this file (render.native_poster).
    bundle_path: NotRequired[str]


# The native UTM projection (maptoposter_native.utm_forward) is compared with
# pyproj on about this many points of each call (a strided sample).
_UTM_CHECK_POINTS = 1024
# EPSG codes of WGS 84 / UTM north zones 1-60 start at 32601, south at 32701.
_UTM_NORTH_EPSG = 32600
_UTM_SOUTH_EPSG = 32700
_UTM_ZONES = 60
_WGS84_EPSG = 4326
# False after the native projection differed from pyproj in this process.
_native_utm_ok = True


def _utm_zone(src_crs: Any, crs: Any) -> tuple[int, bool] | None:
    """(zone, south) when src_crs is WGS 84 degrees and crs a WGS 84 / UTM zone, else None."""
    if ProjCRS.from_user_input(src_crs).to_epsg() != _WGS84_EPSG:
        return None
    epsg = ProjCRS.from_user_input(crs).to_epsg()
    for base, south in ((_UTM_NORTH_EPSG, False), (_UTM_SOUTH_EPSG, True)):
        if epsg is not None and base < epsg <= base + _UTM_ZONES:
            return epsg - base, south
    return None


def _native_utm(
    lon: np.ndarray, lat: np.ndarray, zone: tuple[int, bool], reference: Any
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    maptoposter_native.utm_forward of the points, or None for pyproj.

    None without the extension or its utm_forward (macOS arm64 only). None
    (and a warning) on a native error or when a sample of the result is
    not bit-identical to pyproj's (reference.transform); after a mismatch the
    native projection stays off for this process.
    """
    global _native_utm_ok
    # The extension has utm_forward on macOS arm64 only, where it was verified
    # bit-identical to the PROJ build that pyproj ships; elsewhere pyproj.
    utm_forward = getattr(native_module(), "utm_forward", None)
    if utm_forward is None or not _native_utm_ok:
        return None
    lon = np.ascontiguousarray(lon, dtype=np.float64)
    lat = np.ascontiguousarray(lat, dtype=np.float64)
    x, y = np.empty_like(lon), np.empty_like(lat)
    try:
        utm_forward(lon, lat, x, y, zone[0], zone[1], thread_count())
    except Exception as e:  # noqa: BLE001 - pyproj projects the points instead.
        logger.warning("⚠ Native projection failed (%s: %s); projecting with pyproj", type(e).__name__, e)
        return None
    # The first and last points and about _UTM_CHECK_POINTS between them.
    sample = np.unique(np.append(np.arange(0, len(lon), max(1, len(lon) // _UTM_CHECK_POINTS)), len(lon) - 1))
    sample = sample[sample >= 0]
    sx, sy = (np.asarray(v, dtype=np.float64) for v in reference.transform(lon[sample], lat[sample]))
    if not (
        np.array_equal(sx.view(np.uint64), x[sample].view(np.uint64))
        and np.array_equal(sy.view(np.uint64), y[sample].view(np.uint64))
    ):
        _native_utm_ok = False
        logger.warning("⚠ Native projection differs from pyproj on this system; projecting with pyproj")
        return None
    return x, y


def _transform(src_crs: Any, crs: Any, lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    pyproj's Transformer.from_crs(src_crs, crs, always_xy=True).transform(lon, lat), as float64 arrays.

    WGS 84 to a WGS 84 / UTM zone uses the native kernel when it is
    installed (macOS arm64): the same bits (checked on a sample of every call), on threads.
    """
    transformer = Transformer.from_crs(src_crs, crs, always_xy=True)
    zone = _utm_zone(src_crs, crs)
    if zone is not None:
        projected = _native_utm(lon, lat, zone, transformer)
        if projected is not None:
            return projected
    x, y = transformer.transform(lon, lat)
    return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)


def _projected_geometries(gdf: GeoDataFrame, crs: Any) -> np.ndarray:
    """
    The geometries of gdf projected into crs: the same coordinates as
    gdf.to_crs(crs).geometry, as an object array of shapely geometries.

    Uses _transform (the native UTM kernel) for 2D geometries in WGS 84;
    geopandas' to_crs for anything else.
    """
    geoms = np.asarray(gdf.geometry.array, dtype=object)
    if gdf.crs is None or bool(shapely.has_z(geoms).any()) or _utm_zone(gdf.crs, crs) is None:
        return np.asarray(gdf.to_crs(crs).geometry.array, dtype=object)
    coords = shapely.get_coordinates(geoms)
    x, y = _transform(gdf.crs, crs, coords[:, 0], coords[:, 1])
    return shapely.set_coordinates(geoms.copy(), np.column_stack((x, y)))


def _polygon_paths(gdf: GeoDataFrame | None, crs: Any) -> list[MplPath] | None:
    """
    Filter a features GeoDataFrame to Polygon/MultiPolygon geometries, project it
    into the given CRS, and convert every polygon into a matplotlib-native `Path`
    (exterior ring + interior/hole rings combined into one compound path each).

    This exactly mirrors how geopandas builds polygon patches internally
    (geopandas.plotting._PolygonPatch / _plot_polygon_collection), so the
    rendered fill is identical, but the result is a plain list of `Path`
    objects: storing it in the bundle and drawing it via `PathCollection` never
    needs geopandas to be imported, unlike a GeoDataFrame.

    Returns None if there's nothing to draw.
    """
    if gdf is None or gdf.empty:
        return None

    polys = gdf[gdf.geometry.type.isin(["Polygon", "MultiPolygon"])]
    if polys.empty:
        return None

    paths: list[MplPath] = []
    for geom in _projected_geometries(polys, crs):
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

    segments: list[np.ndarray] = []
    for geom in _projected_geometries(lines, crs):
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
        x, y = _transform(src_crs, crs, flat[:, 0], flat[:, 1])
        bounds = np.cumsum([len(c) for c in geom_coords])[:-1]
        for i, coords in zip(geom_index, np.split(np.column_stack((x, y)), bounds)):
            segments[i] = coords

    return segments, classes, crs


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
    x, y = _transform(street_network.SOURCE_CRS, crs, net.lon, net.lat)
    coords = np.column_stack((x, y))[net.edge_coords]
    # Slicing is ~3x faster than np.split here and gives the same views.
    bounds = net.edge_offsets.tolist()
    segments = [coords[a:b] for a, b in zip(bounds[:-1], bounds[1:])]
    class_of = [_classify_highway(h) for h in net.highway_values] + [_classify_highway("unclassified")]
    classes = [class_of[c] for c in net.highway.tolist()]
    return segments, classes, crs


def prepare_render_data(
    point: tuple[float, float], dist: float, layers_config: LayersConfig, ocean: bool = False
) -> PreparedData:
    """
    Build (or load from cache) the theme-independent data needed to render a poster.

    On a warm run this maps a single bundle file and does no networkx unpickling,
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
    cached = load_prepared(key)
    if cached is not None:
        logger.info("✓ Using cached prepared render data")
        return cached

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
        "road_twins": _twin_flags(road_coords, road_offsets, road_classes),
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
        bundle["bundle_path"] = store_prepared(key, bundle)
    except CacheError as e:
        logger.warning("%s", e)

    return bundle


def _flat_roads(segments: list[np.ndarray], classes: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Road edges as (coords (V, 2) float64, offsets (E + 1,) int64, class codes (E,) uint8)."""
    lengths = np.fromiter(map(len, segments), dtype=np.int64, count=len(segments))
    offsets = np.zeros(len(segments) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    coords = np.concatenate(segments).reshape(-1, 2) if segments else np.zeros((0, 2))
    code_of = {c: i for i, c in enumerate(ROAD_CLASSES)}
    codes = np.fromiter(map(code_of.__getitem__, classes), dtype=np.uint8, count=len(classes))
    return np.ascontiguousarray(coords, dtype=np.float64), offsets, codes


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


def _twin_flags(coords: np.ndarray, offsets: np.ndarray, classes: np.ndarray) -> NDArray[np.bool_]:
    """
    _road_twin_flags with the native kernel (maptoposter_native.road_twin_flags)
    when it is installed: the same flags. Falls back to numpy, with a warning,
    on a native error.
    """
    native = native_module()
    if native is not None:
        twins = np.zeros(len(offsets) - 1, dtype=bool)
        try:
            native.road_twin_flags(
                np.ascontiguousarray(coords, dtype=np.float64),
                np.ascontiguousarray(offsets, dtype=np.int64),
                np.ascontiguousarray(classes, dtype=np.uint8),
                twins.view(np.uint8),
                thread_count(),
            )
        except Exception as e:  # noqa: BLE001 - numpy computes the flags instead.
            logger.warning("⚠ Native road twin flags failed (%s: %s); using numpy", type(e).__name__, e)
        else:
            return twins
    return _road_twin_flags(coords, offsets, classes)
