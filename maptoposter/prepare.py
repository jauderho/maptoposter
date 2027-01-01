"""
Theme-independent render data: projection, road classification, the flat road
arrays and their reverse twin flags, and the polygon and line layers as
flat arrays, cached as one "prepared_v5" bundle file (PreparedData;
format: maptoposter.bundle, BUNDLE_FORMAT.md).

A warm run loads the cached bundle in prepare_render_data and uses none of
the fetch or build modules: they are lazy imports, used on a cache miss only.
"""

import logging
import time
from typing import TYPE_CHECKING, Any, NotRequired, TypedDict
lazy from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numpy.typing import NDArray
lazy import geopandas as gpd
lazy import osmnx as ox
lazy import shapely
lazy from pyproj import CRS, Transformer
lazy from pyproj.aoi import AreaOfInterest
lazy from pyproj.database import query_utm_crs_info

from maptoposter.bundle import (
    CLOSEPOLY,
    LINETO,
    MOVETO,
    PolygonLayer,
    load_prepared,
    store_prepared,
)
from maptoposter.cache import CacheError, _prepared_key
from maptoposter.layers import LayersConfig, _layers_config_hash
from maptoposter.road_classes import ROAD_CLASSES, _classify_highway
lazy from maptoposter import features
lazy from maptoposter.features import FeatureLayer
lazy from maptoposter.fetch import street_network
lazy from maptoposter.fetch.ocean import _fetch_ocean_gdf  # --ocean only
lazy from maptoposter.fetch.osm import fetch_layers

if TYPE_CHECKING:
    # Only used for type hints.
    from networkx import MultiDiGraph

    from maptoposter.fetch.osm import FetchedLayers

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
    # Flat path arrays per layer (exterior + interior rings as one compound
    # path each, mirroring geopandas' _PolygonPatch); PolygonLayer.paths()
    # gives the matplotlib Paths that the renderers draw with a plain
    # PathCollection, without importing geopandas at all.
    # Keyed by polygon_layers[*].name (e.g. "water", "parks", "farmland", ...).
    polygons: dict[str, PolygonLayer | None]
    # Keyed by line_layers[*].name (e.g. "rail"); each value is a list of Nx2
    # numpy coordinate arrays, same shape as one road edge above.
    lines: dict[str, list[np.ndarray] | None]
    crs: Any
    # The prepared bundle file that holds this data (read from or written to
    # the cache); absent if it is in memory only (a failed layer fetch or
    # cache write). The native PNG renderer maps this file (render.native_poster).
    bundle_path: NotRequired[str]
    # The map center projected into crs (project_center). None or absent in a
    # bundle written before the key existed; get_crop_limits then projects it.
    center_xy: NotRequired[tuple[float, float] | None]


def _polygon_layer(layer: FeatureLayer | None, crs: Any) -> PolygonLayer | None:
    """
    Filter a feature layer to Polygon/MultiPolygon geometries, project them
    into the given CRS (as GeoDataFrame.to_crs), and convert every polygon
    into the vertices and codes of a matplotlib `Path` (exterior ring +
    interior/hole rings combined into one compound path each).

    This exactly mirrors how geopandas builds polygon patches internally
    (geopandas.plotting._PolygonPatch / _plot_polygon_collection), so the
    rendered fill is identical, but the result is plain flat arrays
    (PolygonLayer): storing it in the bundle never imports geopandas or
    matplotlib, and drawing its paths() via `PathCollection` never needs
    geopandas, unlike a GeoDataFrame.

    Returns None if there's nothing to draw.
    """
    if layer is None:
        return None

    geoms = layer.of_types(features.POLYGON_TYPES)
    if len(geoms) == 0:
        return None

    geoms = features.to_crs(geoms, layer.crs, crs)
    geoms = geoms[~(shapely.is_missing(geoms) | shapely.is_empty(geoms))]
    # geopandas' _sanitize_geoms() normalizes geometries before extracting
    # components (canonical ring start point/winding). Match that exactly:
    # it doesn't change the shape, but it does change per-vertex ordering,
    # which shows up as sub-pixel antialiasing differences at fill edges
    # if skipped.
    parts = shapely.get_parts(shapely.normalize(geoms))
    # Each part's rings (exterior first, then holes) as one flat vertex array.
    # Codes are those make_compound_path gives Path(ring, closed=True) rings:
    # MOVETO, LINETOs, CLOSEPOLY on the closing vertex.
    vertices, vertex_parts = shapely.get_coordinates(parts, return_index=True)
    ring_sizes = shapely.get_num_coordinates(shapely.get_rings(parts))
    ring_ends = np.cumsum(ring_sizes)
    codes = np.full(len(vertices), LINETO, dtype=np.uint8)
    codes[(ring_ends - ring_sizes)[ring_sizes > 0]] = MOVETO
    codes[ring_ends[ring_sizes > 0] - 1] = CLOSEPOLY
    bounds = np.zeros(len(parts) + 1, dtype=np.int64)
    np.cumsum(np.bincount(vertex_parts, minlength=len(parts)), out=bounds[1:])
    return PolygonLayer(vertices, codes, bounds) if len(parts) else None


def _line_segments(layer: FeatureLayer | None, crs: Any) -> list[np.ndarray] | None:
    """
    Filter a feature layer to LineString/MultiLineString geometries, project
    them into the given CRS (as GeoDataFrame.to_crs), and flatten them into a
    list of Nx2 numpy coordinate arrays - the same plain-numpy shape used for
    road segments, so the render path can draw it with a LineCollection
    without geopandas.

    Returns None if there's nothing to draw.
    """
    if layer is None:
        return None

    lines = layer.of_types(features.LINE_TYPES)
    if len(lines) == 0:
        return None

    segments: list[np.ndarray] = []
    for geom in features.to_crs(lines, layer.crs, crs):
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


# Latitude limits of ox.projection.project_gdf's UTM choice (UPS beyond them),
# and its UPS CRSs.
_UTM_SOUTH_LIMIT = -80
_UTM_NORTH_LIMIT = 84
_UTM_LIMIT_MARGIN = 1e-6
_UPS_SOUTH_CRS = "epsg:32761"
_UPS_NORTH_CRS = "epsg:32661"


def _street_crs(lon: np.ndarray, lat: np.ndarray) -> CRS:
    """
    CRS that ox.projection.project_gdf picks for these node points, as in
    _project_road_segments, without importing osmnx.

    project_gdf (osmnx 2.x, to_crs=None, unprojected points) takes UPS if
    the points' centroid is beyond the UTM latitude limits, else
    gdf.estimate_utm_crs(), which reads only the total bounds, and returns
    gdf.to_crs(that). This does the same. A centroid lies within the bounds,
    so when the bounds are inside the limits (with a margin for rounding) the
    two corner points give the same CRS as every node.

    Without geopandas: the same shapely and pyproj calls that geopandas 1.x
    makes for these steps (points_from_xy, union_all, estimate_utm_crs on
    geographic points, and the CRS of to_crs). test_fetch_cache compares the
    result with osmnx.
    """
    lat_min, lat_max = float(lat.min()), float(lat.max())
    if _UTM_SOUTH_LIMIT + _UTM_LIMIT_MARGIN < lat_min and lat_max < _UTM_NORTH_LIMIT - _UTM_LIMIT_MARGIN:
        lon, lat = np.array([lon.min(), lon.max()]), np.array([lat_min, lat_max])
    points = shapely.points(np.asarray(lon, dtype="float64"), np.asarray(lat, dtype="float64"))
    centroid = shapely.union_all(points).centroid
    if centroid.y < _UTM_SOUTH_LIMIT:
        return CRS.from_user_input(_UPS_SOUTH_CRS)
    if centroid.y > _UTM_NORTH_LIMIT:
        return CRS.from_user_input(_UPS_NORTH_CRS)
    # estimate_utm_crs: the UTM zone at the center of the total bounds.
    minx, miny, maxx, maxy = shapely.total_bounds(points)
    x_center, y_center = np.mean([minx, maxx]), np.mean([miny, maxy])
    utm_crs_list = query_utm_crs_info(
        datum_name="WGS 84",
        area_of_interest=AreaOfInterest(
            west_lon_degree=x_center, south_lat_degree=y_center, east_lon_degree=x_center, north_lat_degree=y_center
        ),
    )
    if not utm_crs_list:
        raise RuntimeError("Unable to determine UTM CRS")
    return CRS.from_epsg(utm_crs_list[0].code)


def _project_street_network(
    net: street_network.StreetNetwork, crs: CRS | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, CRS]:
    """
    Project a StreetNetwork and classify its edges by highway tag.

    Returns the flat road arrays of _flat_roads (coords, offsets, class codes)
    and the projected CRS, made directly from the network's flat arrays (no
    array per edge). Same result as _flat_roads on _project_road_segments of
    the osmnx graph the network mirrors: same CRS, edge order and float64
    coordinates (one pyproj call over every coordinate row, as for edge
    geometries there). Only the class of merged edges with mixed highway
    values can differ (see street_network).

    crs: the _street_crs of the network's nodes, if already known.
    """
    if crs is None:
        n = net.n_nodes
        crs = _street_crs(net.lon[:n], net.lat[:n])
    x, y = Transformer.from_crs(street_network.SOURCE_CRS, crs, always_xy=True).transform(net.lon, net.lat)
    coords = np.ascontiguousarray(np.column_stack((x, y))[net.edge_coords], dtype=np.float64)
    offsets = np.asarray(net.edge_offsets, dtype=np.int64)
    code_of = {c: i for i, c in enumerate(ROAD_CLASSES)}
    classes = [_classify_highway(h) for h in net.highway_values] + [_classify_highway("unclassified")]
    codes = np.array([code_of[c] for c in classes], dtype=np.uint8)[net.highway]
    return coords, offsets, codes, crs


def _feature_layers(
    fetched: FetchedLayers, layers_config: LayersConfig, crs: CRS
) -> tuple[dict[str, PolygonLayer | None], dict[str, list[np.ndarray] | None]]:
    """The configured polygon and line layers of fetched, projected into crs (_polygon_layer, _line_segments)."""
    polygons = {
        layer["name"]: _polygon_layer(fetched["polygons"].get(layer["name"]), crs)
        for layer in layers_config["polygon_layers"]
    }
    lines = {
        layer["name"]: _line_segments(fetched["lines"].get(layer["name"]), crs)
        for layer in layers_config["line_layers"]
    }
    return polygons, lines


def project_center(crs: Any, lat: float, lon: float) -> tuple[float, float]:
    """The point (lat, lon) in WGS 84 projected into crs, as (x, y) in CRS units (always_xy)."""
    x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon, lat)
    return x, y


def prepare_render_data(
    point: tuple[float, float], dist: float, layers_config: LayersConfig, ocean: bool = False
) -> PreparedData:
    """
    Build (or load from cache) the theme-independent data needed to render a poster.

    On a warm run this maps a single bundle file and does no networkx unpickling,
    no ox.project_graph, no ox.plot_graph, and no geopandas import (water/parks are
    stored as flat path arrays, not GeoDataFrames), and no matplotlib import (cold
    or warm). If the prepared cache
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
        configured layer, flat path arrays (polygons) or Nx2 coordinate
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
        # The feature layers (shapely and pyproj calls, mostly without the GIL)
        # are projected on one worker thread while this thread projects the
        # roads. Both use the same CRS object: pyproj CRS and Transformer
        # objects are thread safe (pyproj >= 3.1: one PROJ context and one
        # PROJ object per thread). The worker alone uses the layer geometries.
        n = streets.n_nodes
        crs = _street_crs(streets.lon[:n], streets.lat[:n])
        with ThreadPoolExecutor(max_workers=1) as executor:
            layers_future = executor.submit(_feature_layers, fetched, layers_config, crs)
            road_coords, road_offsets, road_classes, _ = _project_street_network(streets, crs)
            road_twins = _road_twin_flags(road_coords, road_offsets, road_classes)
            polygons, lines = layers_future.result()
    else:
        segments, classes, crs = _project_road_segments(streets)
        road_coords, road_offsets, road_classes = _flat_roads(segments, classes)
        polygons, lines = _feature_layers(fetched, layers_config, crs)
        road_twins = _road_twin_flags(road_coords, road_offsets, road_classes)

    if ocean:
        ocean_gdf = _fetch_ocean_gdf(point, dist)
        polygons["ocean"] = _polygon_layer(None if ocean_gdf is None else FeatureLayer.from_frame(ocean_gdf), crs)

    bundle: PreparedData = {
        "road_coords": road_coords,
        "road_offsets": road_offsets,
        "road_classes": road_classes,
        "road_twins": road_twins,
        "polygons": polygons,
        "lines": lines,
        "crs": crs,
        "center_xy": project_center(crs, *point),
    }

    # None means the fetch failed (an area with no features gives an empty
    # FeatureLayer). Do not cache a bundle with a missing layer, or the layer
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
    vertex = np.arange(len(bits))
    pos = (vertex - np.repeat(starts, lengths)).astype(np.uint64)
    rpos = (np.repeat(offsets[1:] - 1, lengths) - vertex).astype(np.uint64)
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
    # Not a stable sort (slower): the members of each group are put in edge order below.
    order = np.argsort(group_key)
    sorted_key = group_key[order]
    new_group = np.ones(len(order), dtype=bool)
    new_group[1:] = sorted_key[1:] != sorted_key[:-1]
    group_start = np.flatnonzero(new_group)
    group_size = np.diff(np.append(group_start, len(order)))

    # Groups of two: the later segment is the twin if the orientations pair.
    two = group_start[group_size == 2]
    first, second = np.minimum(order[two], order[two + 1]), np.maximum(order[two], order[two + 1])
    pairs = orientation[second] == np.asarray(_TWIN_ORIENTATION_PARTNER)[orientation[first]]
    kept_more: list[int] = []
    dropped_more: list[int] = []
    # Larger groups: greedy one-to-one pairing in edge order.
    for start, size in zip(group_start[group_size > 2].tolist(), group_size[group_size > 2].tolist()):
        unpaired: tuple[list[int], list[int], list[int]] = ([], [], [])
        for member in sorted(order[start:start + size].tolist()):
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
    k = np.arange(int(pair_len.sum()))
    in_b = np.repeat(starts[b] - pair_start, pair_len) + k
    in_a = np.repeat(starts[a] + pair_len - 1 + pair_start, pair_len) - k
    equal = (bits[in_b, 0] == bits[in_a, 0]) & (bits[in_b, 1] == bits[in_a, 1])
    twins[b[np.logical_and.reduceat(equal, pair_start)]] = True
    return twins
