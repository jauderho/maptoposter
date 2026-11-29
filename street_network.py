"""
Street network builder: Overpass JSON -> simplified street network, without networkx.

Builds the same network as osmnx 2.2.0

    ox.graph_from_point(point, dist=dist, dist_type="bbox", network_type="all",
                        truncate_by_edge=True)        # simplify=True, retain_all=False

from the raw Overpass response(s), but keeps only what the poster needs (node
coordinates, edge node paths and the highway tag) in a few numpy arrays. The
steps and their order are those of osmnx.graph.graph_from_polygon:

  1. parse nodes and ways (_create_graph); several response chunks are merged
     with dict-update semantics (dedupe by OSM id, first-seen position, last
     value); consecutive duplicate node refs are dropped; oneway ways get one
     edge per node pair, two-way ways a forward and a reverse edge
  2. truncate to the buffered query polygon (truncate_graph_polygon with
     truncate_by_edge=True; boundary points count as inside)
  3. keep the largest weakly connected component
  4. simplify (simplify_graph: endpoint rules, path building, remove_rings)
  5. truncate to the bbox polygon, then keep the largest component again

Every rule that decides which edges survive, and in which order they are
drawn, follows the osmnx/networkx 2.2.0/3.7 code. That includes networkx's
adjacency insertion order, the endpoint set's iteration order (int hashes, so
deterministic) and the node order of a subgraph whose largest component is
less than half of the graph (a set order).

One intended difference: osmnx merges the highway values of a simplified edge
with list(set(values)), whose order depends on PYTHONHASHSEED, and the poster
classifies a list by its first element. Here a merged edge with mixed values
gets one value: the smallest by (highway_rank(value), value). The caller
passes highway_rank, so the poster's road-class order decides.

Usage (library):

    polygon, buffered = query_polygons((lat, lon), dist)    # needs osmnx
    responses = download_overpass_network(buffered)         # needs osmnx
    net = build_street_network(responses, buffered, polygon, highway_rank)

This module has no CLI and no side effects of its own; download_overpass_network
uses osmnx's HTTP layer (settings, rate limit, response cache).
"""

import inspect
import itertools
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from operator import itemgetter
from typing import TYPE_CHECKING, Final, cast

import numpy as np
from numpy.typing import NDArray

lazy import osmnx as ox
lazy from osmnx import _overpass as ox_overpass
lazy import shapely
lazy from shapely.geometry import LineString, MultiPolygon
lazy from shapely.ops import split

if TYPE_CHECKING:
    from shapely.geometry import Polygon

type Int64Array = NDArray[np.int64]
type Int32Array = NDArray[np.int32]
type FloatArray = NDArray[np.float64]
type BoolArray = NDArray[np.bool_]
type OverpassResponse = Mapping[str, object]

NETWORK_TYPE: Final = "all"
"""osmnx network_type of the poster's street query."""

SOURCE_CRS: Final = "epsg:4326"
"""CRS of StreetNetwork coordinates (osmnx settings.default_crs)."""

# graph._add_paths: "oneway" values for a one-way way, and for one reversed
# against its node order.
_ONEWAY_VALUES: Final = frozenset({"yes", "true", "1", "-1", "reverse", "T", "F"})
_REVERSED_VALUES: Final = frozenset({"-1", "reverse", "T"})

# graph_from_polygon buffers the query polygon by this many meters (in UTM).
_QUERY_BUFFER_M: Final = 500

# Highway code of an edge without a highway tag.
_NO_HIGHWAY: Final = -1


class StreetNetworkError(Exception):
    """The responses cannot give a street network (osmnx would raise too)."""


class OverpassResponseError(StreetNetworkError):
    """An Overpass response is malformed, an error, or partial (has a "remark")."""


class BuilderUnavailableError(Exception):
    """The installed osmnx does not provide what the builder relies on."""


@dataclass(slots=True, frozen=True)
class StreetNetwork:
    """
    Final street network, edges already in draw order.

    The coordinate table holds the n_nodes graph nodes first (osmnx node order),
    then the interior nodes of simplified edges. Edge i is drawn through
    coordinate rows edge_coords[edge_offsets[i]:edge_offsets[i + 1]]: its
    geometry for a simplified edge, else its two end nodes.

    Edge order is the order create_map_poster._project_road_segments gives the
    osmnx graph's edges (graph edge order, then a stable sort by the first
    appearance of u).
    """

    node_ids: Int64Array
    """OSM ids of the graph nodes (n_nodes)."""
    lon: FloatArray
    """Longitude of every coordinate row (graph nodes first)."""
    lat: FloatArray
    """Latitude of every coordinate row."""
    edge_u: Int32Array
    """Coordinate row of each edge's start node (< n_nodes)."""
    edge_v: Int32Array
    """Coordinate row of each edge's end node (< n_nodes)."""
    edge_offsets: Int64Array
    """Start of each edge in edge_coords, plus the total (n_edges + 1)."""
    edge_coords: Int32Array
    """Coordinate rows of all edges, concatenated."""
    highway: Int32Array
    """Index into highway_values, or -1 if the edge has no highway tag."""
    highway_values: tuple[str, ...]
    """Distinct highway tag values."""

    @property
    def n_nodes(self) -> int:
        return len(self.node_ids)

    @property
    def n_edges(self) -> int:
        return len(self.edge_u)

    def edge_highways(self) -> list[str | None]:
        """Highway value of each edge (None: no highway tag)."""
        values: list[str | None] = [*self.highway_values, None]
        return [values[c] for c in self.highway.tolist()]


# --- Query polygon and download (osmnx) ---


def query_polygons(point: tuple[float, float], dist: float) -> tuple[Polygon, Polygon]:
    """
    (polygon, buffered polygon) of graph_from_point(point, dist, dist_type="bbox").

    Uses the same osmnx helpers as graph_from_point -> graph_from_bbox ->
    graph_from_polygon: the bbox polygon, and its 500 m buffer in UTM projected
    back to lon/lat. The download uses the buffered polygon; the final
    truncation the bbox polygon.
    """
    polygon = ox.utils_geo.bbox_to_poly(ox.utils_geo.bbox_from_point(point, dist))
    poly_proj, crs_utm = ox.projection.project_geometry(polygon)
    buffered, _ = ox.projection.project_geometry(poly_proj.buffer(_QUERY_BUFFER_M), crs=crs_utm, to_latlong=True)
    return polygon, buffered


def builder_unavailable_reason() -> str | None:
    """
    Why the builder cannot be used with the installed osmnx, or None if it can.

    The builder reproduces osmnx 2.2.0 under its default settings and downloads
    through osmnx's private _overpass._download_overpass_network. A missing or
    changed private function, or a non-default setting that changes the graph,
    means the caller must use ox.graph_from_point instead.
    """
    try:
        download = getattr(ox_overpass, "_download_overpass_network", None)
    except ImportError:
        return "osmnx._overpass is missing"
    if not callable(download):
        return "osmnx._overpass._download_overpass_network is missing"
    try:
        params = list(inspect.signature(download).parameters)
    except (TypeError, ValueError):
        return "cannot read the signature of osmnx._overpass._download_overpass_network"
    if params != ["polygon", "network_type", "custom_filter"]:
        return f"osmnx._overpass._download_overpass_network has parameters {params}"
    s = ox.settings
    if s.all_oneway or NETWORK_TYPE in s.bidirectional_network_types:
        return "osmnx settings make the network bidirectional or all-oneway"
    if str(s.default_crs).lower() != SOURCE_CRS:
        return f"osmnx settings.default_crs is {s.default_crs!r}"
    if not {"highway", "oneway", "junction"} <= set(s.useful_tags_way):
        return "osmnx settings.useful_tags_way lacks highway, oneway or junction"
    if s.cache_only_mode:
        return "osmnx settings.cache_only_mode is on"
    return None


def download_overpass_network(buffered: Polygon) -> list[OverpassResponse]:
    """
    Download the street network Overpass response(s) for the buffered polygon.

    Goes through osmnx's own downloader, so the query, ox.settings (overpass_url,
    user agent, timeout), rate limiting and osmnx's response cache all behave as
    for ox.graph_from_point. Every response is checked with
    check_overpass_responses.

    Raises:
        BuilderUnavailableError: the osmnx private API is missing or changed.
        OverpassResponseError: a response is malformed or partial.
        (osmnx's own errors propagate: InsufficientResponseError for a non-JSON
        body, ResponseStatusCodeError, requests exceptions.)
    """
    reason = builder_unavailable_reason()
    if reason is not None:
        raise BuilderUnavailableError(reason)
    responses: list[OverpassResponse] = list(ox_overpass._download_overpass_network(buffered, NETWORK_TYPE, None))
    check_overpass_responses(responses)
    return responses


def check_overpass_responses(responses: Sequence[object]) -> None:
    """
    Reject responses that are not a complete Overpass JSON result.

    osmnx only logs an Overpass "remark" (a server-side runtime error or
    timeout: the elements are partial) and builds the graph anyway. (osmnx
    2.2.0 does not write a response with a remark to its own response cache,
    so a retry downloads again.) A partial network must never be drawn or
    cached, so any remark is an error here.

    Raises:
        OverpassResponseError: a response is not a dict, has no "elements" list,
            or has a "remark".
    """
    for i, response in enumerate(responses):
        if not isinstance(response, Mapping):
            raise OverpassResponseError(f"Overpass response {i} is a {type(response).__name__}, not a JSON object")
        if "remark" in response:
            raise OverpassResponseError(f"Overpass response {i} is partial or failed: remark {response['remark']!r}")
        if not isinstance(response.get("elements"), list):
            raise OverpassResponseError(f"Overpass response {i} has no 'elements' list")


# --- Parsing ---


@dataclass(slots=True)
class _Graph:
    """
    Mutable multi-digraph over node indices 0..N-1, as parallel edge arrays.

    nodes lists the live nodes in networkx node order. Edge t is its insertion
    time: networkx iterates a node's successors in order of each neighbor's
    first edge, and parallel edges in insertion order, so sorting by
    (node position, pair time, t) reproduces G.edges() order.
    """

    ids: Int64Array
    lon: FloatArray
    lat: FloatArray
    nodes: Int64Array
    eu: Int64Array
    ev: Int64Array
    et: Int64Array
    ehw: Int32Array
    egeom: Int64Array

    def keep_nodes(self, keep: BoolArray) -> None:
        """Remove every node with keep[node] False (keep has length N) and its edges."""
        self.nodes = self.nodes[keep[self.nodes]]
        ok = keep[self.eu] & keep[self.ev]
        if not ok.all():
            self.eu, self.ev, self.et = self.eu[ok], self.ev[ok], self.et[ok]
            self.ehw, self.egeom = self.ehw[ok], self.egeom[ok]


def _dedupe_last_value(ids: Int64Array) -> tuple[Int64Array, Int64Array]:
    """
    Dict-update semantics for repeated ids: (order, value_index).

    order lists the distinct ids by first occurrence; value_index[k] is the
    position of the last occurrence of ids[order[k]] (the value a dict keeps).
    """
    uniq, first = np.unique(ids, return_index=True)
    if len(uniq) == len(ids):
        order = np.arange(len(ids), dtype=np.int64)
        return order, order
    _, last_rev = np.unique(ids[::-1], return_index=True)
    last = len(ids) - 1 - last_rev
    by_first = np.argsort(first, kind="stable")
    return first[by_first].astype(np.int64), last[by_first].astype(np.int64)


def _parse(responses: Iterable[OverpassResponse], highway_codes: dict[str, int]) -> _Graph:
    """graph._create_graph without networkx: nodes, then one edge per way node pair."""
    node_ids: list[Int64Array] = []
    node_lon: list[FloatArray] = []
    node_lat: list[FloatArray] = []
    ways: dict[int, Mapping[str, object]] = {}
    get_id, get_lon, get_lat = itemgetter("id"), itemgetter("lon"), itemgetter("lat")
    try:
        for response in responses:
            elements = response["elements"]
            if not isinstance(elements, list):
                raise OverpassResponseError("Overpass response has no 'elements' list")
            nodes = [e for e in elements if e["type"] == "node"]
            node_ids.append(np.fromiter(map(get_id, nodes), dtype=np.int64, count=len(nodes)))
            node_lon.append(np.fromiter(map(get_lon, nodes), dtype=np.float64, count=len(nodes)))
            node_lat.append(np.fromiter(map(get_lat, nodes), dtype=np.float64, count=len(nodes)))
            for e in elements:
                if e["type"] == "way":
                    ways[e["id"]] = e
    except (KeyError, TypeError, ValueError) as e:
        raise OverpassResponseError(f"malformed Overpass element: {e!r}") from e

    ids = np.concatenate(node_ids) if node_ids else np.empty(0, dtype=np.int64)
    if len(ids) == 0 and not ways:
        raise StreetNetworkError("No data elements in server response. Check query location/filters and log.")
    order, value = _dedupe_last_value(ids)
    lon = np.concatenate(node_lon)[value] if node_ids else np.empty(0)
    lat = np.concatenate(node_lat)[value] if node_ids else np.empty(0)
    ids = ids[order]

    eu, ev, ehw = _way_edges(list(ways.values()), ids, highway_codes)
    n_edges = len(eu)
    return _Graph(
        ids=ids,
        lon=lon,
        lat=lat,
        nodes=np.arange(len(ids), dtype=np.int64),
        eu=eu,
        ev=ev,
        et=np.arange(n_edges, dtype=np.int64),
        ehw=ehw,
        egeom=np.full(n_edges, -1, dtype=np.int64),
    )


def _way_tags(way: Mapping[str, object], highway_codes: dict[str, int]) -> tuple[int, bool, bool]:
    """(highway code, oneway, reversed) of a way, as graph._add_paths decides them."""
    tags = way.get("tags")
    if not isinstance(tags, Mapping):
        return _NO_HIGHWAY, False, False
    highway = tags.get("highway")
    if highway is None:
        code = _NO_HIGHWAY
    elif isinstance(highway, str):
        code = highway_codes.setdefault(highway, len(highway_codes))
    else:
        raise OverpassResponseError(f"way {way.get('id')} has a non-string highway tag {highway!r}")
    oneway = tags.get("oneway")
    is_oneway = oneway in _ONEWAY_VALUES or tags.get("junction") == "roundabout"
    return code, is_oneway, is_oneway and oneway in _REVERSED_VALUES


def _way_edges(
    ways: list[Mapping[str, object]], ids: Int64Array, highway_codes: dict[str, int]
) -> tuple[Int64Array, Int64Array, Int32Array]:
    """
    Edges of all ways in networkx insertion order: (u, v, highway code).

    Per way, as _convert_path and _add_paths: consecutive duplicate node refs
    dropped, node list reversed for a reversed oneway, the forward pairs, then
    (two-way ways only) the reversed pairs.
    """
    n_ways = len(ways)
    hw_code = np.empty(n_ways, dtype=np.int32)
    oneway = np.empty(n_ways, dtype=np.bool_)
    reverse = np.empty(n_ways, dtype=np.bool_)
    try:
        for i, way in enumerate(ways):
            hw_code[i], oneway[i], reverse[i] = _way_tags(way, highway_codes)
        node_lists = [cast("list[int]", w["nodes"]) for w in ways]
        lengths = np.fromiter(map(len, node_lists), dtype=np.int64, count=n_ways)
        refs = np.fromiter(itertools.chain.from_iterable(node_lists), dtype=np.int64, count=int(lengths.sum()))
    except (KeyError, TypeError, ValueError) as e:
        raise OverpassResponseError(f"malformed Overpass way: {e!r}") from e

    way_of = np.repeat(np.arange(n_ways, dtype=np.int64), lengths)
    # _convert_path: [group[0] for group in groupby(nodes)]
    keep = np.ones(len(refs), dtype=np.bool_)
    keep[1:] = (refs[1:] != refs[:-1]) | (way_of[1:] != way_of[:-1])
    if not keep.all():
        refs, way_of = refs[keep], way_of[keep]
        lengths = np.bincount(way_of, minlength=n_ways).astype(np.int64)
    starts = np.cumsum(lengths) - lengths
    rev = reverse[way_of]
    if rev.any():
        pos = np.arange(len(refs), dtype=np.int64)
        w = way_of[rev]
        pos[rev] = 2 * starts[w] + lengths[w] - 1 - pos[rev]
        refs = refs[pos]

    # Node ids -> node indices. A ref to a node missing from the response would
    # become a node without coordinates in osmnx, which then fails later on.
    by_id = np.argsort(ids, kind="stable")
    sorted_ids = ids[by_id]
    k = np.searchsorted(sorted_ids, refs)
    k_clip = np.minimum(k, max(len(sorted_ids) - 1, 0))
    found = (k < len(sorted_ids)) & (sorted_ids[k_clip] == refs) if len(sorted_ids) else np.zeros(len(refs), dtype=np.bool_)
    if not found.all():
        bad = int(np.flatnonzero(~found)[0])
        way_id = ways[int(way_of[bad])].get("id")
        raise StreetNetworkError(f"way {way_id} references node {int(refs[bad])}, which is not in the Overpass response")
    idx = by_id[k_clip]

    pair = np.flatnonzero(way_of[1:] == way_of[:-1])
    pair_way = way_of[pair]
    fwd_u, fwd_v = idx[pair], idx[pair + 1]
    two_way = ~oneway[pair_way]
    eu = np.concatenate((fwd_u, fwd_v[two_way]))
    ev = np.concatenate((fwd_v, fwd_u[two_way]))
    eway = np.concatenate((pair_way, pair_way[two_way]))
    is_rev = np.concatenate((np.zeros(len(pair), dtype=np.int64), np.ones(int(two_way.sum()), dtype=np.int64)))
    order = np.argsort(2 * eway + is_rev, kind="stable")
    return eu[order], ev[order], hw_code[eway[order]]


# --- Truncation ---


def _quadrat_cut_geometry(geom: Polygon, quadrat_width: float) -> MultiPolygon:
    """utils_geo._quadrat_cut_geometry of osmnx 2.2.0 (same shapely calls, same pieces)."""
    min_num = 3
    left, bottom, right, top = geom.bounds
    x_num = int(np.ceil((right - left) / quadrat_width) + 1)
    y_num = int(np.ceil((top - bottom) / quadrat_width) + 1)
    x_points = np.linspace(left, right, num=max(x_num, min_num))
    y_points = np.linspace(bottom, top, num=max(y_num, min_num))
    vertical_lines = [LineString([(x, y_points[0]), (x, y_points[-1])]) for x in x_points]
    horizont_lines = [LineString([(x_points[0], y), (x_points[-1], y)]) for y in y_points]
    geoms = [geom]
    for line in vertical_lines + horizont_lines:
        geoms = [part for g in geoms for part in (split(g, line).geoms if g.intersects(line) else [g])]
    return MultiPolygon(geoms)


def _points_in_polygon(x: FloatArray, y: FloatArray, polygon: Polygon) -> BoolArray:
    """
    utils_geo._intersect_index_quadrats of osmnx 2.2.0, vectorized.

    A point is inside if it intersects (boundary included) one of the
    polygon's quadrats after buffer(0). The bounds test stands in for the
    r-tree query, which selects the same candidates.
    """
    inside = np.zeros(len(x), dtype=np.bool_)
    quadrat_width = max(0.1, float(np.sqrt(polygon.area)) / 10)
    for piece in _quadrat_cut_geometry(polygon, quadrat_width).geoms:
        piece_buff = piece.buffer(0)
        if not (piece_buff.is_valid and piece_buff.area > 0):
            continue
        minx, miny, maxx, maxy = piece_buff.bounds
        cand = np.flatnonzero(~inside & (x >= minx) & (x <= maxx) & (y >= miny) & (y <= maxy))
        if len(cand):
            shapely.prepare(piece_buff)
            inside[cand[shapely.intersects_xy(piece_buff, x[cand], y[cand])]] = True
    return inside


def _truncate(g: _Graph, polygon: Polygon) -> None:
    """truncate.truncate_graph_polygon(g, polygon, truncate_by_edge=True)."""
    n = len(g.ids)
    inside = np.zeros(n, dtype=np.bool_)
    inside[g.nodes] = _points_in_polygon(g.lon[g.nodes], g.lat[g.nodes], polygon)
    if not inside.any():
        raise StreetNetworkError("Found no graph nodes within the requested polygon.")
    # An outside node stays if any neighbor (either direction) is inside.
    keep = inside.copy()
    keep[g.eu[inside[g.ev]]] = True
    keep[g.ev[inside[g.eu]]] = True
    g.keep_nodes(keep)


# --- Weakly connected components ---


def _component_labels(n: int, u: Int64Array, v: Int64Array) -> Int64Array:
    """
    Weakly connected component label (its smallest node index) of nodes 0..n-1.

    Hook-and-compress union-find over the edge arrays: every root with an edge
    to a smaller root is pointed at the smallest one, then all paths are
    compressed; repeat until no edge joins two roots. Pointers only go to
    smaller indices, so there are no cycles, and every round reduces the root
    count while an edge still joins two roots.
    """
    parent = np.arange(n, dtype=np.int64)
    while True:
        pu, pv = parent[u], parent[v]
        cross = pu != pv
        if not cross.any():
            return parent
        pu, pv = pu[cross], pv[cross]
        np.minimum.at(parent, np.maximum(pu, pv), np.minimum(pu, pv))
        while True:
            grand = parent[parent]
            if np.array_equal(grand, parent):
                break
            parent = grand


def _pair_table(g: _Graph) -> tuple[Int64Array, Int64Array, Int64Array, Int64Array]:
    """
    Distinct directed pairs (u, v) sorted by u * N + v: (u, v, time, first edge).

    time is the pair's first edge insertion time (its position in u's
    successor dict); first edge is that edge's index (networkx "key 0").
    """
    n = len(g.ids)
    key = g.eu * n + g.ev
    order = np.lexsort((g.et, key))
    sorted_key = key[order]
    first = np.ones(len(order), dtype=np.bool_)
    first[1:] = sorted_key[1:] != sorted_key[:-1]
    first_edge = order[first]
    return g.eu[first_edge], g.ev[first_edge], g.et[first_edge], first_edge


def _set_order_component(g: _Graph, source: int, members: BoolArray) -> Int64Array:
    """
    Node order of nx.MultiDiGraph(G.subgraph(cc)) when 2 * len(cc) < len(G).

    networkx then iterates the subgraph's nodes in the order of the Python set
    show_nodes built from cc, and cc is the set _plain_bfs filled. Both sets
    hold OSM ids, so this replays the same set operations in the same order.
    BFS visits successors in successor-dict order, then predecessors; every
    caller runs right after a graph copy, which leaves each predecessor dict
    in node order.
    """
    pu, pv, ptime, _ = _pair_table(g)
    pos = np.full(len(g.ids), -1, dtype=np.int64)
    pos[g.nodes] = np.arange(len(g.nodes), dtype=np.int64)
    sel = members[pu]
    pu, pv, ptime = pu[sel], pv[sel], ptime[sel]
    succ: dict[int, list[int]] = {}
    by_time = np.lexsort((ptime, pu))
    for a, b in zip(pu[by_time].tolist(), pv[by_time].tolist()):
        succ.setdefault(a, []).append(b)
    pred: dict[int, list[int]] = {}
    by_pos = np.lexsort((pos[pu], pv))
    for a, b in zip(pv[by_pos].tolist(), pu[by_pos].tolist()):
        pred.setdefault(a, []).append(b)

    ids = g.ids.tolist()
    seen = {ids[source]}
    nextlevel = [source]
    while nextlevel:
        thislevel, nextlevel = nextlevel, []
        for node in thislevel:
            for w in itertools.chain(succ.get(node, ()), pred.get(node, ())):
                if ids[w] not in seen:
                    seen.add(ids[w])
                    nextlevel.append(w)
    index = {ids[i]: i for i in np.flatnonzero(members).tolist()}
    # G.subgraph(cc) -> show_nodes(nbunch_iter(cc)): a new set filled from cc's iteration.
    subgraph_nodes: set[int] = set()
    for node_id in seen:
        subgraph_nodes.add(node_id)
    return np.array([index[i] for i in subgraph_nodes], dtype=np.int64)


def _largest_component(g: _Graph) -> None:
    """truncate.largest_component(g, strongly=False)."""
    labels = _component_labels(len(g.ids), g.eu, g.ev)[g.nodes]
    if len(labels) == 0 or (labels == labels[0]).all():
        return
    # networkx yields components in order of their first node; max() keeps
    # the first of equal sizes.
    comp, first, sizes = np.unique(labels, return_index=True, return_counts=True)
    by_first = np.argsort(first, kind="stable")
    best = by_first[int(np.argmax(sizes[by_first]))]
    members = np.zeros(len(g.ids), dtype=np.bool_)
    members[g.nodes[labels == comp[best]]] = True
    if 2 * int(sizes[best]) < len(g.nodes):
        new_order = _set_order_component(g, int(g.nodes[first[best]]), members)
        g.keep_nodes(members)
        g.nodes = new_order
    else:
        g.keep_nodes(members)


# --- Simplification ---


@dataclass(slots=True)
class _NodeStats:
    """Per-node degree data, indexed by node index (length N)."""

    endpoint: BoolArray
    nb_a: Int64Array
    nb_b: Int64Array


def _node_stats(g: _Graph) -> _NodeStats:
    """
    simplification._is_endpoint for every live node, plus each node's two
    neighbors (meaningful for non-endpoints, which have exactly two).
    """
    n = len(g.ids)
    out_deg = np.bincount(g.eu, minlength=n)
    in_deg = np.bincount(g.ev, minlength=n)
    self_loop = np.zeros(n, dtype=np.bool_)
    self_loop[g.eu[g.eu == g.ev]] = True
    # Distinct (node, neighbor) pairs over both edge directions.
    nb_key = np.unique(np.concatenate((g.eu * n + g.ev, g.ev * n + g.eu)))
    node_of, nb = nb_key // n, nb_key % n
    nb_count = np.bincount(node_of, minlength=n)
    degree = out_deg + in_deg
    endpoint = self_loop | (out_deg == 0) | (in_deg == 0) | ~((nb_count == 2) & ((degree == 2) | (degree == 4)))
    start = np.searchsorted(node_of, np.arange(n, dtype=np.int64))
    two = np.flatnonzero(nb_count == 2)
    nb_a = np.full(n, -1, dtype=np.int64)
    nb_b = np.full(n, -1, dtype=np.int64)
    nb_a[two] = nb[start[two]]
    nb_b[two] = nb[start[two] + 1]
    return _NodeStats(endpoint=endpoint, nb_a=nb_a, nb_b=nb_b)


@dataclass(slots=True)
class _Paths:
    """Node paths of the simplified edges: path k is flat[offsets[k]:offsets[k + 1]]."""

    flat: Int64Array
    offsets: Int64Array


def _choose_highway(codes: list[int], priority: list[int]) -> int:
    """Highway code of a merged edge: its single value, -1 if none, else the best priority."""
    values = {c for c in codes if c != _NO_HIGHWAY}
    if not values:
        return _NO_HIGHWAY
    if len(values) == 1:
        return values.pop()
    return min(values, key=priority.__getitem__)


def _simplify(g: _Graph, priority: list[int]) -> _Paths:
    """
    simplification.simplify_graph(g) with remove_rings=True, for the highway
    attribute and the path geometry only.

    Paths are walked exactly as _get_paths_to_simplify/_build_path walk them:
    endpoints in set iteration order, each endpoint's successors in adjacency
    order. A non-endpoint node has exactly two neighbors, so at each step the
    only candidate is the neighbor the walk did not come from; the walk stops
    at an endpoint, closes a loop back to its start, or ends where osmnx logs
    "Unexpected simplify pattern".
    """
    n = len(g.ids)
    stats = _node_stats(g)
    alive = np.zeros(n, dtype=np.bool_)
    alive[g.nodes] = True
    endpoint = stats.endpoint & alive

    pu, pv, ptime, pedge = _pair_table(g)
    pair_key = pu * n + pv
    phw = g.ehw[pedge]

    def lookup(a: Int64Array, b: Int64Array) -> tuple[BoolArray, Int32Array]:
        key = a * n + b
        k = np.minimum(np.searchsorted(pair_key, key), max(len(pair_key) - 1, 0))
        ok = pair_key[k] == key if len(pair_key) else np.zeros(len(key), dtype=np.bool_)
        return ok, np.where(ok, phw[k], _NO_HIGHWAY).astype(np.int32)

    inner = np.flatnonzero(alive & ~stats.endpoint)
    has_a = np.zeros(n, dtype=np.bool_)
    has_b = np.zeros(n, dtype=np.bool_)
    hw_a = np.full(n, _NO_HIGHWAY, dtype=np.int32)
    hw_b = np.full(n, _NO_HIGHWAY, dtype=np.int32)
    has_a[inner], hw_a[inner] = lookup(inner, stats.nb_a[inner])
    has_b[inner], hw_b[inner] = lookup(inner, stats.nb_b[inner])

    # Successors of endpoints in adjacency order (pair time).
    sel = endpoint[pu]
    order = np.lexsort((ptime[sel], pu[sel]))
    su, sv, shw = pu[sel][order], pv[sel][order], phw[sel][order]
    succ_start = np.searchsorted(su, np.arange(n + 1, dtype=np.int64)).tolist()
    succ_v, succ_hw = sv.tolist(), shw.tolist()

    ids = g.ids.tolist()
    ep_nodes = g.nodes[endpoint[g.nodes]].tolist()
    index_of = {ids[i]: i for i in ep_nodes}
    endpoints = {ids[i] for i in ep_nodes}  # same set, same insertion order as osmnx

    is_ep = endpoint.tolist()
    nb_a, nb_b = stats.nb_a.tolist(), stats.nb_b.tolist()
    has_a_l, has_b_l, hw_a_l, hw_b_l = has_a.tolist(), has_b.tolist(), hw_a.tolist(), hw_b.tolist()

    flat: list[int] = []
    offsets = [0]
    new_u: list[int] = []
    new_v: list[int] = []
    new_hw: list[int] = []
    interior: list[int] = []
    for ep_id in endpoints:
        e = index_of[ep_id]
        for j in range(succ_start[e], succ_start[e + 1]):
            s = succ_v[j]
            if is_ep[s]:
                continue
            path = [e, s]
            codes = [succ_hw[j]]
            prev, cur = e, s
            while True:
                if nb_a[cur] == prev:
                    q, ok, h = nb_b[cur], has_b_l[cur], hw_b_l[cur]
                else:
                    q, ok, h = nb_a[cur], has_a_l[cur], hw_a_l[cur]
                if not ok:
                    break  # no successor left: a dead end (or [e, s] at the first step)
                if q == e:
                    if cur != s:  # _build_path closes the loop; its first step never does
                        path.append(e)
                        codes.append(h)
                    break
                path.append(q)
                codes.append(h)
                if is_ep[q]:
                    break
                prev, cur = cur, q
            flat.extend(path)
            offsets.append(len(flat))
            new_u.append(e)
            new_v.append(path[-1])
            new_hw.append(_choose_highway(codes, priority))
            interior.extend(path[1:-1])

    # Add the merged edges after every path is built, then drop the interior nodes.
    n_new = len(new_u)
    base = int(g.et.max()) + 1 if len(g.et) else 0
    g.eu = np.concatenate((g.eu, np.array(new_u, dtype=np.int64)))
    g.ev = np.concatenate((g.ev, np.array(new_v, dtype=np.int64)))
    g.et = np.concatenate((g.et, np.arange(base, base + n_new, dtype=np.int64)))
    g.ehw = np.concatenate((g.ehw, np.array(new_hw, dtype=np.int32)))
    g.egeom = np.concatenate((g.egeom, np.arange(n_new, dtype=np.int64)))
    keep = np.ones(n, dtype=np.bool_)
    keep[np.array(interior, dtype=np.int64)] = False
    g.keep_nodes(keep)

    _remove_rings(g)
    return _Paths(flat=np.array(flat, dtype=np.int64), offsets=np.array(offsets, dtype=np.int64))


def _remove_rings(g: _Graph) -> None:
    """simplification._remove_rings: drop every weak component without an endpoint."""
    n = len(g.ids)
    endpoint = _node_stats(g).endpoint
    labels = _component_labels(n, g.eu, g.ev)
    has_endpoint = np.zeros(n, dtype=np.bool_)
    has_endpoint[labels[g.nodes[endpoint[g.nodes]]]] = True
    g.keep_nodes(has_endpoint[labels])


# --- Output ---


def _draw_order(g: _Graph) -> Int64Array:
    """
    Edge indices in the order _project_road_segments draws the osmnx graph.

    G.edges() order is (node position of u, pair time, insertion time). The
    projection then stable-sorts edges by the rank of u, where a node's rank is
    its first appearance as u or v in that order.
    """
    n = len(g.ids)
    pos = np.full(n, -1, dtype=np.int64)
    pos[g.nodes] = np.arange(len(g.nodes), dtype=np.int64)
    pu, pv, ptime, _ = _pair_table(g)
    pair_time = np.empty(len(g.eu), dtype=np.int64)
    key = g.eu * n + g.ev
    pair_time[:] = ptime[np.searchsorted(pu * n + pv, key)]
    graph_order = np.lexsort((g.et, pair_time, pos[g.eu]))
    ends = np.empty(2 * len(graph_order), dtype=np.int64)
    ends[0::2], ends[1::2] = g.eu[graph_order], g.ev[graph_order]
    rank = np.zeros(n, dtype=np.int64)
    uniq, first = np.unique(ends, return_index=True)
    rank[uniq] = first
    return graph_order[np.argsort(rank[g.eu[graph_order]], kind="stable")]


def _assemble(g: _Graph, paths: _Paths, highway_codes: dict[str, int]) -> StreetNetwork:
    """Pack the final graph into a StreetNetwork, edges in draw order."""
    n = len(g.ids)
    order = _draw_order(g)
    eu, ev, egeom = g.eu[order], g.ev[order], g.egeom[order]

    # Coordinate rows: graph nodes first, then interior nodes of geometries.
    lengths = np.where(egeom >= 0, paths.offsets[egeom + 1] - paths.offsets[egeom], 2)
    edge_offsets = np.zeros(len(order) + 1, dtype=np.int64)
    np.cumsum(lengths, out=edge_offsets[1:])
    edge_nodes = np.empty(int(edge_offsets[-1]), dtype=np.int64)
    straight = egeom < 0
    edge_nodes[edge_offsets[:-1][straight]] = eu[straight]
    edge_nodes[edge_offsets[:-1][straight] + 1] = ev[straight]
    geo = np.flatnonzero(~straight)
    if len(geo):
        src_start = paths.offsets[egeom[geo]]
        geo_len = lengths[geo]
        rel = np.arange(int(geo_len.sum()), dtype=np.int64) - np.repeat(np.cumsum(geo_len) - geo_len, geo_len)
        edge_nodes[np.repeat(edge_offsets[geo], geo_len) + rel] = paths.flat[np.repeat(src_start, geo_len) + rel]

    row = np.full(n, -1, dtype=np.int64)
    row[g.nodes] = np.arange(len(g.nodes), dtype=np.int64)
    extra = np.unique(edge_nodes[row[edge_nodes] < 0])
    row[extra] = np.arange(len(g.nodes), len(g.nodes) + len(extra), dtype=np.int64)
    coord_nodes = np.concatenate((g.nodes, extra))

    values = tuple(sorted(highway_codes, key=highway_codes.__getitem__))
    return StreetNetwork(
        node_ids=g.ids[g.nodes],
        lon=g.lon[coord_nodes],
        lat=g.lat[coord_nodes],
        edge_u=row[eu].astype(np.int32),
        edge_v=row[ev].astype(np.int32),
        edge_offsets=edge_offsets,
        edge_coords=row[edge_nodes].astype(np.int32),
        highway=g.ehw[order].astype(np.int32),
        highway_values=values,
    )


def _default_rank(_value: str) -> int:
    return 0


def build_street_network(
    responses: Iterable[OverpassResponse],
    buffered: Polygon,
    polygon: Polygon,
    highway_rank: Callable[[str], int] = _default_rank,
) -> StreetNetwork:
    """
    Build the simplified street network from Overpass response(s).

    Args:
        responses: Overpass JSON response(s) of the street query (one per
            osmnx sub-query). Only read, never modified.
        buffered: Buffered query polygon (query_polygons()[1]).
        polygon: Bbox polygon (query_polygons()[0]).
        highway_rank: Rank of a highway value, lower is preferred. A merged
            edge with mixed highway values keeps the value with the smallest
            (rank, value); see the module docstring.

    Raises:
        OverpassResponseError: a malformed element.
        StreetNetworkError: no elements, a way that references a missing node,
            or no node inside a polygon (osmnx raises for each of these too).
    """
    highway_codes: dict[str, int] = {}
    g = _parse(responses, highway_codes)
    _truncate(g, buffered)
    _largest_component(g)
    values = sorted(highway_codes, key=lambda h: (highway_rank(h), h))
    priority = [0] * len(highway_codes)
    for p, h in enumerate(values):
        priority[highway_codes[h]] = p
    paths = _simplify(g, priority)
    if len(g.nodes) == 0:
        raise StreetNetworkError("Graph contains no nodes.")
    _truncate(g, polygon)
    _largest_component(g)
    return _assemble(g, paths, highway_codes)
