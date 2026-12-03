"""
Geofabrik Postpass as an opt-in, last-resort source of map data.

Postpass (https://github.com/woodpeck/postpass) runs SQL on an osm2pgsql
import of OSM. It is OFF by default. When enabled (--postpass, or
MAPTOPOSTER_POSTPASS=1), it is the last fallback: it is used only for a
download that failed on every Overpass endpoint (overpass_fallback).

It is not selectable as the primary source. Its terms rule out default or
mass use, and only the street network is at exact parity with Overpass; the
feature layers follow osm2pgsql's way/area split (see below). As a last
resort it can only turn a failed poster into a complete one.

The terms of the public instance are binding:

  * one request at a time: a process-wide lock serializes every request,
    whatever the thread;
  * a User-Agent that names this program;
  * results are cached: they go into the same raw caches (same keys) as
    Overpass data;
  * index-friendly queries: every table is filtered by "geom && envelope"
    first, then ST_Intersects with the query polygon and jsonb tag tests;
  * no default or mass use: opt-in only, last in the chain.

HTTP 429 and 503 wait for Retry-After (60 s if absent, MAX_RETRY_WAIT_S at
most) and retry. After MAX_CONSECUTIVE_FAILURES failed attempts in a row,
Postpass is off for the rest of the run.

Streets: one query over postpass_line, plus closed highway ways stored as
areas in postpass_polygon (their ST_Boundary ring), joined to the osm2pgsql
middle table planet_osm_ways for the exact node ids. The way filter is
osmnx's own network_type="all" filter (_overpass._NETWORK_EXCLUDED_PATTERNS),
translated to SQL regex tests with Overpass's "!~" meaning (key absent or
value not matching). The rows become Overpass-style elements (nodes sorted by
id, then ways sorted by id, as Overpass outputs them), which go unchanged to
street_network.build_street_network.

Postpass has no node table, so node coordinates come from the way
geometries: osm2pgsql drops consecutive points at the same location, so the
node list is matched after dropping consecutive duplicate node refs. A ring
from postpass_polygon (ST_Boundary of the area) may be reversed and may start
at another vertex than the way's first node (seen on live data); its
direction and start are taken from the coordinates of nodes it shares with
other ways. A ring that shares too few nodes to fix them keeps Postpass's
order: its unshared nodes may then get each other's coordinates, but the
drawn segments are the same.

Distinct consecutive nodes at one location are common in real data, and
osm2pgsql keeps one point for them, so a way can have fewer points than
nodes. Its nodes are aligned to its points: nodes known from other ways are
anchors, and what stays open follows a fixed rule (a run of nodes at one
location collapses onto the earlier point). Only zero-length pieces move, so
the drawn segments are the same. The response is unusable (PostpassError)
only if a way has more points than nodes, or no alignment fits the anchors.

Feature layers: one combined query per area for every layer of layers.json
(an OR of their tag rules over postpass_point, postpass_line and
postpass_polygon), returning only the tag keys used. The rows are split per
layer by osmnx's own features._filter_features, so each layer is a
GeoDataFrame indexed by (element, id) like osmnx's (geometry plus the queried
tag columns; osmnx's "nodes"/"ways" member columns are absent). A way is a
LineString or Polygon as osm2pgsql's postpass.lua decides (by tag key), which
can differ from osmnx's rules for unusual tag combinations.

Postpass data can lag Overpass (each answer carries its replication timestamp).

Usage (library):

    postpass.configure(enabled=True, url=postpass.DEFAULT_URL)  # --postpass, --postpass-url
    with postpass.session(point, dist, layers_config):
        postpass.street_responses(buffered)      # Overpass-style responses
        postpass.features(point, dist, tags)     # one layer's GeoDataFrame

This module has no CLI; maptoposter/cli.py documents the switches.
Importing it has no side effects.
"""

import json
import logging
import math
import os
import threading
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Final, cast

lazy import geopandas as gpd
lazy import requests
lazy import shapely
lazy from osmnx import _overpass as ox_overpass
lazy from osmnx import features as ox_features
lazy from osmnx import settings as ox_settings
lazy from osmnx import utils_geo as ox_utils_geo
lazy from osmnx._errors import InsufficientResponseError
lazy from shapely.geometry import shape

from maptoposter.fetch import overpass as overpass_fallback
lazy from maptoposter.fetch import street_network

if TYPE_CHECKING:
    from geopandas import GeoDataFrame
    from shapely.geometry import MultiPolygon, Polygon
    from shapely.geometry.base import BaseGeometry

logger = logging.getLogger(__name__)

type OsmTags = Mapping[str, bool | str | list[str]]
type OverpassResponse = dict[str, object]
type Coord = tuple[float, float]

DEFAULT_URL: Final = "https://postpass.geofabrik.de/api/interpreter"
ENABLE_ENV: Final = "MAPTOPOSTER_POSTPASS"
USER_AGENT: Final = f"{overpass_fallback.USER_AGENT_PREFIX} Postpass client"
TIMEOUT_S: Final = 300.0
RETRY_STATUSES: Final = frozenset({429, 503})
DEFAULT_RETRY_WAIT_S: Final = 60.0
MAX_RETRY_WAIT_S: Final = 300.0
"""A longer Retry-After counts as a failure instead of a wait."""
MAX_CONSECUTIVE_FAILURES: Final = 3

# Way tags the street builder reads (graph._add_paths).
_STREET_TAG_KEYS: Final = ("highway", "oneway", "junction")
_COORD_DECIMALS: Final = 7  # OSM coordinate precision; Postpass prints 9 digits
_TRUE_VALUES: Final = frozenset({"1", "true", "yes", "on"})

# One request at a time, process-wide (Postpass terms).
_REQUEST_LOCK: Final = threading.Lock()


class PostpassError(Exception):
    """Postpass could not give usable data for a request."""


class PostpassUnavailableError(PostpassError):
    """Postpass is off for the rest of the run after repeated failures."""


# --- Configuration ---


@dataclass(frozen=True, slots=True)
class PostpassConfig:
    enabled: bool = False
    url: str = DEFAULT_URL


_config = PostpassConfig()


def env_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """Whether MAPTOPOSTER_POSTPASS asks for Postpass (1, true, yes or on)."""
    return (os.environ if environ is None else environ).get(ENABLE_ENV, "").strip().lower() in _TRUE_VALUES


def parse_url(value: str) -> str:
    """
    --postpass-url value: an http(s) interpreter URL.

    Raises:
        ValueError: not an http(s) URL with a host.
    """
    url = value.strip()
    overpass_fallback.parse_overpass_url(url)  # same validation
    return url


def configure(enabled: bool, url: str = DEFAULT_URL) -> None:
    """Postpass settings for later session() calls (--postpass, --postpass-url)."""
    global _config
    _config = PostpassConfig(enabled=enabled, url=url)


def describe() -> str:
    """One line for --dryrun."""
    if not _config.enabled:
        return f"off (opt-in: --postpass or {ENABLE_ENV}=1)"
    return f"on, last fallback after the Overpass endpoints: {overpass_fallback._label(_config.url)} (one request at a time)"


# --- SQL ---


def sql_literal(text: str) -> str:
    """
    text as a PostgreSQL string literal ('...' with quotes doubled).

    Postpass takes SQL text only (no bind parameters). With
    standard_conforming_strings (on by default since PostgreSQL 9.1) a
    backslash has no special meaning in '...', so doubling the quote is a
    complete escape. NUL cannot be in a PostgreSQL string.

    Raises:
        ValueError: text contains NUL.
    """
    if "\x00" in text:
        raise ValueError("NUL in an SQL string")
    return "'" + text.replace("'", "''") + "'"


def _sql_number(value: float) -> str:
    if not math.isfinite(value):
        raise ValueError(f"not a finite coordinate: {value!r}")
    return repr(float(value))


def _spatial_filter(polygon: Polygon | MultiPolygon, alias: str) -> str:
    """'geom && envelope AND ST_Intersects(geom, polygon)': the GiST index first."""
    west, south, east, north = polygon.bounds
    envelope = f"ST_MakeEnvelope({', '.join(_sql_number(v) for v in (west, south, east, north))}, 4326)"
    wkt = sql_literal(shapely.to_wkt(polygon, rounding_precision=_COORD_DECIMALS))
    return f"{alias}.geom && {envelope} AND ST_Intersects({alias}.geom, ST_GeomFromText({wkt}, 4326))"


def _tag_subset(keys: Sequence[str], alias: str) -> str:
    """jsonb object with only these keys of alias.tags (missing keys left out)."""
    pairs = ", ".join(f"{sql_literal(k)}, {alias}.tags->{sql_literal(k)}" for k in keys)
    return f"jsonb_strip_nulls(jsonb_build_object({pairs}))"


def _not_matching(key: str, pattern: str, alias: str) -> str:
    """Overpass ["key"!~"pattern"]: key absent, or value not matching the (case-sensitive) regex."""
    value = f"{alias}.tags->>{sql_literal(key)}"
    return f"({value} IS NULL OR NOT {value} ~ {sql_literal(pattern)})"


def street_way_filter(alias: str) -> str:
    """
    osmnx 2.2 network_type="all" way filter as SQL, from osmnx's own table.

    Overpass: way["highway"]["key"!~"pattern"]... for each excluded pattern.

    Raises:
        PostpassError: the filter has an access clause (osmnx's
            settings.default_access is an Overpass expression).
    """
    patterns = ox_overpass._NETWORK_EXCLUDED_PATTERNS[street_network.NETWORK_TYPE]
    if "access" in patterns:
        raise PostpassError("the network filter has an access clause, which Postpass cannot translate")
    clauses = [f"{alias}.tags ? 'highway'"]
    clauses += [_not_matching(key, pattern, alias) for key, pattern in patterns.items()]
    return " AND ".join(clauses)


def streets_sql(buffered: Polygon | MultiPolygon) -> str:
    """
    SQL for the street ways intersecting the buffered query polygon.

    Columns: id, nodes (planet_osm_ways node ids), tags (highway, oneway,
    junction), ring (true: from postpass_polygon), geom (a line, or the
    area's boundary ring).
    """
    parts = []
    for table, geom, ring in (("postpass_line", "t.geom", "false"), ("postpass_polygon", "ST_Boundary(t.geom)", "true")):
        parts.append(
            f"SELECT t.osm_id AS id, w.nodes AS nodes, {_tag_subset(_STREET_TAG_KEYS, 't')} AS tags, {ring} AS ring, {geom} AS geom "
            f"FROM {table} t JOIN planet_osm_ways w ON w.id = t.osm_id "
            f"WHERE {_spatial_filter(buffered, 't')} AND t.osm_type = 'W' AND {street_way_filter('t')}"
        )
    return " UNION ALL ".join(parts)


def _tag_rule(key: str, value: bool | str | list[str], alias: str) -> str | None:
    """SQL test for one osmnx tag rule (GIN-indexable), or None if it matches nothing."""
    if value is True:
        return f"{alias}.tags ? {sql_literal(key)}"
    if isinstance(value, str):
        value = [value]
    if isinstance(value, list) and value:
        tests = [f"{alias}.tags @> {sql_literal(json.dumps({key: v}, ensure_ascii=False))}::jsonb" for v in value]
        return tests[0] if len(tests) == 1 else "(" + " OR ".join(tests) + ")"
    return None  # False or [] (osmnx's _filter_features keeps nothing for them)


def tag_keys(layers: Sequence[OsmTags]) -> list[str]:
    """Distinct tag keys of all layers, in first-seen order."""
    return list(dict.fromkeys(k for tags in layers for k in tags))


def features_sql(polygon: Polygon | MultiPolygon, layers: Sequence[OsmTags]) -> str:
    """
    One SQL query for the features of every layer in polygon.

    Columns: element (node, way, relation), id, tags (only the layers' keys),
    geom.

    Raises:
        PostpassError: no layer has a rule that can match.
    """
    rules = list(dict.fromkeys(r for tags in layers for k, v in tags.items() if (r := _tag_rule(k, v, "t")) is not None))
    if not rules:
        raise PostpassError("no tag rule to query")
    keys = tag_keys(layers)
    condition = " OR ".join(rules)
    element = "CASE t.osm_type WHEN 'W' THEN 'way' ELSE 'relation' END"
    parts = [
        f"SELECT {kind} AS element, t.osm_id AS id, {_tag_subset(keys, 't')} AS tags, t.geom AS geom "
        f"FROM {table} t WHERE {_spatial_filter(polygon, 't')} AND ({condition})"
        for table, kind in (("postpass_point", "'node'"), ("postpass_line", element), ("postpass_polygon", element))
    ]
    return " UNION ALL ".join(parts)


# --- Client ---


def _default_sleep(seconds: float) -> None:
    time.sleep(seconds)  # looked up per call, so a patched time.sleep applies


@dataclass(slots=True)
class Client:
    """
    Postpass HTTP client of one run: serial requests, backoff, failure stop.

    post and sleep can be replaced (tests).
    """

    url: str
    # A string: dataclass reads the annotations, and requests is a lazy import.
    post: "Callable[..., requests.Response] | None" = None  # noqa: UP037 - see the comment above
    sleep: Callable[[float], None] = _default_sleep
    wall: Callable[[], datetime] = field(default=lambda: datetime.now(UTC))
    failures: int = 0
    _state_lock: threading.Lock = field(default_factory=threading.Lock)

    def _failed(self, reason: str) -> PostpassError:
        with self._state_lock:
            self.failures += 1
            stop = self.failures >= MAX_CONSECUTIVE_FAILURES
        if stop:
            logger.warning("⚠ Postpass failed %d times in a row (%s); not used for the rest of this run", self.failures, reason)
            return PostpassUnavailableError(f"Postpass failed {self.failures} times in a row: {reason}")
        return PostpassError(f"Postpass failed: {reason}")

    def query(self, sql: str) -> list[Mapping[str, object]]:
        """
        Features of a GeoJSON Postpass answer to sql.

        Raises:
            PostpassUnavailableError: Postpass is off for this run.
            PostpassError: this request failed.
        """
        attempt = 0
        while True:
            with self._state_lock:
                if self.failures >= MAX_CONSECUTIVE_FAILURES:
                    raise PostpassUnavailableError("Postpass is off for this run after repeated failures")
            attempt += 1
            post = self.post or requests.post
            with _REQUEST_LOCK:
                start = time.monotonic()
                try:
                    response = post(self.url, data={"data": sql}, headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT_S)
                except requests.RequestException as e:
                    raise self._failed(type(e).__name__) from None
            elapsed = time.monotonic() - start
            label = overpass_fallback._label(self.url)
            logger.debug("Postpass %s: attempt %d, HTTP %d, %.1f kB, %.2f s", label, attempt, response.status_code, len(response.content) / 1000, elapsed)
            if response.status_code in RETRY_STATUSES:
                wait = overpass_fallback.retry_after_seconds(response.headers.get("Retry-After"), self.wall())
                wait = DEFAULT_RETRY_WAIT_S if wait is None else wait
                error = self._failed(f"HTTP {response.status_code}")
                if isinstance(error, PostpassUnavailableError) or wait > MAX_RETRY_WAIT_S:
                    raise error
                logger.debug("Postpass %s: HTTP %d; retrying in %.0f s", label, response.status_code, wait)
                self.sleep(wait)
                continue
            if not response.ok:
                raise self._failed(f"HTTP {response.status_code}: {response.text.strip()[:160]}")
            try:
                body = response.json()
            except ValueError:
                raise self._failed("a body that is not JSON") from None
            features = body.get("features") if isinstance(body, dict) else None
            if not isinstance(features, list) or not all(isinstance(f, dict) for f in features):
                raise self._failed("not a GeoJSON FeatureCollection")
            with self._state_lock:
                self.failures = 0
            return cast("list[Mapping[str, object]]", features)


# --- Streets: Postpass rows -> Overpass elements ---


def _dedupe_consecutive(nodes: list[int]) -> list[int]:
    return [n for i, n in enumerate(nodes) if i == 0 or n != nodes[i - 1]]


def _line_coords(geometry: object, way_id: int) -> list[Coord]:
    """Points of a one-part (Multi)LineString GeoJSON geometry, rounded to OSM precision."""
    if not isinstance(geometry, dict):
        raise PostpassError(f"way {way_id} has no geometry")
    kind, coords = geometry.get("type"), geometry.get("coordinates")
    if kind == "MultiLineString" and isinstance(coords, list) and len(coords) == 1:
        coords = coords[0]
    elif kind != "LineString":
        raise PostpassError(f"way {way_id} geometry is a {kind}, not one line")
    try:
        return [(round(float(p[0]), _COORD_DECIMALS), round(float(p[1]), _COORD_DECIMALS)) for p in cast("list[list[float]]", coords)]
    except (TypeError, ValueError, IndexError) as e:
        raise PostpassError(f"way {way_id} has malformed coordinates") from e


@dataclass(slots=True)
class _Way:
    id: int
    nodes: list[int]
    tags: dict[str, str]
    ring: bool
    coords: list[Coord]


def _parse_way(feature: Mapping[str, object]) -> _Way:
    props = feature.get("properties")
    if not isinstance(props, dict):
        raise PostpassError("a street row has no properties")
    way_id, nodes, tags, ring = props.get("id"), props.get("nodes"), props.get("tags"), props.get("ring")
    if type(way_id) is not int or not isinstance(nodes, list) or not all(type(n) is int for n in nodes) or not nodes:
        raise PostpassError("a street row has a malformed id or node list")
    if not isinstance(tags, dict) or not all(isinstance(v, str) for v in tags.values()):
        raise PostpassError(f"way {way_id} has malformed tags")
    return _Way(way_id, cast("list[int]", nodes), cast("dict[str, str]", tags), ring is True, _line_coords(feature.get("geometry"), way_id))


def _point_ranges(nodes: list[int], points: list[Coord], known: Mapping[int, Coord]) -> tuple[list[int], list[int]] | None:
    """
    (earliest, latest) point index of each node over all valid alignments, or None if there is none.

    osm2pgsql drops a point equal to the one before it, so the points are the
    node locations with consecutive repeats collapsed: node i sits on point
    f(i), f starts at 0, ends at the last point and steps by 0 or 1. A node
    with a known location (an anchor) must sit on a point at that location,
    and a node id that occurs twice must sit on equal points.
    """
    n, m = len(nodes), len(points)
    if m == 0 or m > n:
        return None

    def fits(i: int, j: int) -> bool:
        anchor = known.get(nodes[i])
        return anchor is None or anchor == points[j]

    # finishes[i]: points j such that node i on j can be completed to the last node.
    finishes: list[set[int]] = [set() for _ in range(n)]
    if fits(n - 1, m - 1):
        finishes[n - 1].add(m - 1)
    for i in range(n - 2, -1, -1):
        for j in range(max(0, m - (n - i)), min(i, m - 1) + 1):
            if fits(i, j) and (j in finishes[i + 1] or j + 1 in finishes[i + 1]):
                finishes[i].add(j)
    if 0 not in finishes[0]:
        return None
    earliest, latest = [0], [0]
    for i in range(1, n):
        stay = earliest[-1]
        earliest.append(stay if stay in finishes[i] else stay + 1)
        step = latest[-1] + 1
        latest.append(step if step in finishes[i] else step - 1)
    for order in (earliest, latest):
        seen: dict[int, Coord] = {}
        if any(seen.setdefault(node, points[j]) != points[j] for node, j in zip(nodes, order)):
            return None
    return earliest, latest


def _ring_orders(points: list[Coord]) -> list[list[Coord]]:
    """
    Every start vertex and direction of a closed ring of points, Postpass's own order first.

    ST_Boundary of an area can start the ring at any vertex and in either
    direction, whatever the way's node order.
    """
    if len(points) < 3 or points[0] != points[-1]:
        return [points, points[::-1]]
    open_ring = points[:-1]
    orders = []
    for seq in (open_ring, open_ring[::-1]):
        for k in range(len(seq)):
            turned = seq[k:] + seq[:k]
            orders.append([*turned, turned[0]])
    return orders


def _place(way: _Way, known: dict[int, Coord], chosen: dict[int, Coord]) -> None:
    """
    Locate way's nodes on its points (a ring may start anywhere and run either way).

    Nodes whose location is the same in every valid alignment go to known
    (anchors for later ways); the others go to chosen. Rule for those: the
    earliest alignment, so a run of nodes at one location collapses onto the
    earlier point. The drawn segments are the same either way: only
    zero-length pieces move.

    Raises:
        PostpassError: more points than nodes, or no alignment fits the anchors.
    """
    nodes = _dedupe_consecutive(way.nodes)
    if len(way.coords) > len(nodes):
        raise PostpassError(f"way {way.id}: {len(nodes)} nodes but {len(way.coords)} points")
    candidates = _ring_orders(way.coords) if way.ring else [way.coords]
    fits = [(coords, r) for coords in candidates if (r := _point_ranges(nodes, coords, known)) is not None]
    if not fits:
        raise PostpassError(f"way {way.id}: its points do not match the nodes it shares with other ways")
    if len(way.coords) < len(nodes):
        logger.debug("Postpass way %d: some nodes share a point; aligned by the earliest-point rule", way.id)
    coords, (earliest, _) = fits[0]
    for i, node in enumerate(nodes):
        here = coords[earliest[i]]
        certain = all(c[e[i]] == here and c[late[i]] == here for c, (e, late) in fits)
        (known if certain else chosen).setdefault(node, here)


def overpass_elements(features: Sequence[Mapping[str, object]]) -> OverpassResponse:
    """
    Overpass-style street response from Postpass street rows (streets_sql).

    Nodes sorted by id, then ways sorted by id: the order Overpass gives
    "(way...;>;);out;". Lines whose point count matches their nodes are placed
    first, so their nodes anchor the alignment of other lines and the
    direction of rings (_place).

    Raises:
        PostpassError: malformed rows, or node coordinates that cannot be
            matched.
    """
    ways = [_parse_way(f) for f in features]
    # Exact lines first: their nodes are certain and anchor the rest.
    ways.sort(key=lambda w: (w.ring, len(w.coords) < len(_dedupe_consecutive(w.nodes)), w.id))
    known: dict[int, Coord] = {}
    chosen: dict[int, Coord] = {}
    for way in ways:
        _place(way, known, chosen)
    located = {**chosen, **known}
    by_id = {w.id: w for w in ways}
    elements: list[dict[str, object]] = [{"type": "node", "id": n, "lat": located[n][1], "lon": located[n][0]} for n in sorted(located)]
    elements += [{"type": "way", "id": i, "nodes": by_id[i].nodes, "tags": by_id[i].tags} for i in sorted(by_id)]
    return {"version": 0.6, "generator": "maptoposter from Postpass", "elements": elements}


# --- Features: Postpass rows -> per-layer GeoDataFrames ---


def _row_geometry(element: str, geometry: object) -> BaseGeometry:
    """Shapely geometry of a row, single-part for a way (as osmnx makes a way's LineString or Polygon)."""
    geom: BaseGeometry = shape(cast("dict[str, object]", geometry))
    if element == "way" and geom.geom_type in ("MultiLineString", "MultiPolygon") and shapely.get_num_geometries(geom) == 1:
        return cast("BaseGeometry", shapely.get_geometry(geom, 0))
    return geom


def features_frame(features: Sequence[Mapping[str, object]], keys: Sequence[str]) -> GeoDataFrame:
    """All rows of features_sql as one GeoDataFrame indexed by (element, id), one column per key."""
    records: list[dict[str, object]] = []
    for f in features:
        props = f.get("properties")
        if not isinstance(props, dict) or props.get("element") not in ("node", "way", "relation") or type(props.get("id")) is not int:
            raise PostpassError("a feature row has malformed properties")
        tags = props.get("tags")
        if not isinstance(tags, dict):
            raise PostpassError("a feature row has malformed tags")
        try:
            geometry = _row_geometry(str(props["element"]), f.get("geometry"))
        except (AttributeError, TypeError, ValueError, shapely.errors.GEOSException) as e:
            raise PostpassError("a feature row has a malformed geometry") from e
        records.append({"element": props["element"], "id": props["id"], "geometry": geometry, **{k: tags.get(k) for k in keys}})
    columns = ["element", "id", "geometry", *keys]
    frame = gpd.GeoDataFrame(records or None, columns=columns, geometry="geometry", crs=ox_settings.default_crs)
    return cast("GeoDataFrame", frame.set_index(["element", "id"]).sort_index())


def layer_frame(frame: GeoDataFrame, polygon: Polygon | MultiPolygon, tags: OsmTags) -> GeoDataFrame:
    """
    One layer from the combined rows, by osmnx's own features._filter_features.

    Raises:
        InsufficientResponseError: "No matching features..." (as osmnx).
    """
    if frame.empty:
        raise InsufficientResponseError("No matching features. Check query location, tags, and log.")
    return ox_features._filter_features(frame.copy(), polygon, dict(tags))


# --- Session ---


def _features_polygon(point: tuple[float, float], dist: float) -> Polygon:
    """The polygon of ox.features_from_point(point, tags, dist)."""
    return ox_utils_geo.bbox_to_poly(ox_utils_geo.bbox_from_point(point, dist))


class Session:
    """Postpass state of one run: the client and the combined feature rows of the run's area."""

    def __init__(self, client: Client, point: tuple[float, float], dist: float, layers: Sequence[OsmTags]) -> None:
        self.client = client
        self.point = point
        self.dist = dist
        self.layers = list(layers)
        self._lock = threading.Lock()
        self._frame: GeoDataFrame | None = None

    def street_responses(self, buffered: Polygon | MultiPolygon) -> list[street_network.OverpassResponse]:
        response = overpass_elements(self.client.query(streets_sql(buffered)))
        street_network.check_overpass_responses([response])
        return [response]

    def features(self, point: tuple[float, float], dist: float, tags: OsmTags) -> GeoDataFrame:
        polygon = _features_polygon(point, dist)
        if (point, dist) != (self.point, self.dist) or dict(tags) not in [dict(t) for t in self.layers]:
            keys = tag_keys([tags])
            return layer_frame(features_frame(self.client.query(features_sql(polygon, [tags])), keys), polygon, tags)
        with self._lock:  # one combined query for all layers, made by the first caller
            if self._frame is None:
                self._frame = features_frame(self.client.query(features_sql(polygon, self.layers)), tag_keys(self.layers))
            frame = self._frame
        return layer_frame(frame, polygon, tags)


_active: Session | None = None


def active() -> bool:
    """Whether a Postpass session is running (enabled, inside session())."""
    return _active is not None


@contextmanager
def session(point: tuple[float, float], dist: float, layers: Sequence[OsmTags], client: Client | None = None) -> Generator[Session | None]:
    """
    Make Postpass available to street_responses()/features() while the block runs.

    Yields None (and does nothing) unless Postpass is enabled. Call from the
    main thread before worker threads start.
    """
    global _active
    if not _config.enabled:
        yield None
        return
    _active = Session(client or Client(url=_config.url), point, dist, layers)
    try:
        yield _active
    finally:
        _active = None


def _session() -> Session:
    if _active is None:
        raise PostpassError("Postpass is not enabled")
    return _active


def street_responses(buffered: Polygon | MultiPolygon) -> list[street_network.OverpassResponse]:
    """Overpass-style street network response(s) for the buffered query polygon, from Postpass."""
    return _session().street_responses(buffered)


def features(point: tuple[float, float], dist: float, tags: OsmTags) -> GeoDataFrame:
    """One feature layer from Postpass, like ox.features_from_point(point, tags, dist)."""
    return _session().features(point, dist, tags)
