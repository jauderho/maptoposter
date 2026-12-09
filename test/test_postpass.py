"""Offline tests for postpass: SQL, street parity, layer split, serial lock, backoff, opt-in.

Postpass answers are synthetic GeoJSON FeatureCollections in the shape
Postpass 0.2 builds them (ST_AsGeoJSON(t.*) per row: the geometry, every
other column under "properties").
"""

import itertools
import json
import re
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import osmnx as ox
import pytest
import requests
import shapely
from osmnx import _overpass
from osmnx._errors import InsufficientResponseError
from requests.structures import CaseInsensitiveDict
from shapely.geometry import box
from street_fixture import (
    VENICE_DIST,
    VENICE_POINT,
    install_fake_download,
    load_venice_overpass,
)

from maptoposter import cache as pickle_cache
from maptoposter import config, features, road_classes
from maptoposter import layers as layers_lib
from maptoposter.fetch import osm, postpass
from maptoposter.fetch import overpass as overpass_fallback
from maptoposter.fetch import street_network as sn

WALL = datetime(2026, 11, 29, 12, 0, 0, tzinfo=UTC)
POLY = box(12.30, 45.40, 12.36, 45.46)
type Json = dict[str, Any]


def _collection(features: list[Json]) -> Json:
    return {"postpass_properties": {"generator": "Postpass API 0.2", "timestamp": "2026-11-29T00:00:00Z"}, "type": "FeatureCollection", "features": features}


def _response(status: int, body: object, headers: dict[str, str] | None = None) -> requests.Response:
    r = requests.Response()
    r.status_code = status
    r._content = body if isinstance(body, bytes) else json.dumps(body).encode()
    r.headers = CaseInsensitiveDict(headers or {})
    r.url = postpass.DEFAULT_URL
    return r


@dataclass
class FakePost:
    """requests.post stand-in for the Postpass client."""

    replies: Callable[[str], requests.Response | BaseException]
    calls: list[tuple[str, dict[str, str], dict[str, str]]] = field(default_factory=list)

    def __call__(self, url: str, data: dict[str, str], headers: dict[str, str], timeout: float) -> requests.Response:
        self.calls.append((url, data, headers))
        reply = self.replies(data["data"])
        if isinstance(reply, BaseException):
            raise reply
        return reply


class Sleeps:
    def __init__(self) -> None:
        self.seconds: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.seconds.append(seconds)


def _client(post: FakePost, sleeps: Sleeps | None = None) -> postpass.Client:
    return postpass.Client(url=postpass.DEFAULT_URL, post=post, sleep=sleeps or Sleeps(), wall=lambda: WALL)


@pytest.fixture(autouse=True)
def _postpass_off() -> Iterator[None]:
    postpass.configure(False)
    yield
    postpass.configure(False)


# --- SQL ---

_LITERAL = re.compile(r"'(?:[^']|'')*'")


def _outside_literals(sql: str) -> str:
    """SQL with every string literal removed; a quote left over means broken quoting."""
    return _LITERAL.sub("<literal>", sql)


def test_streets_sql_uses_the_index_first_and_osmnx_all_filter() -> None:
    sql = postpass.streets_sql(POLY)
    parts = sql.split(" UNION ALL ")
    assert len(parts) == 2
    assert "FROM postpass_line t JOIN planet_osm_ways w ON w.id = t.osm_id" in parts[0]
    assert "FROM postpass_polygon t JOIN planet_osm_ways w ON w.id = t.osm_id" in parts[1]
    assert "false AS ring, t.geom AS geom" in parts[0]
    assert "true AS ring, ST_Boundary(t.geom) AS geom" in parts[1]
    for part in parts:
        where = part.split(" WHERE ", 1)[1]
        assert where.startswith("t.geom && ST_MakeEnvelope(12.3, 45.4, 12.36, 45.46, 4326) AND ST_Intersects(t.geom, ST_GeomFromText('POLYGON")
        assert where.endswith(
            "t.osm_type = 'W' AND t.tags ? 'highway' AND (t.tags->>'area' IS NULL OR NOT t.tags->>'area' ~ 'yes') AND "
            "(t.tags->>'highway' IS NULL OR NOT t.tags->>'highway' ~ "
            "'abandoned|construction|no|planned|platform|proposed|raceway|razed|rest_area|services')"
        )
        assert "jsonb_build_object('highway', t.tags->'highway', 'oneway', t.tags->'oneway', 'junction', t.tags->'junction')" in part
    assert not sql.rstrip().endswith(";")
    assert _outside_literals(sql).count("'") == 0


def test_street_filter_comes_from_osmnx(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(_overpass._NETWORK_EXCLUDED_PATTERNS, "all", {"area": "yes", "service": "private"})
    assert postpass.street_way_filter("t").endswith("(t.tags->>'service' IS NULL OR NOT t.tags->>'service' ~ 'private')")
    monkeypatch.setitem(_overpass._NETWORK_EXCLUDED_PATTERNS, "all", {"access": "private"})
    with pytest.raises(postpass.PostpassError, match="access clause"):
        postpass.street_way_filter("t")


def test_features_sql_combines_layers_and_only_returns_their_keys() -> None:
    layers = [layer["tags"] for layer in [*layers_lib.DEFAULT_LAYERS_CONFIG["polygon_layers"], *layers_lib.DEFAULT_LAYERS_CONFIG["line_layers"]]]
    sql = postpass.features_sql(POLY, layers)
    parts = sql.split(" UNION ALL ")
    assert [p.split(" FROM ")[1].split(" ")[0] for p in parts] == ["postpass_point", "postpass_line", "postpass_polygon"]
    for part in parts:
        assert part.split(" WHERE ", 1)[1].startswith("t.geom && ST_MakeEnvelope(")
        assert """t.tags @> '{"natural": "water"}'::jsonb""" in part
        assert """t.tags @> '{"leisure": "park"}'::jsonb""" in part
        assert """t.tags @> '{"railway": "light_rail"}'::jsonb""" in part
        keys = "'natural', t.tags->'natural', 'waterway', t.tags->'waterway', 'landuse', t.tags->'landuse', 'leisure', t.tags->'leisure', 'railway'"
        assert keys in part
    assert sql.count(" OR ") > 10


def test_features_sql_escapes_hostile_layer_tags() -> None:
    hostile: postpass.OsmTags = {"x' OR 1=1 --": True, "name": ["a'b", "c\\'; DROP TABLE planet_osm_ways; --"], "ok": False}
    sql = postpass.features_sql(POLY, [hostile])
    assert "t.tags ? 'x'' OR 1=1 --'" in sql
    assert """t.tags @> '{"name": "a''b"}'::jsonb""" in sql
    stripped = _outside_literals(sql)
    assert stripped.count("'") == 0, "every quote is inside a balanced literal"
    assert "DROP" not in stripped and "1=1" not in stripped
    assert "'ok'" in sql, "the key is still returned"
    assert "t.tags ? 'ok'" not in sql, "False matches nothing, as in osmnx"
    with pytest.raises(ValueError, match="NUL"):
        postpass.features_sql(POLY, [{"bad\x00key": True}])
    with pytest.raises(postpass.PostpassError):
        postpass.features_sql(POLY, [{"ok": False}])


def test_sql_literal() -> None:
    assert postpass.sql_literal("it's") == "'it''s'"
    assert postpass.sql_literal("back\\slash") == "'back\\slash'"


# --- Streets: parity through the builder ---


def _feature(way_id: int, nodes: list[int], tags: dict[str, str], coords: list[tuple[float, float]], ring: bool) -> Json:
    noisy = [[lon + 3e-9, lat - 3e-9] for lon, lat in coords]  # Postpass prints 9 digits
    return {
        "type": "Feature",
        "geometry": {"type": "MultiLineString", "coordinates": [noisy]},
        "properties": {"id": way_id, "nodes": nodes, "tags": tags, "ring": ring},
    }


def _venice_as_postpass() -> tuple[list[Json], int]:
    """Venice's Overpass response as Postpass street rows; closed ways come as turned, reversed rings."""
    data = load_venice_overpass()
    coords = {e["id"]: (e["lon"], e["lat"]) for e in data["elements"] if e["type"] == "node"}
    ways = [e for e in data["elements"] if e["type"] == "way"]
    in_lines = {n for w in ways if w["nodes"][0] != w["nodes"][-1] for n in w["nodes"]}
    rows = []
    rings = 0
    for w in ways:
        tags = {k: w["tags"][k] for k in ("highway", "oneway", "junction") if k in w.get("tags", {})}
        points = [coords[n] for n in w["nodes"]]
        closed = w["nodes"][0] == w["nodes"][-1]
        # Turn and reverse a ring (as ST_Boundary may) only if the nodes it shares
        # with lines leave one start and direction; else Postpass's order is kept.
        orders = postpass._ring_orders(points) if closed else []
        fitting = [o for o in orders if all(o[i] == coords[n] for i, n in enumerate(w["nodes"]) if n in in_lines)]
        turned = len(fitting) == 1 and len(points) > 3
        rings += turned
        if turned:
            points = points[:-1][::-1]
            points = [*points[2:], *points[:2], points[2]]
        rows.append(_feature(w["id"], w["nodes"], tags, points, closed))
    rows.reverse()  # Postpass row order is arbitrary
    return rows, rings


def _arrays(net: sn.StreetNetwork) -> dict[str, Any]:
    return {f: getattr(net, f) for f in sn.StreetNetwork.__slots__}


def test_postpass_rows_give_the_same_street_network_as_overpass() -> None:
    rows, rings = _venice_as_postpass()
    assert rings > 0
    converted = postpass.overpass_elements(rows)
    original = load_venice_overpass()
    want_nodes = [(e["id"], e["lat"], e["lon"]) for e in original["elements"] if e["type"] == "node"]
    got_nodes = [(e["id"], e["lat"], e["lon"]) for e in _elements(converted) if e["type"] == "node"]
    assert got_nodes == want_nodes, "same node ids, coordinates and order"
    want_ways = [(e["id"], e["nodes"]) for e in original["elements"] if e["type"] == "way"]
    got_ways = [(e["id"], e["nodes"]) for e in _elements(converted) if e["type"] == "way"]
    assert got_ways == want_ways

    polygon, buffered = sn.query_polygons(VENICE_POINT, VENICE_DIST)
    want = sn.build_street_network([original], buffered, polygon, road_classes._highway_rank)
    got = sn.build_street_network([converted], buffered, polygon, road_classes._highway_rank)
    for name, value in _arrays(want).items():
        other = _arrays(got)[name]
        assert (np.array_equal(value, other) if isinstance(value, np.ndarray) else value == other), name


def _elements(response: postpass.OverpassResponse) -> list[Json]:
    elements = response["elements"]
    assert isinstance(elements, list)
    return elements


def _small(ring_coords: list[tuple[float, float]], ring_nodes: list[int] | None = None) -> list[Json]:
    line = _feature(10, [1, 2, 2, 3], {"highway": "residential"}, [(12.0, 45.0), (12.001, 45.0), (12.002, 45.0)], False)
    ring = _feature(20, ring_nodes or [3, 4, 5, 3], {"highway": "pedestrian"}, ring_coords, True)
    return [ring, line]


def test_consecutive_duplicate_refs_and_a_reversed_ring_on_a_small_area() -> None:
    # Node 4 is shared with a second line, so it fixes the ring's direction.
    forward = [(12.002, 45.0), (12.003, 45.001), (12.002, 45.002), (12.002, 45.0)]
    spur = _feature(30, [4, 6], {"highway": "footway"}, [(12.003, 45.001), (12.004, 45.001)], False)
    for coords in (forward, forward[::-1]):
        elements = _elements(postpass.overpass_elements([*_small(coords), spur]))
        nodes = {e["id"]: (e["lon"], e["lat"]) for e in elements if e["type"] == "node"}
        assert nodes == {1: (12.0, 45.0), 2: (12.001, 45.0), 3: (12.002, 45.0), 4: (12.003, 45.001), 5: (12.002, 45.002), 6: (12.004, 45.001)}
        assert [e["nodes"] for e in elements if e["type"] == "way"] == [[1, 2, 2, 3], [3, 4, 5, 3], [4, 6]]


def test_ring_starting_at_another_vertex_is_turned_back_by_shared_nodes() -> None:
    """ST_Boundary started this ring at its 3rd vertex and reversed it (seen on live Boston data)."""
    ring_nodes = [3, 4, 5, 7, 3]
    true = [(12.002, 45.0), (12.003, 45.001), (12.002, 45.002), (12.001, 45.001), (12.002, 45.0)]
    given = [true[2], true[1], true[0], true[3], true[2]]
    spur4 = _feature(30, [4, 6], {"highway": "footway"}, [true[1], (12.004, 45.001)], False)
    spur7 = _feature(40, [7, 8], {"highway": "footway"}, [true[3], (12.0, 45.001)], False)
    rows = [*_small(given, ring_nodes), spur4, spur7]
    nodes = {e["id"]: (e["lon"], e["lat"]) for e in _elements(postpass.overpass_elements(rows)) if e["type"] == "node"}
    assert [nodes[n] for n in ring_nodes] == true


BOSTON_ROWS = Path(__file__).resolve().parent / "fixtures" / "boston" / "postpass_street_rows.json"


def _boston_rows() -> list[Json]:
    """Live Postpass street rows from Boston: the rows two fixes were found on, plus their neighbours."""
    rows: list[Json] = json.loads(BOSTON_ROWS.read_text(encoding="utf-8"))["rows"]
    return rows


def test_live_boston_ring_that_starts_at_another_vertex() -> None:
    """Way 236594782 (highway=corridor): ST_Boundary starts its ring 8 vertices on."""
    rows = _boston_rows()
    ring = next(r for r in rows if r["properties"]["id"] == 236594782)
    assert ring["properties"]["ring"] is True
    nodes = ring["properties"]["nodes"]
    points = postpass._line_coords(ring["geometry"], 236594782)
    assert len(nodes) == len(points) == 19
    located = {e["id"]: (e["lon"], e["lat"]) for e in _elements(postpass.overpass_elements(rows)) if e["type"] == "node"}
    open_points = points[:-1]
    assert [located[n] for n in nodes[:-1]] == [open_points[(i - 8) % 18] for i in range(18)]
    assert located[3468879345] == (-71.0625984, 42.3565122), "as the neighbouring way 854094253 places it"


def test_live_boston_way_with_three_nodes_on_two_points() -> None:
    """Way 1007851123 (highway=steps): 3 nodes, 2 points; the middle node is not shared."""
    located = {e["id"]: (e["lon"], e["lat"]) for e in _elements(postpass.overpass_elements(_boston_rows())) if e["type"] == "node"}
    first, second = (-71.0603485, 42.3555392), (-71.0603318, 42.3555296)
    assert located[9297888023] == first, "anchored by way 778348819"
    assert located[9297888024] == second
    # The rule puts the open middle node on the earlier point. Overpass has it on the later
    # one (with 9297888024); the drawn steps are the same (only a zero-length piece moves).
    assert located[14421856301] == first


def test_ring_orders_cover_every_start_and_direction() -> None:
    a, b, c = (0.0, 0.0), (1.0, 0.0), (1.0, 1.0)
    orders = postpass._ring_orders([a, b, c, a])
    assert orders[0] == [a, b, c, a], "Postpass's own order first"
    assert len(orders) == 6
    assert [b, c, a, b] in orders and [a, c, b, a] in orders


def test_ring_attached_only_at_its_start_keeps_postpass_order_with_the_same_segments() -> None:
    """Neither direction is fixed by shared nodes; the drawn segments are the same either way."""
    forward = [(12.002, 45.0), (12.003, 45.001), (12.002, 45.002), (12.002, 45.0)]
    elements = _elements(postpass.overpass_elements(_small(forward[::-1])))
    nodes = {e["id"]: (e["lon"], e["lat"]) for e in elements if e["type"] == "node"}
    segments = {frozenset((nodes[a], nodes[b])) for a, b in ((3, 4), (4, 5), (5, 3))}
    assert segments == {frozenset((forward[i], forward[i + 1])) for i in range(3)}


P0, P1, P2, Q = (12.0, 45.0), (12.001, 45.0), (12.002, 45.0), (12.001, 45.001)


def _line(way_id: int, nodes: list[int], coords: list[tuple[float, float]]) -> Json:
    return _feature(way_id, nodes, {"highway": "residential"}, coords, False)


def _located(rows: list[Json]) -> dict[int, tuple[float, float]]:
    return {e["id"]: (e["lon"], e["lat"]) for e in _elements(postpass.overpass_elements(rows)) if e["type"] == "node"}


def _segments(points: list[tuple[float, float]]) -> set[frozenset[tuple[float, float]]]:
    return {frozenset(pair) for pair in itertools.pairwise(points) if pair[0] != pair[1]}


def test_coincident_unshared_nodes_collapse_onto_the_earlier_point(caplog: pytest.LogCaptureFixture) -> None:
    # True locations: 1 at P0, 2 and 3 at P1, 4 at P2; osm2pgsql keeps 3 points.
    with caplog.at_level("DEBUG", logger=postpass.logger.name):
        located = _located([_line(10, [1, 2, 3, 4], [P0, P1, P2])])
    assert located == {1: P0, 2: P0, 3: P1, 4: P2}, "the documented rule"
    assert _segments([located[n] for n in (1, 2, 3, 4)]) == _segments([P0, P1, P1, P2]), "same drawn segments"
    assert [r.getMessage() for r in caplog.records] == ["Postpass way 10: some nodes share a point; aligned by the earliest-point rule"]


def test_coincident_nodes_shared_before_are_anchored() -> None:
    located = _located([_line(10, [1, 2, 3, 4], [P0, P1, P2]), _line(20, [2, 9], [P1, Q])])
    assert located == {1: P0, 2: P1, 3: P1, 4: P2, 9: Q}


def test_coincident_nodes_shared_after_are_anchored() -> None:
    located = _located([_line(10, [1, 2, 3, 4], [P0, P1, P2]), _line(20, [3, 9], [P1, Q])])
    assert located[3] == P1 and located[4] == P2
    assert located[2] == P0, "2 may sit with 1 or with 3: the rule takes the earlier point"


def test_three_coincident_nodes_in_a_row() -> None:
    assert _located([_line(10, [1, 2, 3, 4, 5], [P0, P1, P2])]) == {1: P0, 2: P0, 3: P0, 4: P1, 5: P2}
    anchored = _located([_line(10, [1, 2, 3, 4, 5], [P0, P1, P2]), _line(20, [2, 8], [P1, Q]), _line(30, [4, 9], [P1, (12.001, 44.999)])])
    assert [anchored[n] for n in (1, 2, 3, 4, 5)] == [P0, P1, P1, P1, P2]


def test_way_of_two_nodes_at_one_location() -> None:
    assert _located([_line(10, [1, 2], [P1])]) == {1: P1, 2: P1}


def test_a_node_known_elsewhere_must_fit_one_of_the_points() -> None:
    with pytest.raises(postpass.PostpassError, match="do not match"):
        postpass.overpass_elements([_line(10, [1, 2, 3, 4], [P0, P1, P2]), _line(20, [2, 9], [Q, (12.0, 46.0)])])
    with pytest.raises(postpass.PostpassError, match="do not match"):
        postpass.overpass_elements([_line(10, [1, 2, 1], [P0, P1])]), "node 1 twice, on two different points"


def test_builder_output_matches_overpass_with_coincident_nodes() -> None:
    lon0, lat0, d = 12.0, 45.0, 0.0004
    coords = {
        1: (lon0 - 2 * d, lat0), 2: (lon0 - d, lat0), 3: (lon0 - d, lat0), 4: (lon0, lat0), 5: (lon0 + d, lat0),
        6: (lon0 - d, lat0 + d), 7: (lon0 - d, lat0 + 2 * d),
        8: (lon0 + d, lat0 - d), 9: (lon0 + d, lat0 - d), 10: (lon0 + 2 * d, lat0 - d),
    }  # 2 and 3 coincide, 8 and 9 coincide
    # Other ways start at the earlier node of each coincident pair, so the alignment is certain.
    ways = {100: [1, 2, 3, 4, 5], 200: [2, 6, 7], 300: [5, 8, 9], 400: [8, 10]}
    tags = {"highway": "residential"}
    overpass: Json = {
        "elements": [{"type": "node", "id": n, "lat": coords[n][1], "lon": coords[n][0]} for n in sorted(coords)]
        + [{"type": "way", "id": w, "nodes": nodes, "tags": tags} for w, nodes in sorted(ways.items())]
    }
    rows = []
    for w, nodes in ways.items():
        points = [coords[n] for n in nodes]
        rows.append(_feature(w, nodes, tags, [p for i, p in enumerate(points) if i == 0 or p != points[i - 1]], False))
    converted = postpass.overpass_elements(rows)
    assert _elements(converted) == overpass["elements"]
    polygon, buffered = sn.query_polygons((lat0, lon0), 100.0)
    want = sn.build_street_network([overpass], buffered, polygon, road_classes._highway_rank)
    got = sn.build_street_network([converted], buffered, polygon, road_classes._highway_rank)
    assert want.n_edges > 0
    for name, value in _arrays(want).items():
        other = _arrays(got)[name]
        assert (np.array_equal(value, other) if isinstance(value, np.ndarray) else value == other), name


def test_unmatchable_rows_are_errors() -> None:
    with pytest.raises(postpass.PostpassError, match="2 nodes but 3 points"):
        postpass.overpass_elements([_line(10, [1, 2], [P0, P1, P2])])
    with pytest.raises(postpass.PostpassError, match="do not match"):
        postpass.overpass_elements(_small([(12.9, 45.0), (12.003, 45.001), (12.002, 45.002), (12.9, 45.0)]))
    with pytest.raises(postpass.PostpassError, match="malformed"):
        postpass.overpass_elements([{"properties": {"id": "1", "nodes": [1], "tags": {}}, "geometry": None}])


# --- Feature layers ---


def _row(element: str, osm_id: int, tags: dict[str, str], geometry: Json) -> Json:
    return {"type": "Feature", "geometry": geometry, "properties": {"element": element, "id": osm_id, "tags": tags}}


def _ring(x: float, y: float, d: float = 0.001) -> list[list[float]]:
    return [[x, y], [x + d, y], [x + d, y + d], [x, y + d], [x, y]]


def test_layer_split_matches_osmnx_filtering() -> None:
    rows = [
        _row("way", 1, {"leisure": "park"}, {"type": "MultiPolygon", "coordinates": [[_ring(12.31, 45.41)]]}),
        _row("relation", 2, {"natural": "water"}, {"type": "MultiPolygon", "coordinates": [[_ring(12.32, 45.42)], [_ring(12.33, 45.42)]]}),
        _row("way", 3, {"railway": "rail"}, {"type": "MultiLineString", "coordinates": [[[12.31, 45.43], [12.35, 45.43]]]}),
        _row("node", 4, {"leisure": "park"}, {"type": "Point", "coordinates": [12.34, 45.44]}),
        _row("way", 5, {"leisure": "park", "landuse": "grass"}, {"type": "MultiPolygon", "coordinates": [[_ring(12.35, 45.45)]]}),
        _row("way", 6, {"leisure": "park"}, {"type": "MultiPolygon", "coordinates": [[_ring(13.0, 46.0)]]}),  # outside
    ]
    layers: list[postpass.OsmTags] = [
        {"leisure": "park", "landuse": "grass"},
        {"natural": ["water", "bay"], "waterway": "riverbank"},
        {"railway": ["rail", "tram"]},
        {"landuse": ["farmland"]},
    ]
    frame = postpass.features_frame(rows, postpass.tag_keys(layers))
    parks = postpass.layer_frame(frame, POLY, layers[0])
    assert list(parks.index) == [("node", 4), ("way", 1), ("way", 5)]
    assert parks.loc[("way", 1)].geometry.geom_type == "Polygon", "a way is single-part, as osmnx makes it"
    assert set(parks.columns) == {"geometry", "leisure", "landuse"}
    assert parks.crs == "EPSG:4326"
    water = postpass.layer_frame(frame, POLY, layers[1])
    assert list(water.index) == [("relation", 2)]
    assert water.geometry.iloc[0].geom_type == "MultiPolygon"
    assert set(water.columns) == {"geometry", "natural"}, "all-null columns dropped, as osmnx"
    rail = postpass.layer_frame(frame, POLY, layers[2])
    assert list(rail.index) == [("way", 3)] and rail.geometry.iloc[0].geom_type == "LineString"
    with pytest.raises(InsufficientResponseError, match="No matching features"):
        postpass.layer_frame(frame, POLY, layers[3])
    empty = postpass.features_frame([], ["leisure"])
    with pytest.raises(InsufficientResponseError, match="No matching features"):
        postpass.layer_frame(empty, POLY, {"leisure": "park"})


def test_session_makes_one_combined_query_for_all_layers() -> None:
    rows = [_row("way", 1, {"leisure": "park"}, {"type": "MultiPolygon", "coordinates": [[_ring(12.3345, 45.4372, 0.0005)]]})]
    post = FakePost(lambda _sql: _response(200, _collection(rows)))
    layers = [{"leisure": "park"}, {"natural": "water"}]
    session = postpass.Session(_client(post), VENICE_POINT, 500.0, layers)
    assert list(session.features(VENICE_POINT, 500.0, {"leisure": "park"}).index) == [("way", 1)]
    with pytest.raises(InsufficientResponseError):
        session.features(VENICE_POINT, 500.0, {"natural": "water"})
    assert len(post.calls) == 1
    sql = post.calls[0][1]["data"]
    assert "leisure" in sql and "natural" in sql
    with pytest.raises(InsufficientResponseError):
        session.features(VENICE_POINT, 500.0, {"amenity": "bench"})  # not a session layer: its own query
    assert len(post.calls) == 2 and "amenity" in post.calls[1][1]["data"] and "leisure" not in post.calls[1][1]["data"]


# --- Client: serial lock, backoff, failure stop ---


def test_requests_are_serial_across_threads_and_clients() -> None:
    inside = 0
    peak = 0
    lock = threading.Lock()

    def reply(_sql: str) -> requests.Response:
        nonlocal inside, peak
        with lock:
            inside += 1
            peak = max(peak, inside)
        time.sleep(0.01)
        with lock:
            inside -= 1
        return _response(200, _collection([]))

    clients = [_client(FakePost(reply)) for _ in range(3)]
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=6) as pool:
        for f in [pool.submit(clients[i % 3].query, "SELECT 1") for i in range(18)]:
            assert f.result() == []
    assert peak == 1


def test_post_sends_the_sql_and_its_own_user_agent() -> None:
    post = FakePost(lambda _sql: _response(200, _collection([])))
    _client(post).query("SELECT 1")
    url, data, headers = post.calls[0]
    assert url == postpass.DEFAULT_URL
    assert data == {"data": "SELECT 1"}
    assert headers["User-Agent"] == postpass.USER_AGENT
    assert headers["User-Agent"].startswith("maptoposter (+https://github.com/originalankur/maptoposter)")


def test_retry_after_on_429_and_503() -> None:
    replies = iter([_response(429, b"", {"Retry-After": "5"}), _response(503, b""), _response(200, _collection([]))])
    sleeps = Sleeps()
    client = _client(FakePost(lambda _sql: next(replies)), sleeps)
    assert client.query("SELECT 1") == []
    assert sleeps.seconds == [5.0, postpass.DEFAULT_RETRY_WAIT_S]
    assert client.failures == 0, "a success resets the failure count"


def test_three_failures_in_a_row_stop_postpass_for_the_run() -> None:
    sleeps = Sleeps()
    post = FakePost(lambda _sql: _response(503, b"busy"))
    client = _client(post, sleeps)
    with pytest.raises(postpass.PostpassUnavailableError):
        client.query("SELECT 1")
    assert len(post.calls) == 3
    assert sleeps.seconds == [60.0, 60.0]
    with pytest.raises(postpass.PostpassUnavailableError):
        client.query("SELECT 2")
    assert len(post.calls) == 3, "no request once stopped"


def test_failures_of_other_kinds_count_and_are_not_retried() -> None:
    sleeps = Sleeps()
    replies: Iterator[requests.Response | BaseException] = iter(
        [requests.ConnectionError("x"), _response(400, b"syntax error at or near"), _response(200, b"<html>")]
    )
    post = FakePost(lambda _sql: next(replies))
    client = _client(post, sleeps)
    with pytest.raises(postpass.PostpassError, match="ConnectionError"):
        client.query("a")
    with pytest.raises(postpass.PostpassError, match="HTTP 400: syntax error"):
        client.query("b")
    with pytest.raises(postpass.PostpassUnavailableError, match="not JSON"):
        client.query("c")
    assert sleeps.seconds == []


def test_long_retry_after_is_a_failure_not_a_wait() -> None:
    sleeps = Sleeps()
    post = FakePost(lambda _sql: _response(429, b"", {"Retry-After": "3600"}))
    client = _client(post, sleeps)
    with pytest.raises(postpass.PostpassError):
        client.query("SELECT 1")
    assert len(post.calls) == 1 and sleeps.seconds == [] and client.failures == 1


# --- Opt-in and integration ---


def test_off_by_default() -> None:
    with postpass.session(VENICE_POINT, 500.0, []) as session:
        assert session is None
        assert not postpass.active()
    assert postpass.describe() == "off (opt-in: --postpass or MAPTOPOSTER_POSTPASS=1)"
    assert not postpass.env_enabled({})
    assert not postpass.env_enabled({"MAPTOPOSTER_POSTPASS": "0"})
    for value in ("1", "true", "YES", " on "):
        assert postpass.env_enabled({"MAPTOPOSTER_POSTPASS": value})


def test_fetch_features_falls_back_to_postpass_and_caches_like_overpass(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(time, "sleep", lambda _s: None)

    def overpass_down(*_a: object, **_k: object) -> gpd.GeoDataFrame:
        raise overpass_fallback.OverpassUnavailableError("all Overpass endpoints failed")

    monkeypatch.setattr(ox, "features_from_point", overpass_down)
    rows = [_row("way", 1, {"leisure": "park"}, {"type": "MultiPolygon", "coordinates": [[_ring(12.3345, 45.4372, 0.0005)]]})]
    post = FakePost(lambda _sql: _response(200, _collection(rows)))
    tags: layers_lib.OsmTags = {"leisure": "park"}

    assert osm.fetch_features(VENICE_POINT, 500.0, tags, "parks") is None, "Postpass off: a failure, as before"
    postpass.configure(True)
    with postpass.session(VENICE_POINT, 500.0, [tags], client=_client(post)):
        layer = osm.fetch_features(VENICE_POINT, 500.0, tags, "parks")
    assert layer is not None and shapely.get_type_id(layer.geometries).tolist() == [shapely.GeometryType.POLYGON]
    cached = features.load_features(pickle_cache._features_key(VENICE_POINT, 500.0, tags, "parks"))
    assert cached is not None and shapely.equals_identical(cached.geometries, layer.geometries).all()


def test_no_matching_features_never_goes_to_postpass(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(time, "sleep", lambda _s: None)

    def empty(*_a: object, **_k: object) -> gpd.GeoDataFrame:
        raise InsufficientResponseError("No matching features. Check query location, tags, and log.")

    monkeypatch.setattr(ox, "features_from_point", empty)
    post = FakePost(lambda _sql: _response(200, _collection([])))
    postpass.configure(True)
    with postpass.session(VENICE_POINT, 500.0, [{"leisure": "park"}], client=_client(post)):
        layer = osm.fetch_features(VENICE_POINT, 500.0, {"leisure": "park"}, "parks")
    assert layer is not None and len(layer.geometries) == 0
    assert post.calls == []


def test_street_network_falls_back_to_postpass(monkeypatch: pytest.MonkeyPatch) -> None:
    def overpass_down(polygon: object, network_type: str, custom_filter: object) -> Iterator[Json]:
        raise overpass_fallback.OverpassUnavailableError("all Overpass endpoints failed")

    monkeypatch.setattr(_overpass, "_download_overpass_network", overpass_down)
    rows, _ = _venice_as_postpass()
    post = FakePost(lambda _sql: _response(200, _collection(rows)))
    postpass.configure(True)
    with postpass.session(VENICE_POINT, VENICE_DIST, [], client=_client(post)):
        got = osm._build_streets(VENICE_POINT, VENICE_DIST)
    install_fake_download(monkeypatch)
    want = osm._build_streets(VENICE_POINT, VENICE_DIST)
    assert got is not None and want is not None
    assert np.array_equal(got.node_ids, want.node_ids) and np.array_equal(got.edge_coords, want.edge_coords)
    assert len(post.calls) == 1 and "planet_osm_ways" in post.calls[0][1]["data"]
