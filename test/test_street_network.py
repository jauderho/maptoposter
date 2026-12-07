"""Tests for street_network: osmnx parity and robustness, all offline.

Parity tests run osmnx 2.2.0 (ox.graph_from_point with the Overpass download
replaced by the same JSON) and the builder on the same responses, then require
the same edges in the same draw order, bit-identical projected coordinates and
the same CRS. Highway values must be equal, except on merged edges where osmnx
gives a list (list(set(...)), order depends on PYTHONHASHSEED): there the
builder must give the list value of the best road class, ties by value.
"""

import copy
import gzip
import importlib.metadata
import json
import os
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest import mock

import networkx as nx
import numpy as np
import osmnx as ox
import pytest
from osmnx import _overpass
from osmnx._errors import InsufficientResponseError
from street_fixture import VENICE_DIST, VENICE_POINT, load_venice_overpass

from maptoposter import prepare, road_classes
from maptoposter.fetch import street_network as sn

type Json = dict[str, Any]

POINT = (45.0, 12.0)
DIST = 100.0
BBOX = ox.utils_geo.bbox_from_point(POINT, DIST)  # (left, bottom, right, top)


# --- synthetic Overpass JSON ---


def node(node_id: int, lon: float, lat: float) -> Json:
    return {"type": "node", "id": node_id, "lat": lat, "lon": lon}


def way(way_id: int, nodes: list[int], **tags: str) -> Json:
    element: Json = {"type": "way", "id": way_id, "nodes": nodes}
    if tags:
        element["tags"] = tags
    return element


def response(*elements: Json) -> Json:
    return {"version": 0.6, "generator": "test", "elements": list(elements)}


def grid_node(node_id: int, i: float, j: float) -> Json:
    """A node at grid position (i, j) inside the bbox (0 <= i, j <= 10)."""
    left, bottom, right, top = BBOX
    return node(node_id, left + (right - left) * (0.05 + 0.09 * i), bottom + (top - bottom) * (0.05 + 0.09 * j))


# --- running osmnx and the builder ---


def run_osmnx(responses: list[Json], point: tuple[float, float] = POINT, dist: float = DIST) -> nx.MultiDiGraph:
    """osmnx on a private deep copy (osmnx mutates the dicts)."""
    copies = copy.deepcopy(responses)
    with mock.patch.object(_overpass, "_download_overpass_network", lambda *_a, **_k: iter(copies)):
        graph: nx.MultiDiGraph = ox.graph_from_point(point, dist=dist, dist_type="bbox", network_type="all", truncate_by_edge=True)
    return graph


def run_builder(responses: list[Json], point: tuple[float, float] = POINT, dist: float = DIST) -> sn.StreetNetwork:
    polygon, buffered = sn.query_polygons(point, dist)
    before = copy.deepcopy(responses)
    net = sn.build_street_network(responses, buffered, polygon, road_classes._highway_rank)
    assert responses == before, "the builder must not modify the responses"
    return net


def expected_highway(osmnx_value: object) -> object:
    """The builder's value for an osmnx edge highway (list = merged mixed values)."""
    if isinstance(osmnx_value, list):
        values: list[str] = osmnx_value
        return min(values, key=lambda h: (road_classes._highway_rank(h), h))
    return osmnx_value


def assert_parity(g: nx.MultiDiGraph, net: sn.StreetNetwork) -> int:
    """Exact parity of the builder with osmnx; returns the number of mixed-value edges."""
    edges = list(g.edges(keys=True, data=True))
    rank: dict[int, int] = {}
    for u, v, _k, _d in edges:
        rank.setdefault(u, len(rank))
        rank.setdefault(v, len(rank))
    edges.sort(key=lambda e: rank[e[0]])

    ids = net.node_ids.tolist()
    assert ids == list(g.nodes), "node order"
    got_uv = list(zip(net.node_ids[net.edge_u].tolist(), net.node_ids[net.edge_v].tolist()))
    assert got_uv == [(u, v) for u, v, _k, _d in edges], "edge order"

    got_hw = net.edge_highways()
    mixed = 0
    for (u, v, _k, d), h in zip(edges, got_hw):
        mixed += isinstance(d.get("highway"), list)
        assert h == expected_highway(d.get("highway")), (u, v, d.get("highway"), h)

    if len(g.edges) == 0:
        assert net.n_edges == 0
        return 0
    seg_ox, cls_ox, crs_ox = prepare._project_road_segments(g)
    coords_ox, offsets_ox, codes_ox = prepare._flat_roads(seg_ox, cls_ox)
    coords, offsets, codes, crs = prepare._project_street_network(net)
    assert crs == crs_ox
    assert coords.dtype == coords_ox.dtype and coords.flags.c_contiguous
    assert np.array_equal(coords.view(np.uint64), coords_ox.view(np.uint64))  # bit for bit
    assert offsets.dtype == offsets_ox.dtype and np.array_equal(offsets, offsets_ox)
    assert codes.dtype == codes_ox.dtype and len(codes) == len(codes_ox)
    for (_u, _v, _k, d), c, c_ox in zip(edges, codes, codes_ox):
        if not isinstance(d.get("highway"), list):
            assert c == c_ox
    return mixed


def check_parity(responses: list[Json], point: tuple[float, float] = POINT, dist: float = DIST) -> sn.StreetNetwork:
    net = run_builder(responses, point, dist)
    assert_parity(run_osmnx(responses, point, dist), net)
    return net


# --- small hand-made networks ---


def street_grid() -> list[Json]:
    """A 3x3 two-way grid plus a few one-way and dangling pieces."""
    els = [grid_node(10 * i + j + 1, 3 * i + 1, 3 * j + 1) for i in range(3) for j in range(3)]
    els += [
        way(100, [1, 2, 3], highway="residential"),
        way(101, [4, 5, 6], highway="primary"),
        way(102, [7, 8, 9], highway="secondary", oneway="yes"),
        way(103, [1, 4, 7], highway="tertiary"),
        way(104, [2, 5, 8], highway="residential", oneway="-1"),
        way(105, [3, 6, 9], highway="service"),
    ]
    for i, n in enumerate(els[:9]):
        n["id"] = [1, 2, 3, 4, 5, 6, 7, 8, 9][i]
    return [response(*els)]


def test_grid_parity() -> None:
    check_parity(street_grid())


def test_empty_response_raises() -> None:
    with pytest.raises(InsufficientResponseError):
        run_osmnx([response()])
    with pytest.raises(sn.StreetNetworkError, match="No data elements"):
        run_builder([response()])


def test_way_referencing_missing_node_raises() -> None:
    responses = [response(grid_node(1, 1, 1), grid_node(2, 2, 2), way(10, [1, 2, 99], highway="residential"))]
    with pytest.raises(ValueError, match="Some edges missing nodes"):
        run_osmnx(responses)
    with pytest.raises(sn.StreetNetworkError, match="way 10 references node 99"):
        run_builder(responses)


def test_duplicate_elements_across_chunks_use_dict_update_semantics() -> None:
    """Chunks merge as osmnx's nodes.update/paths.update: first position, last value."""
    first = response(
        grid_node(1, 1, 1), grid_node(2, 4, 1), grid_node(3, 7, 1), grid_node(4, 7, 4),
        way(10, [1, 2, 3], highway="residential"),
        way(11, [3, 4], highway="residential"),
    )
    second = response(
        grid_node(5, 4, 4), grid_node(2, 4, 2),  # node 2 moves; keeps its first position
        grid_node(3, 7, 1),
        way(11, [3, 4, 5], highway="primary"),  # way 11 replaced
        way(12, [5, 2], highway="tertiary", oneway="yes"),
    )
    net = check_parity([first, second])
    ids = net.node_ids.tolist()
    moved = grid_node(2, 4, 2)
    assert 2 in ids, "node 2 joins ways 10 and 12, so simplification keeps it"
    assert (net.lon[ids.index(2)], net.lat[ids.index(2)]) == (moved["lon"], moved["lat"])
    assert ids.index(2) < ids.index(5), "node 2 keeps its first-chunk position"
    assert "primary" in net.edge_highways(), "way 11 has the second chunk's tags"


@pytest.mark.parametrize(
    "tags",
    [
        {"oneway": "yes"}, {"oneway": "true"}, {"oneway": "1"}, {"oneway": "-1"}, {"oneway": "reverse"},
        {"oneway": "reversible"}, {"oneway": "no"}, {"oneway": "false"}, {"oneway": "T"}, {"oneway": "F"},
        {"oneway": "-1;yes"}, {"junction": "roundabout"}, {"junction": "circular"},
        {"junction": "roundabout", "oneway": "-1"}, {},
    ],
    ids=lambda t: "-".join(f"{k}={v}" for k, v in t.items()) or "none",
)
def test_oneway_variants(tags: dict[str, str]) -> None:
    els = [grid_node(i, i, 1 + (i % 2)) for i in range(1, 8)]
    els += [way(10, [1, 2, 3, 4], highway="residential", **tags), way(11, [4, 5, 6], highway="primary"), way(12, [6, 1], highway="primary"),
            way(13, [3, 7], highway="service")]  # a branch, so the loop has an endpoint
    net = check_parity([response(*els)])
    assert net.n_edges > 0


def test_bidirectional_settings_make_builder_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    assert sn.builder_unavailable_reason() is None
    bidirectional = ox.settings.bidirectional_network_types
    monkeypatch.setattr(ox.settings, "bidirectional_network_types", ["walk", "all"])
    assert "bidirectional" in (sn.builder_unavailable_reason() or "")
    # Not monkeypatch.undo(): that would also undo conftest's _open_version_gate.
    monkeypatch.setattr(ox.settings, "bidirectional_network_types", bidirectional)
    monkeypatch.setattr(ox.settings, "all_oneway", True)
    assert "all-oneway" in (sn.builder_unavailable_reason() or "")


def test_self_loop_and_closed_ways() -> None:
    """A closed way on a road (becomes a self-loop), a closed way on its own (a ring: removed)."""
    els = [grid_node(i, i, 1) for i in range(1, 5)]
    els += [grid_node(10 + i, 2 + (i % 2), 3 + (i // 2)) for i in range(4)]  # loop through 2
    els += [grid_node(20 + i, 6 + (i % 2), 7 + (i // 2)) for i in range(4)]  # free ring
    els += [
        way(1, [1, 2, 3, 4], highway="primary"),
        way(2, [2, 10, 11, 13, 12, 2], highway="residential"),
        way(3, [20, 21, 23, 22, 20], highway="service"),
    ]
    net = check_parity([response(*els)])
    assert not ({20, 21, 22, 23} & set(net.node_ids.tolist()))
    assert (net.edge_u == net.edge_v).any(), "the loop through node 2 is a self-loop edge"


def test_isolated_components_keep_largest_and_ties_go_to_first() -> None:
    els = [grid_node(i, i % 10, i // 10) for i in range(1, 30)]
    els += [
        way(1, [5, 6, 7], highway="residential"),    # size 3, appears first in node order
        way(2, [21, 22, 23], highway="primary"),     # size 3 too: tie
        way(3, [11, 12], highway="secondary"),
    ]
    net = check_parity([response(*els)])
    assert set(net.node_ids.tolist()) == {5, 7}  # the first tie, simplified to its endpoints


def test_largest_component_below_half_uses_networkx_set_order() -> None:
    """When the largest component holds < half the nodes, networkx orders the
    subgraph's nodes by a set's iteration order, not by node order."""
    big = [2**40 + 3, 17, 2**33 + 5, 9, 2**36 + 1, 4097, 65]
    els = [grid_node(nid, 1 + (k % 4) * 2, 1 + (k // 4) * 2) for k, nid in enumerate(big)]
    els += [way(1, big[:4], highway="residential"), way(2, [big[1], big[4], big[5]], highway="primary"),
            way(3, [big[5], big[6], big[3]], highway="tertiary", oneway="yes")]
    small_ids = list(range(1000, 1020))
    els += [grid_node(nid, 9 - (k % 3), 9 - (k // 3) * 0.4) for k, nid in enumerate(small_ids)]
    els += [way(10 + k, [small_ids[2 * k], small_ids[2 * k + 1]], highway="service") for k in range(10)]
    net = check_parity([response(*els)])
    kept = net.node_ids.tolist()
    assert len(kept) > 1
    # The case must really reorder: the builder's node order is not input order.
    assert kept != [n for n in big if n in set(kept)]


def test_nodes_exactly_on_the_boundary_count_as_inside() -> None:
    left, bottom, right, top = BBOX
    els = [
        node(1, left, (bottom + top) / 2), node(2, (left + right) / 2, (bottom + top) / 2), node(3, right, top),
        node(4, (left + right) / 2, top), node(5, left - (right - left), (bottom + top) / 2),
        node(6, left - 2 * (right - left), (bottom + top) / 2),
    ]
    els += [way(1, [1, 2, 3], highway="residential"), way(2, [2, 4], highway="service"), way(3, [1, 5, 6], highway="track")]
    check_parity([response(*els)])
    # The predicate itself: on the boundary is inside, a hair outside is not.
    polygon = sn.query_polygons(POINT, DIST)[0]
    x = np.array([left, right, (left + right) / 2, np.nextafter(left, -np.inf), np.nextafter(top, np.inf)])
    y = np.array([(bottom + top) / 2, top, bottom, (bottom + top) / 2, top])
    assert sn._points_in_polygon(x, y, polygon).tolist() == [True, True, True, False, False]


def test_zero_length_segments_single_node_ways_and_duplicate_refs() -> None:
    els = [grid_node(i, i, 2) for i in range(1, 6)] + [grid_node(6, 5, 2)]  # 6 sits on 5
    els += [
        way(1, [1, 2, 2, 3, 3, 3, 4], highway="residential"),  # consecutive duplicate refs dropped
        way(2, [4, 5, 6], highway="residential"),               # 5 -> 6 has zero length
        way(3, [2], highway="service"),                          # single node: no edge
        way(4, [], highway="service"),                           # no nodes at all
    ]
    net = check_parity([response(*els)])
    assert net.n_edges > 0


def test_highway_missing_and_mixed_values() -> None:
    els = [grid_node(i, i, 3) for i in range(1, 8)] + [grid_node(8, 3, 6), grid_node(9, 5, 6)]
    els += [
        way(1, [1, 2], highway="residential"),
        way(2, [2, 3], highway="primary"),
        way(3, [3, 4], highway="living_street"),
        way(4, [4, 5]),                                          # no tags at all
        way(5, [5, 6], name="no highway tag"),
        way(6, [6, 7], highway="residential"),
        way(7, [3, 8], highway="motorway_link"), way(8, [5, 9], highway="trunk"),
    ]
    net = check_parity([response(*els)])
    assert "primary" in net.edge_highways()  # residential+primary merged, primary wins
    codes = prepare._project_street_network(net)[2]
    assert {road_classes.ROAD_CLASSES[c] for c in codes} <= set(road_classes._BASE_ROAD_WIDTHS)


def test_non_string_highway_tag_is_rejected() -> None:
    bad = way(1, [1, 2])
    bad["tags"] = {"highway": ["primary"]}
    els = [grid_node(1, 1, 1), grid_node(2, 2, 2), bad]
    with pytest.raises(sn.OverpassResponseError, match="non-string highway"):
        run_builder([response(*els)])


def test_nothing_inside_polygon_raises() -> None:
    left, _bottom, right, top = BBOX
    far = right + 10 * (right - left)
    responses = [response(node(1, far, top), node(2, far, top + 0.001), way(1, [1, 2], highway="residential"))]
    with pytest.raises(ValueError, match="Found no graph nodes"):
        run_osmnx(responses)
    with pytest.raises(sn.StreetNetworkError, match="Found no graph nodes"):
        run_builder(responses)


@pytest.mark.parametrize(
    ("bad", "match"),
    [
        (["not", "a", "dict"], "not a JSON object"),
        ("<html><body>runtime error: open64: 0 Success /osm3s_osm_base Dispatcher_Client</body></html>", "not a JSON object"),
        ({"elements": [], "remark": "runtime error: Query timed out in \"query\" at line 1 after 181 seconds."}, "remark"),
        ({"remark": "runtime error: duplicate_query"}, "remark"),
        ({"version": 0.6}, "no 'elements' list"),
    ],
    ids=["list", "html", "remark-timeout", "remark-duplicate-query", "no-elements"],
)
def test_bad_responses_are_rejected(monkeypatch: pytest.MonkeyPatch, bad: object, match: str) -> None:
    with pytest.raises(sn.OverpassResponseError, match=match):
        sn.check_overpass_responses([load_venice_overpass(), bad])
    monkeypatch.setattr(_overpass, "_download_overpass_network", lambda polygon, network_type, custom_filter: iter([bad]))
    with pytest.raises(sn.OverpassResponseError, match=match):
        sn.download_overpass_network(sn.query_polygons(POINT, DIST)[1])


def test_malformed_elements_are_rejected() -> None:
    bad_elements: list[object] = [{"type": "node", "id": 1}, {"id": 1}, {"type": "way", "id": 2}, "node"]
    for bad in bad_elements:
        with pytest.raises(sn.OverpassResponseError):
            run_builder([{"elements": [grid_node(5, 1, 1), bad]}])


def _valid_elements() -> list[Json]:
    return [grid_node(1, 1, 1), grid_node(2, 2, 2), grid_node(12, 3, 3), way(10, [1, 2, 12], highway="residential")]


@pytest.mark.parametrize(
    ("index", "field", "value"),
    [
        (0, "id", 1.7),            # int64 conversion would truncate it to 1 (a collision)
        (0, "id", 1.0),
        (0, "id", "1"),
        (0, "id", None),
        (0, "id", 2**63),          # outside int64: OverflowError in numpy
        (0, "id", -(2**63) - 1),
        (3, "id", 2**64),
        (3, "id", 10.5),
        (0, "lat", "45.0"),        # numpy would parse the string
        (0, "lon", None),
        (0, "lon", [12.0]),
        (3, "nodes", "12"),        # a string iterates as ["1", "2"]
        (3, "nodes", [1, 2, 12.0]),
        (3, "nodes", [1, "2", 12]),
        (3, "nodes", [1, 2, 2**63]),
        (3, "nodes", {"1": 0, "2": 0}),
    ],
    ids=lambda v: repr(v)[:12],
)
def test_wrongly_typed_element_fields_are_rejected(index: int, field: str, value: object) -> None:
    """Ids and node refs must be JSON integers in the int64 range, lat/lon JSON numbers.

    osmnx keeps ids >= 2**63 as Python ints; OSM ids are far below that, so the
    builder (int64 arrays) rejects them instead of matching osmnx there."""
    run_builder([response(*_valid_elements())])
    els = _valid_elements()
    els[index][field] = value
    with pytest.raises(sn.OverpassResponseError):
        run_builder([response(*els)])


def test_missing_private_api_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(_overpass, "_download_overpass_network")
    assert "missing" in (sn.builder_unavailable_reason() or "")
    with pytest.raises(sn.BuilderUnavailableError):
        sn.download_overpass_network(sn.query_polygons(POINT, DIST)[1])
    monkeypatch.setattr(_overpass, "_download_overpass_network", lambda polygon, network_type: iter([]), raising=False)
    assert "parameters" in (sn.builder_unavailable_reason() or "")


_RANDOM_HIGHWAYS = ["residential", "primary", "service", "footway", "tertiary", "motorway", ""]


def _random_position(rnd: random.Random, p: float) -> float:
    """Grid position p (0..10), pushed up to 12 times as far from the center 5 for some nodes."""
    return 5 + (p - 5) * (rnd.uniform(1, 12) if rnd.random() < 0.3 else 1)


def _split_into_responses(rnd: random.Random, els: list[Json]) -> list[Json]:
    """els over 1-3 responses; with 2-3, some repeated in a later one, as is, moved or changed."""
    chunks: list[list[Json]] = [[] for _ in range(rnd.randint(1, 3))]
    for e in els:
        chunks[rnd.randrange(len(chunks))].append(e)
    if len(chunks) > 1:
        for e in rnd.sample(els, rnd.randint(0, min(6, len(els)))):
            again = copy.deepcopy(e)
            if again["type"] == "node" and rnd.random() < 0.5:
                moved = grid_node(again["id"], _random_position(rnd, rnd.uniform(0, 10)), _random_position(rnd, rnd.uniform(0, 10)))
                again["lat"], again["lon"] = moved["lat"], moved["lon"]
            elif again["type"] == "way" and rnd.random() < 0.5:
                if rnd.random() < 0.5:
                    again["nodes"] = again["nodes"][::-1][: rnd.randint(1, len(again["nodes"]))]
                else:
                    again["tags"] = {"highway": rnd.choice(_RANDOM_HIGHWAYS[:-1])}
            chunks[rnd.randrange(1, len(chunks))].append(again)
    return [response(*chunk) for chunk in chunks]


def random_network(seed: int) -> list[Json]:
    """
    Random ways over a small grid: parallel edges, loops, dead ends, mixed tags.

    Some nodes sit up to 12 bbox half-widths from the center (in, across and
    beyond the 500 m truncation buffer). Ids go up to 2**62. The elements are
    split over 1-3 responses, some repeated in a later response, as is or
    moved (a node) or changed (a way's nodes or tags).
    """
    rnd = random.Random(seed)
    size = rnd.randint(3, 6)
    ids = rnd.sample(range(1, 2**62), size * size)
    els = [
        grid_node(ids[i * size + j], _random_position(rnd, i * 10 / (size - 1)), _random_position(rnd, j * 10 / (size - 1)))
        for i in range(size) for j in range(size)
    ]
    oneways = ["yes", "-1", "no", "reverse", "T", "F", "", "", ""]
    for w in range(rnd.randint(2, 4 * size)):
        i, j = rnd.randrange(size), rnd.randrange(size)
        path = [ids[i * size + j]]
        for _ in range(rnd.randint(1, 6)):
            di, dj = rnd.choice([(0, 1), (1, 0), (0, -1), (-1, 0), (0, 0)])
            i, j = min(max(i + di, 0), size - 1), min(max(j + dj, 0), size - 1)
            path.append(ids[i * size + j])
        if rnd.random() < 0.2:
            path.append(path[0])
        tags = {k: v for k, v in (("highway", rnd.choice(_RANDOM_HIGHWAYS)), ("oneway", rnd.choice(oneways))) if v}
        if rnd.random() < 0.1:
            tags["junction"] = "roundabout"
        els.append(way(w + 1, path, **tags))
    rnd.shuffle(els)  # node order = response order, whatever it is
    return _split_into_responses(rnd, els)


@pytest.mark.parametrize("seed", range(150))
def test_random_networks_match_osmnx(seed: int) -> None:
    responses = random_network(seed)
    try:
        g = run_osmnx(responses)
    except Exception as osmnx_error:  # noqa: BLE001 - any osmnx failure must be a builder failure too
        with pytest.raises(sn.StreetNetworkError):
            run_builder(responses)
        assert str(osmnx_error)
        return
    assert_parity(g, run_builder(responses))


# --- real data ---


def test_venice_fixture_parity() -> None:
    """Exact parity on the committed Venice Overpass response (5,505 edges)."""
    responses = [load_venice_overpass()]
    g = run_osmnx(responses, VENICE_POINT, VENICE_DIST)
    net = run_builder(responses, VENICE_POINT, VENICE_DIST)
    assert net.n_edges == len(g.edges) == 5505
    assert assert_parity(g, net) > 0  # the fixture has merged mixed-value edges


def test_venice_matches_committed_graph_fixture() -> None:
    """The builder gives the same edges as the graph.graphml.gz fixture the golden PNG was made from."""
    g = ox.load_graphml(Path(__file__).parent / "fixtures" / "venice" / "graph.graphml.gz")
    assert_parity(g, run_builder([load_venice_overpass()], VENICE_POINT, VENICE_DIST))


def test_street_network_pickles_compactly(tmp_path: Path) -> None:
    import pickle

    net = run_builder([load_venice_overpass()], VENICE_POINT, VENICE_DIST)
    data = pickle.dumps(net, protocol=pickle.HIGHEST_PROTOCOL)
    back = pickle.loads(data)
    assert isinstance(back, sn.StreetNetwork)
    for name in sn.StreetNetwork.__dataclass_fields__:
        a, b = getattr(net, name), getattr(back, name)
        assert np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b
    assert len(data) < 400_000


BIG_CITIES = {
    # name: (point, compensated dist, osmnx cache file of the street query)
    "tokyo": ((35.6768601, 139.7638947), 6000.0, "f7029cebd1c774fe6a149df08a8bd32d72798368.json"),
    "new_york": ((40.7127281, -74.0060152), 4000.0, "919e96008dee7b45eb0db3d68cdcb3718e68db2e.json"),
}


@pytest.mark.skipif(not os.environ.get("MTP_BIG_JSON_DIR"), reason="set MTP_BIG_JSON_DIR to the Tokyo/New York Overpass JSON")
@pytest.mark.parametrize("city", sorted(BIG_CITIES))
def test_big_city_parity(city: str) -> None:
    point, dist, name = BIG_CITIES[city]
    path = Path(os.environ["MTP_BIG_JSON_DIR"]) / name
    raw = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
    loads: Callable[[], Json] = lambda: json.loads(raw)
    g = run_osmnx([loads()], point, dist)
    print(f"{city}: {len(g.edges)} edges, {assert_parity(g, run_builder([loads()], point, dist))} with mixed highway values")


@pytest.mark.real_version_gate
def test_installed_versions_are_in_the_verified_series() -> None:
    """Fails on a new osmnx or networkx minor: once the parity tests above pass
    on it, widen street_network.VERIFIED_OSMNX / VERIFIED_NETWORKX."""
    assert sn._series(importlib.metadata.version("osmnx")) == sn.VERIFIED_OSMNX
    assert sn._series(importlib.metadata.version("networkx")) == sn.VERIFIED_NETWORKX
    assert sn.builder_unavailable_reason() is None


@pytest.mark.real_version_gate
@pytest.mark.parametrize(
    ("package", "installed", "usable"),
    [
        ("osmnx", "2.2.0", True), ("osmnx", "2.2.1", True), ("networkx", "3.7", True), ("networkx", "3.7.2", True),
        ("osmnx", "2.3.0", False), ("osmnx", "3.0", False), ("networkx", "3.8.0", False), ("networkx", "3.0", False),
        ("networkx", "4.7", False), ("osmnx", "2", False), ("osmnx", "dev", False),
    ],
)
def test_builder_is_gated_on_the_verified_series(
    monkeypatch: pytest.MonkeyPatch, package: str, installed: str, usable: bool
) -> None:
    verified = {"osmnx": "2.2.0", "networkx": "3.7"}
    versions = {**verified, package: installed}
    monkeypatch.setattr(importlib.metadata, "version", lambda name: versions[name])
    reason = sn.builder_unavailable_reason()
    if usable:
        assert reason is None
    else:
        assert reason is not None and package in reason and installed in reason
