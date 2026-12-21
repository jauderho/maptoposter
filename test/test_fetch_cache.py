"""Offline tests for fetch_features caching of empty and failed layers, for
fetch_streets caching (street network, legacy graph pickle, osmnx fallback,
partial Overpass responses), and for prepare_render_data / --all-themes when a
layer fetch failed."""

import functools
import gc
import os
import pickle
import runpy
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Self

import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox
import pytest
import shapely
from osmnx import _overpass
from osmnx._errors import InsufficientResponseError
from shapely.geometry import Point
from street_fixture import install_fake_download

from maptoposter import bundle as bundle_lib
from maptoposter import cache as pickle_cache
from maptoposter import config, features, prepare, road_classes
from maptoposter import layers as layers_lib
from maptoposter import themes as theme_lib
from maptoposter.fetch import osm, street_network
from maptoposter.fetch import overpass as overpass_fallback

REPO_ROOT = Path(__file__).resolve().parent.parent
GRAPH_FIXTURE = REPO_ROOT / "test" / "fixtures" / "venice" / "graph.graphml.gz"

POINT = (45.4371908, 12.3345898)
DIST = 666.6666666666666
TAGS: dict[str, Any] = {"railway": ["rail"]}
NAME = "rail"
RAW_KEY = f"{NAME}_{POINT[0]}_{POINT[1]}_{DIST}_railway"
RAW_FILE = f"{RAW_KEY}.features_v1.mtpf"
FAILED_LAYER = "parks"


class FakeFetcher:
    """Stand-in for osmnx.features_from_point that counts calls."""

    def __init__(self, result: gpd.GeoDataFrame | BaseException) -> None:
        self.result = result
        self.calls = 0

    def __call__(self, point: tuple[float, float], tags: dict[str, Any], dist: float) -> gpd.GeoDataFrame:
        self.calls += 1
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


def _empty_gdf() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")


def _empty_layer() -> features.FeatureLayer:
    return features.FeatureLayer.from_frame(_empty_gdf())


def _no_sleep(_seconds: float) -> None:
    return None


@pytest.fixture
def cache_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(time, "sleep", _no_sleep)
    return tmp_path


def _install_fetcher(monkeypatch: pytest.MonkeyPatch, fetcher: FakeFetcher) -> None:
    monkeypatch.setattr(ox, "features_from_point", fetcher)


def test_empty_result_is_cached(monkeypatch: pytest.MonkeyPatch, cache_dir: Path) -> None:
    fetcher = FakeFetcher(InsufficientResponseError("No matching features. Check query location, tags, and log."))
    _install_fetcher(monkeypatch, fetcher)

    first = osm.fetch_features(POINT, DIST, TAGS, NAME)
    assert isinstance(first, features.FeatureLayer)
    assert len(first.geometries) == 0
    assert first.crs == "EPSG:4326"
    assert [p.name for p in cache_dir.iterdir()] == [RAW_FILE]

    second = osm.fetch_features(POINT, DIST, TAGS, NAME)
    assert isinstance(second, features.FeatureLayer)
    assert len(second.geometries) == 0
    assert fetcher.calls == 1


def test_malformed_response_is_not_cached(monkeypatch: pytest.MonkeyPatch, cache_dir: Path) -> None:
    fetcher = FakeFetcher(InsufficientResponseError("Overpass API did not return a dict of results."))
    _install_fetcher(monkeypatch, fetcher)

    assert osm.fetch_features(POINT, DIST, TAGS, NAME) is None
    assert list(cache_dir.iterdir()) == []
    assert osm.fetch_features(POINT, DIST, TAGS, NAME) is None
    assert fetcher.calls == 2


def test_real_failure_is_not_cached(monkeypatch: pytest.MonkeyPatch, cache_dir: Path) -> None:
    fetcher = FakeFetcher(ConnectionError("network down"))
    _install_fetcher(monkeypatch, fetcher)

    assert osm.fetch_features(POINT, DIST, TAGS, NAME) is None
    assert list(cache_dir.iterdir()) == []
    assert osm.fetch_features(POINT, DIST, TAGS, NAME) is None
    assert fetcher.calls == 2


def test_success_is_cached(monkeypatch: pytest.MonkeyPatch, cache_dir: Path) -> None:
    data = gpd.GeoDataFrame(geometry=[Point(POINT[1], POINT[0])], crs="EPSG:4326")
    fetcher = FakeFetcher(data)
    _install_fetcher(monkeypatch, fetcher)

    fetched = osm.fetch_features(POINT, DIST, TAGS, NAME)
    assert fetched is not None
    assert fetched.crs == "EPSG:4326"
    assert shapely.equals_identical(fetched.geometries, data.geometry.to_numpy()).all()
    assert [p.name for p in cache_dir.iterdir()] == [RAW_FILE]
    cached = osm.fetch_features(POINT, DIST, TAGS, NAME)
    assert cached is not None
    assert cached.crs == fetched.crs
    assert shapely.equals_identical(cached.geometries, fetched.geometries).all()
    assert fetcher.calls == 1


def _prepared_files(cache_dir: Path) -> list[Path]:
    return sorted(cache_dir.glob(f"{pickle_cache.PREPARED_CACHE_VERSION}_*.mtpb"))


def _patch_prepare_inputs(monkeypatch: pytest.MonkeyPatch, failed: set[str]) -> None:
    graph: nx.MultiDiGraph = ox.load_graphml(GRAPH_FIXTURE)

    def fake_graph(point: tuple[float, float], dist: float) -> nx.MultiDiGraph:
        return graph

    def fake_features(point: tuple[float, float], dist: float, tags: dict[str, Any], name: str) -> features.FeatureLayer | None:
        return None if name in failed else _empty_layer()

    monkeypatch.setattr(osm, "fetch_streets", fake_graph)
    monkeypatch.setattr(osm, "fetch_features", fake_features)


def test_prepare_does_not_cache_when_layer_failed(
    monkeypatch: pytest.MonkeyPatch, cache_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _patch_prepare_inputs(monkeypatch, {FAILED_LAYER})
    layers = layers_lib.load_layers_config()

    bundle = prepare.prepare_render_data(POINT, DIST, layers)

    assert len(bundle["road_classes"]) > 0
    assert bundle["polygons"][FAILED_LAYER] is None
    assert _prepared_files(cache_dir) == []
    out = capsys.readouterr().out
    assert f"⚠ Could not fetch: {FAILED_LAYER}." in out
    assert "not cached" in out


def test_prepare_caches_when_layers_empty(
    monkeypatch: pytest.MonkeyPatch, cache_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _patch_prepare_inputs(monkeypatch, set())
    layers = layers_lib.load_layers_config()

    bundle = prepare.prepare_render_data(POINT, DIST, layers)

    assert len(bundle["road_classes"]) > 0
    assert all(v is None for v in bundle["polygons"].values())
    assert all(v is None for v in bundle["lines"].values())
    assert len(_prepared_files(cache_dir)) == 1
    assert "Could not fetch" not in capsys.readouterr().out


def test_all_themes_renders_when_layer_failed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Run the real __main__ block with --all-themes, offline, with one failed layer.

    No prepared bundle is cached, so the process-pool workers could not load it;
    the in-process fallback must render every theme instead.
    """
    work = tmp_path / "work"
    work.mkdir()
    # Copies, not symlinks: creating symlinks on Windows needs extra privileges.
    for name in ("themes", "fonts"):
        shutil.copytree(REPO_ROOT / name, work / name)
    shutil.copyfile(REPO_ROOT / "layers.json", work / "layers.json")
    cache = tmp_path / "cache"
    monkeypatch.setenv("CACHE_DIR", str(cache))
    monkeypatch.setattr(config, "CACHE_DIR", cache)
    monkeypatch.chdir(work)
    monkeypatch.setattr(time, "sleep", _no_sleep)

    install_fake_download(monkeypatch)

    def fake_features_from_point(point: tuple[float, float], tags: dict[str, Any], dist: float) -> gpd.GeoDataFrame:
        if "leisure" in tags:  # the parks layer
            raise ConnectionError("network down")
        raise InsufficientResponseError("No matching features. Check query location, tags, and log.")

    monkeypatch.setattr(ox, "features_from_point", fake_features_from_point)
    monkeypatch.setattr(
        sys,
        "argv",
        ["create_map_poster.py", "-c", "Venice", "-C", "Italy", "-lat", str(POINT[0]), "-long", str(POINT[1]),
         "-d", "2000", "-W", "1", "-H", "1", "--all-themes"],
    )

    runpy.run_path(str(REPO_ROOT / "create_map_poster.py"), run_name="__main__")

    out = capsys.readouterr().out
    assert f"⚠ Could not fetch: {FAILED_LAYER}." in out
    assert "sequentially" in out
    themes = theme_lib.get_available_themes()
    assert len(list((work / "posters").glob("*.png"))) == len(themes)
    assert list(cache.glob(f"{pickle_cache.PREPARED_CACHE_VERSION}_*.pkl")) == []


# --- street network cache (fetch_streets) ---

STREETS_KEY = f"streets_v1_{POINT[0]}_{POINT[1]}_{DIST}"
GRAPH_KEY = f"graph_{POINT[0]}_{POINT[1]}_{DIST}"


def _refuse_graph_from_point(*_args: Any, **_kwargs: Any) -> nx.MultiDiGraph:
    raise AssertionError("ox.graph_from_point must not be called")


def test_streets_are_built_then_read_from_cache(monkeypatch: pytest.MonkeyPatch, cache_dir: Path) -> None:
    download = install_fake_download(monkeypatch)
    monkeypatch.setattr(ox, "graph_from_point", _refuse_graph_from_point)

    first = osm.fetch_streets(POINT, DIST)
    assert isinstance(first, street_network.StreetNetwork)
    assert os.path.exists(pickle_cache._cache_path(STREETS_KEY))
    assert not os.path.exists(pickle_cache._cache_path(GRAPH_KEY))

    second = osm.fetch_streets(POINT, DIST)
    assert isinstance(second, street_network.StreetNetwork)
    assert download.calls == 1
    assert second.edge_highways() == first.edge_highways()
    assert (second.edge_coords == first.edge_coords).all()


def test_legacy_graph_pickle_is_used_without_fetch(monkeypatch: pytest.MonkeyPatch, cache_dir: Path) -> None:
    graph: nx.MultiDiGraph = ox.load_graphml(GRAPH_FIXTURE)
    pickle_cache.cache_set(GRAPH_KEY, graph)
    download = install_fake_download(monkeypatch)
    monkeypatch.setattr(ox, "graph_from_point", _refuse_graph_from_point)

    streets = osm.fetch_streets(POINT, DIST)

    assert isinstance(streets, nx.MultiDiGraph)
    assert len(streets.edges) == len(graph.edges)
    assert download.calls == 0
    assert not os.path.exists(pickle_cache._cache_path(STREETS_KEY))


def test_fallback_to_graph_from_point_without_private_api(
    monkeypatch: pytest.MonkeyPatch, cache_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    graph: nx.MultiDiGraph = ox.load_graphml(GRAPH_FIXTURE)
    calls: list[tuple[float, float]] = []

    def fake_graph_from_point(point: tuple[float, float], **_kwargs: Any) -> nx.MultiDiGraph:
        calls.append(point)
        return graph

    monkeypatch.delattr(_overpass, "_download_overpass_network")
    monkeypatch.setattr(ox, "graph_from_point", fake_graph_from_point)

    streets = osm.fetch_streets(POINT, DIST)

    assert streets is graph
    assert calls == [POINT]
    assert os.path.exists(pickle_cache._cache_path(GRAPH_KEY))
    assert not os.path.exists(pickle_cache._cache_path(STREETS_KEY))
    assert "builder unavailable" in capsys.readouterr().out


def test_partial_overpass_response_is_not_used_or_cached(
    monkeypatch: pytest.MonkeyPatch, cache_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def partial() -> list[dict[str, Any]]:
        from street_fixture import load_venice_overpass

        data = load_venice_overpass()
        data["remark"] = 'runtime error: Query timed out in "recurse" at line 1 after 181 seconds.'
        return [data]

    download = install_fake_download(monkeypatch, partial)

    assert osm.fetch_streets(POINT, DIST) is None
    assert osm.fetch_streets(POINT, DIST) is None
    assert download.calls == 2  # nothing cached, so every run retries
    assert list(cache_dir.iterdir()) == []
    assert "remark" in capsys.readouterr().out


def test_prepare_from_streets_matches_legacy_graph(monkeypatch: pytest.MonkeyPatch, cache_dir: Path) -> None:
    """The same area prepared from the StreetNetwork and from the legacy graph pickle."""
    install_fake_download(monkeypatch)
    monkeypatch.setattr(osm, "fetch_features", lambda point, dist, tags, name: _empty_layer())
    layers = layers_lib.load_layers_config()
    built = prepare.prepare_render_data(POINT, DIST, layers)
    for f in cache_dir.iterdir():
        f.unlink()
    graph: nx.MultiDiGraph = ox.load_graphml(GRAPH_FIXTURE)
    pickle_cache.cache_set(GRAPH_KEY, graph)
    legacy = prepare.prepare_render_data(POINT, DIST, layers)

    assert built["crs"] == legacy["crs"]
    assert np.array_equal(built["road_offsets"], legacy["road_offsets"])
    assert np.array_equal(built["road_coords"], legacy["road_coords"])
    assert np.array_equal(built["road_twins"], legacy["road_twins"])

    # Road classes: equal, except that a merged edge with mixed highway values
    # (a list in osmnx) gets the class of its best value, ties by value.
    edges = list(graph.edges(data=True))
    rank: dict[int, int] = {}
    for u, v, _d in edges:
        rank.setdefault(u, len(rank))
        rank.setdefault(v, len(rank))
    edges.sort(key=lambda e: rank[e[0]])  # draw order, as _project_road_segments
    highways = [d.get("highway", "unclassified") for _u, _v, d in edges]
    expected = [
        road_classes._classify_highway(min(h, key=lambda x: (road_classes._highway_rank(x), x)) if isinstance(h, list) else h) for h in highways
    ]
    assert any(isinstance(h, list) for h in highways), "the fixture must have mixed-value edges"
    built_classes = [road_classes.ROAD_CLASSES[c] for c in built["road_classes"]]
    legacy_classes = [road_classes.ROAD_CLASSES[c] for c in legacy["road_classes"]]
    assert built_classes == expected
    assert [c for c, h in zip(legacy_classes, highways) if not isinstance(h, list)] == [
        c for c, h in zip(built_classes, highways) if not isinstance(h, list)
    ]


@pytest.mark.parametrize(
    ("lons", "lats"),
    [
        ([12.30, 12.37], [45.40, 45.47]),  # UTM, inside one zone
        ([-0.10, 0.10, 5.9, 6.1], [10.0, 10.1, 10.2, 10.3]),  # UTM, across zone borders
        ([20.0, 20.1], [83.99999, 83.999999]),  # just inside the north limit
        ([20.0, 20.1], [84.0, 84.0]),  # on the north limit
        ([20.0, 20.1], [83.0, 85.5]),  # bounds across the limit, centroid north of it
        ([20.0, 20.1, 20.2], [85.0, 86.0, 87.0]),  # north of 84: UPS north
        ([-60.0, -60.1], [-79.99999, -79.999999]),  # just inside the south limit
        ([-60.0, -60.1], [-80.0, -80.0]),  # on the south limit
        ([-60.0, -60.1], [-81.5, -79.0]),  # bounds across the limit, centroid south of it
        ([-60.0, -60.1, 100.0], [-85.0, -86.0, -88.0]),  # south of -80: UPS south
    ],
)
def test_street_crs_matches_osmnx_project_gdf(lons: list[float], lats: list[float]) -> None:
    lon, lat = np.array(lons), np.array(lats)
    node_gdf = gpd.GeoDataFrame(geometry=gpd.points_from_xy(lon, lat), crs=street_network.SOURCE_CRS)
    expected = ox.projection.project_gdf(node_gdf).crs

    crs = prepare._street_crs(lon, lat)

    assert crs == expected
    assert bundle_lib._crs_meta(crs) == bundle_lib._crs_meta(expected)


class _OsmnxProxy:
    """Stands in for osm's osmnx module: records each use in events, then delegates."""

    def __init__(self, events: list[str]) -> None:
        self._events = events

    def __getattr__(self, name: str) -> Any:
        self._events.append("osmnx")
        return getattr(ox, name)


def _record_events(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record, in order, each use of osmnx in fetch.osm and each ThreadPoolExecutor start in fetch_layers."""
    from concurrent import futures

    events: list[str] = []

    class RecordingExecutor(futures.ThreadPoolExecutor):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            events.append("pool")
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(osm, "ox", _OsmnxProxy(events))
    monkeypatch.setattr(osm, "ThreadPoolExecutor", RecordingExecutor)
    return events


def _cache_all_layers(layers: layers_lib.LayersConfig, form: str = "pickle") -> None:
    """Cache every layer, empty, as a GeoDataFrame pickle (older versions) or a feature layer file."""
    for layer in [*layers["polygon_layers"], *layers["line_layers"]]:
        key = pickle_cache._features_key(POINT, DIST, layer["tags"], layer["name"])
        if form == "pickle":
            pickle_cache.cache_set(key, _empty_gdf())
        else:
            features.store_features(key, _empty_layer())


@pytest.mark.parametrize("form", ["pickle", "file"])
def test_fetch_layers_from_cache_does_not_install_overpass_fallback(
    monkeypatch: pytest.MonkeyPatch, cache_dir: Path, form: str
) -> None:
    layers = layers_lib.load_layers_config()
    install_fake_download(monkeypatch)
    osm.fetch_streets(POINT, DIST)
    _cache_all_layers(layers, form)

    def refuse_install(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("the Overpass fallback must not be installed when no job downloads")

    monkeypatch.setattr(overpass_fallback, "installed", refuse_install)
    monkeypatch.setattr(osm, "fetch_streets", _refuse_graph_from_point)
    events = _record_events(monkeypatch)

    fetched = osm.fetch_layers(POINT, DIST, layers)

    assert events == ["pool"]
    assert isinstance(fetched["streets"], street_network.StreetNetwork)
    assert all(isinstance(v, features.FeatureLayer) for v in [*fetched["polygons"].values(), *fetched["lines"].values()])


@pytest.mark.parametrize("missing", ["feature", "streets", "corrupt-streets", "legacy-graph"])
def test_fetch_layers_prewarms_osmnx_when_a_job_may_need_it(monkeypatch: pytest.MonkeyPatch, cache_dir: Path, missing: str) -> None:
    """With any job not served by its cache, osmnx is imported before the pool starts."""
    layers = layers_lib.load_layers_config()
    install_fake_download(monkeypatch)
    osm.fetch_streets(POINT, DIST)
    _cache_all_layers(layers)
    streets_path = Path(pickle_cache._cache_path(STREETS_KEY))
    match missing:
        case "feature":
            layer = layers["polygon_layers"][0]
            Path(pickle_cache._cache_path(pickle_cache._features_key(POINT, DIST, layer["tags"], layer["name"]))).unlink()
            monkeypatch.setattr(ox, "features_from_point", FakeFetcher(_empty_gdf()))
        case "streets":
            streets_path.unlink()
        case "corrupt-streets":
            streets_path.write_bytes(b"not a pickle")
        case "legacy-graph":
            streets_path.unlink()
            pickle_cache.cache_set(GRAPH_KEY, ox.load_graphml(GRAPH_FIXTURE))
    events = _record_events(monkeypatch)

    fetched = osm.fetch_layers(POINT, DIST, layers)

    assert events[:2] == ["osmnx", "pool"]
    assert fetched["streets"] is not None


@pytest.mark.parametrize(
    "setting", ["all_oneway", "bidirectional_network_types", "default_crs", "useful_tags_way", "cache_only_mode"]
)
def test_missing_osmnx_setting_falls_back_to_graph_from_point(
    monkeypatch: pytest.MonkeyPatch, cache_dir: Path, capsys: pytest.CaptureFixture[str], setting: str
) -> None:
    graph: nx.MultiDiGraph = ox.load_graphml(GRAPH_FIXTURE)
    monkeypatch.delattr(ox.settings, setting)
    monkeypatch.setattr(ox, "graph_from_point", lambda point, **_kwargs: graph)

    assert setting in (street_network.builder_unavailable_reason() or "")
    assert osm.fetch_streets(POINT, DIST) is graph
    assert "builder unavailable" in capsys.readouterr().out


def test_unverified_osmnx_version_falls_back_to_graph_from_point(
    monkeypatch: pytest.MonkeyPatch, cache_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    graph: nx.MultiDiGraph = ox.load_graphml(GRAPH_FIXTURE)
    download = install_fake_download(monkeypatch)
    monkeypatch.setattr(ox, "graph_from_point", lambda point, **_kwargs: graph)
    monkeypatch.setitem(street_network.VERIFIED_SERIES, "osmnx", (9, 9))

    assert osm.fetch_streets(POINT, DIST) is graph
    assert download.calls == 0
    assert capsys.readouterr().out.count("builder unavailable") == 1


@pytest.mark.parametrize("key", [STREETS_KEY, GRAPH_KEY], ids=["streets", "graph"])
def test_corrupt_street_cache_is_a_miss(
    monkeypatch: pytest.MonkeyPatch, cache_dir: Path, capsys: pytest.CaptureFixture[str], key: str
) -> None:
    Path(pickle_cache._cache_path(key)).write_bytes(b"not a pickle")
    download = install_fake_download(monkeypatch)
    monkeypatch.setattr(ox, "graph_from_point", _refuse_graph_from_point)

    streets = osm.fetch_streets(POINT, DIST)

    assert isinstance(streets, street_network.StreetNetwork)
    assert download.calls == 1
    assert isinstance(pickle_cache.cache_get(STREETS_KEY), street_network.StreetNetwork)
    out = capsys.readouterr().out
    assert "Ignoring an unreadable street network cache" in out
    assert str(POINT[0]) not in out


def test_unexpected_builder_error_falls_back_to_graph_from_point(
    monkeypatch: pytest.MonkeyPatch, cache_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    graph: nx.MultiDiGraph = ox.load_graphml(GRAPH_FIXTURE)
    download = install_fake_download(monkeypatch)
    calls: list[tuple[float, float]] = []

    def broken_build(*_args: Any, **_kwargs: Any) -> street_network.StreetNetwork:
        raise IndexError("internal builder bug")

    def fake_graph_from_point(point: tuple[float, float], **_kwargs: Any) -> nx.MultiDiGraph:
        calls.append(point)
        return graph

    monkeypatch.setattr(street_network, "build_street_network", broken_build)
    monkeypatch.setattr(ox, "graph_from_point", fake_graph_from_point)

    assert osm.fetch_streets(POINT, DIST) is graph
    assert download.calls == 1 and calls == [POINT]
    assert os.path.exists(pickle_cache._cache_path(GRAPH_KEY))
    assert not os.path.exists(pickle_cache._cache_path(STREETS_KEY))
    out = capsys.readouterr().out
    assert "IndexError: internal builder bug" in out and "osmnx.graph_from_point" in out


@pytest.mark.parametrize(
    "error",
    [ConnectionError("network down"), InsufficientResponseError("'overpass-api.de' responded: 200 OK <html>")],
    ids=["network", "non-json-body"],
)
def test_download_error_fails_without_fallback(monkeypatch: pytest.MonkeyPatch, cache_dir: Path, error: Exception) -> None:
    def failing(*_args: Any) -> Any:
        raise error

    monkeypatch.setattr(_overpass, "_download_overpass_network", failing)
    monkeypatch.setattr(ox, "graph_from_point", _refuse_graph_from_point)

    assert osm.fetch_streets(POINT, DIST) is None
    assert list(cache_dir.iterdir()) == []


@pytest.mark.parametrize(
    "responses",
    [[{"elements": []}], [{"elements": [{"type": "node", "id": "x", "lat": 45.0, "lon": 12.0}]}]],
    ids=["no-elements", "malformed-element"],
)
def test_street_data_error_fails_without_fallback(
    monkeypatch: pytest.MonkeyPatch, cache_dir: Path, responses: list[dict[str, Any]]
) -> None:
    """StreetNetworkError and OverpassResponseError from the builder return None; nothing is cached."""
    install_fake_download(monkeypatch, lambda: responses)
    monkeypatch.setattr(ox, "graph_from_point", _refuse_graph_from_point)

    assert osm.fetch_streets(POINT, DIST) is None
    assert list(cache_dir.iterdir()) == []


class _Unpicklable:
    """Fails to pickle, after the bytes before it in a list were written."""

    def __reduce__(self) -> tuple[Any, ...]:
        raise RuntimeError("cannot pickle")


def test_cache_set_failure_keeps_old_entry_and_leaves_no_partial_file(cache_dir: Path) -> None:
    pickle_cache.cache_set(RAW_KEY, "old value")
    entry = Path(pickle_cache._cache_path(RAW_KEY))
    old_bytes = entry.read_bytes()

    # 1 MB first, so the pickler has already written frames when it fails.
    with pytest.raises(pickle_cache.CacheError, match="Cache write failed"):
        pickle_cache.cache_set(RAW_KEY, [b"x" * 1_000_000, _Unpicklable()])

    assert entry.read_bytes() == old_bytes
    assert pickle_cache.cache_get(RAW_KEY) == "old value"
    assert sorted(p.name for p in cache_dir.iterdir()) == [entry.name]


def test_cache_set_failure_on_new_key_leaves_no_file(cache_dir: Path) -> None:
    with pytest.raises(pickle_cache.CacheError):
        pickle_cache.cache_set(RAW_KEY, [b"x" * 1_000_000, _Unpicklable()])

    assert list(cache_dir.iterdir()) == []
    assert pickle_cache.cache_get(RAW_KEY) is None


def test_cache_set_interrupt_leaves_no_partial_file(monkeypatch: pytest.MonkeyPatch, cache_dir: Path) -> None:
    """A KeyboardInterrupt during the dump is not a CacheError, and removes the temporary file too."""

    def interrupted_dump(obj: object, file: Any, protocol: int | None = None) -> None:
        file.write(b"partial")
        raise KeyboardInterrupt

    monkeypatch.setattr(pickle, "dump", interrupted_dump)
    with pytest.raises(KeyboardInterrupt):
        pickle_cache.cache_set(RAW_KEY, "value")

    assert list(cache_dir.iterdir()) == []


def test_cache_set_replaces_entry_and_leaves_no_temporary_file(cache_dir: Path) -> None:
    pickle_cache.cache_set(RAW_KEY, "first")
    pickle_cache.cache_set(RAW_KEY, "second")

    assert pickle_cache.cache_get(RAW_KEY) == "second"
    assert [p.name for p in cache_dir.iterdir()] == [Path(pickle_cache._cache_path(RAW_KEY)).name]


# --- prepare_render_data: feature layers on a worker thread ---

VENICE_DIR = REPO_ROOT / "test" / "fixtures" / "venice"


class _Deferred[T]:
    """A task of _SerialExecutor: result() runs it, in the calling thread."""

    def __init__(self, task: Callable[[], T]) -> None:
        self.result = task


class _SerialExecutor:
    """Stands in for prepare's ThreadPoolExecutor: each task runs when its result is read, in the calling thread."""

    def __init__(self, max_workers: int) -> None:
        self.max_workers = max_workers

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def submit[**P, T](self, fn: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> _Deferred[T]:
        return _Deferred(functools.partial(fn, *args, **kwargs))


def _patch_venice_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Venice street network (Overpass fixture), polygon layers (gpkg fixtures) and, as rail, the water outlines."""
    install_fake_download(monkeypatch)
    frames = {p.stem: gpd.read_file(p) for p in sorted(VENICE_DIR.glob("*.gpkg"))}
    water = features.FeatureLayer.from_frame(frames["water"])
    rail = features.FeatureLayer(shapely.boundary(water.geometries), water.crs)

    def fake_features(point: tuple[float, float], dist: float, tags: dict[str, Any], name: str) -> features.FeatureLayer:
        if name == "rail":
            return rail
        return features.FeatureLayer.from_frame(frames.get(name, gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")))

    monkeypatch.setattr(osm, "fetch_features", fake_features)


def _prepare_venice(cache_dir: Path) -> tuple[prepare.PreparedData, bytes]:
    """A cold prepare_render_data of the Venice fixture, and the bundle file it stored."""
    for f in _prepared_files(cache_dir):
        f.unlink()
    prepared = prepare.prepare_render_data(POINT, DIST, layers_lib.load_layers_config())
    (path,) = _prepared_files(cache_dir)
    return prepared, path.read_bytes()


def _same_bits(a: np.ndarray, b: np.ndarray) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def test_prepare_layer_thread_matches_serial(monkeypatch: pytest.MonkeyPatch, cache_dir: Path) -> None:
    """The feature layers made on the worker thread are bit for bit the serial ones, and so is the bundle."""
    _patch_venice_inputs(monkeypatch)
    threads: list[int] = []
    feature_layers = prepare._feature_layers

    def recording_feature_layers(*args: Any) -> Any:
        threads.append(threading.get_ident())
        return feature_layers(*args)

    monkeypatch.setattr(prepare, "_feature_layers", recording_feature_layers)
    threaded, threaded_file = _prepare_venice(cache_dir)
    monkeypatch.setattr(prepare, "ThreadPoolExecutor", _SerialExecutor)
    serial, serial_file = _prepare_venice(cache_dir)

    assert threads[0] != threading.get_ident()
    assert threads[1] == threading.get_ident()
    assert threaded_file == serial_file
    for key in ("road_coords", "road_offsets", "road_classes", "road_twins"):
        assert _same_bits(threaded[key], serial[key]), key
    assert threaded["crs"] == serial["crs"]
    assert threaded.get("center_xy") == serial.get("center_xy")
    assert threaded["polygons"].keys() == serial["polygons"].keys()
    assert any(layer is not None for layer in serial["polygons"].values())
    for name, layer in serial["polygons"].items():
        other = threaded["polygons"][name]
        if layer is None or other is None:
            assert layer is other, name
            continue
        for part in ("vertices", "codes", "offsets"):
            assert _same_bits(getattr(other, part), getattr(layer, part)), (name, part)
    assert threaded["lines"].keys() == serial["lines"].keys()
    rail = serial["lines"]["rail"]
    other_rail = threaded["lines"]["rail"]
    assert rail is not None and other_rail is not None and len(rail) == len(other_rail) > 0
    assert all(_same_bits(a, b) for a, b in zip(other_rail, rail))


def test_prepare_layer_thread_error_reaches_caller(monkeypatch: pytest.MonkeyPatch, cache_dir: Path) -> None:
    """An exception in the worker reaches the caller as it does serially, and nothing is cached."""
    _patch_venice_inputs(monkeypatch)

    def failing_polygon_layer(layer: features.FeatureLayer | None, crs: Any) -> None:
        raise ValueError("bad layer")

    monkeypatch.setattr(prepare, "_polygon_layer", failing_polygon_layer)
    layers = layers_lib.load_layers_config()
    with pytest.raises(ValueError, match="^bad layer$"):
        prepare.prepare_render_data(POINT, DIST, layers)
    monkeypatch.setattr(prepare, "ThreadPoolExecutor", _SerialExecutor)
    with pytest.raises(ValueError, match="^bad layer$"):
        prepare.prepare_render_data(POINT, DIST, layers)
    assert _prepared_files(cache_dir) == []


def test_prepare_road_error_waits_for_layer_thread(monkeypatch: pytest.MonkeyPatch, cache_dir: Path) -> None:
    """An exception on the main thread reaches the caller only after the worker has stopped."""
    _patch_venice_inputs(monkeypatch)
    raised = threading.Event()
    worker_done = threading.Event()
    feature_layers = prepare._feature_layers

    def slow_feature_layers(*args: Any) -> Any:
        assert raised.wait(5)
        threading.Event().wait(0.2)  # time.sleep is patched out by cache_dir
        result = feature_layers(*args)
        worker_done.set()
        return result

    def failing_twin_flags(*_args: Any) -> None:
        raised.set()
        raise RuntimeError("bad roads")

    monkeypatch.setattr(prepare, "_feature_layers", slow_feature_layers)
    monkeypatch.setattr(prepare, "_road_twin_flags", failing_twin_flags)
    threads_before = set(threading.enumerate())
    with pytest.raises(RuntimeError, match="^bad roads$"):
        prepare.prepare_render_data(POINT, DIST, layers_lib.load_layers_config())

    assert worker_done.is_set()
    assert set(threading.enumerate()) <= threads_before
    assert _prepared_files(cache_dir) == []


# --- Pauses between downloads, garbage collection and the progress bar ---


@pytest.fixture
def pauses(monkeypatch: pytest.MonkeyPatch, cache_dir: Path) -> list[tuple[str, float]]:
    """The downloads and pauses of this thread in order; the clock moves only with time.sleep."""
    events: list[tuple[str, float]] = []
    now = [1000.0]

    def sleep(seconds: float) -> None:
        events.append(("sleep", round(seconds, 6)))
        now[0] += seconds

    def features_from_point(point: tuple[float, float], tags: dict[str, Any], dist: float) -> gpd.GeoDataFrame:
        events.append(("features", round(now[0], 6)))
        if "error" in tags:
            raise ValueError("server error")
        if "none" in tags:
            raise InsufficientResponseError("No matching features. Check query location, tags, and log.")
        return _empty_gdf()

    monkeypatch.setattr(time, "sleep", sleep)
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    monkeypatch.setattr(osm, "_pacing", threading.local())
    monkeypatch.setattr(ox, "features_from_point", features_from_point)
    return events


def test_downloads_of_one_thread_are_spaced_but_the_last_has_no_pause(pauses: list[tuple[str, float]]) -> None:
    for name in ("a", "none", "b"):
        assert osm.fetch_features(POINT, DIST, {name: True}, name) is not None
    assert pauses == [
        ("features", 1000.0), ("sleep", 0.3), ("features", 1000.3), ("sleep", 0.3), ("features", 1000.6),
    ]


def test_cached_layers_and_failed_downloads_do_not_pause(pauses: list[tuple[str, float]]) -> None:
    osm.fetch_features(POINT, DIST, {"a": True}, "a")
    osm.fetch_features(POINT, DIST, {"a": True}, "a")  # cached
    assert osm.fetch_features(POINT, DIST, {"error": True}, "error") is None
    assert osm.fetch_features(POINT, DIST, {"b": True}, "b") is not None
    assert pauses == [("features", 1000.0), ("sleep", 0.3), ("features", 1000.3), ("features", 1000.3)]


def test_a_download_after_the_street_network_waits(monkeypatch: pytest.MonkeyPatch, pauses: list[tuple[str, float]]) -> None:
    install_fake_download(monkeypatch)
    assert osm.fetch_streets(POINT, DIST) is not None
    assert pauses == []
    osm.fetch_features(POINT, DIST, {"a": True}, "a")
    assert pauses == [("sleep", 0.5), ("features", 1000.5)]


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("error", [None, RuntimeError("bad")])
def test_garbage_collection_is_paused_and_restored(enabled: bool, error: Exception | None) -> None:
    was_enabled = gc.isenabled()
    try:
        (gc.enable if enabled else gc.disable)()
        try:
            with osm._paused_garbage_collection():
                assert not gc.isenabled()
                if error is not None:
                    raise error
        except RuntimeError:
            pass
        assert gc.isenabled() is enabled
    finally:
        (gc.enable if was_enabled else gc.disable)()


def test_drain_gives_each_response_up() -> None:
    responses: list[Any] = [{"elements": [1]}, {"elements": [2]}, {"elements": [3]}]
    left: list[tuple[object, int]] = []
    for response in osm._drain(responses):
        left.append((response["elements"], len(responses)))
    assert left == [([1], 2), ([2], 1), ([3], 0)]


def test_progress_bar_starts_no_other_process() -> None:
    """tqdm's default lock imports multiprocessing and starts its resource tracker process."""
    code = (
        "import sys; from maptoposter.progress import tqdm; list(tqdm([1], disable=False));"
        "print([m for m in sys.modules if m.startswith('multiprocessing')])"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=True)
    assert result.stdout.strip() == "[]"
