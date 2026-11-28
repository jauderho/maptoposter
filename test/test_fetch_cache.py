"""Offline tests for fetch_features caching of empty and failed layers, and for
prepare_render_data / --all-themes when a layer fetch failed."""

import os
import runpy
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import geopandas as gpd
import networkx as nx
import osmnx as ox
import pytest
from osmnx._errors import InsufficientResponseError
from shapely.geometry import Point

import create_map_poster as cmp

REPO_ROOT = Path(__file__).resolve().parent.parent
GRAPH_FIXTURE = REPO_ROOT / "test" / "fixtures" / "venice" / "graph.graphml.gz"

POINT = (45.4371908, 12.3345898)
DIST = 666.6666666666666
TAGS: dict[str, Any] = {"railway": ["rail"]}
NAME = "rail"
RAW_KEY = f"{NAME}_{POINT[0]}_{POINT[1]}_{DIST}_railway"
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


def _no_sleep(_seconds: float) -> None:
    return None


@pytest.fixture
def cache_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setattr(cmp, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(time, "sleep", _no_sleep)
    return tmp_path


def _install_fetcher(monkeypatch: pytest.MonkeyPatch, fetcher: FakeFetcher) -> None:
    monkeypatch.setattr(ox, "features_from_point", fetcher)


def test_empty_result_is_cached(monkeypatch: pytest.MonkeyPatch, cache_dir: Path) -> None:
    fetcher = FakeFetcher(InsufficientResponseError("No matching features. Check query location, tags, and log."))
    _install_fetcher(monkeypatch, fetcher)

    first = cmp.fetch_features(POINT, DIST, TAGS, NAME)
    assert isinstance(first, gpd.GeoDataFrame)
    assert first.empty
    assert first.crs == "EPSG:4326"
    assert os.path.exists(cmp._cache_path(RAW_KEY))

    second = cmp.fetch_features(POINT, DIST, TAGS, NAME)
    assert isinstance(second, gpd.GeoDataFrame)
    assert second.empty
    assert fetcher.calls == 1


def test_malformed_response_is_not_cached(monkeypatch: pytest.MonkeyPatch, cache_dir: Path) -> None:
    fetcher = FakeFetcher(InsufficientResponseError("Overpass API did not return a dict of results."))
    _install_fetcher(monkeypatch, fetcher)

    assert cmp.fetch_features(POINT, DIST, TAGS, NAME) is None
    assert not os.path.exists(cmp._cache_path(RAW_KEY))
    assert cmp.fetch_features(POINT, DIST, TAGS, NAME) is None
    assert fetcher.calls == 2


def test_real_failure_is_not_cached(monkeypatch: pytest.MonkeyPatch, cache_dir: Path) -> None:
    fetcher = FakeFetcher(ConnectionError("network down"))
    _install_fetcher(monkeypatch, fetcher)

    assert cmp.fetch_features(POINT, DIST, TAGS, NAME) is None
    assert not os.path.exists(cmp._cache_path(RAW_KEY))
    assert cmp.fetch_features(POINT, DIST, TAGS, NAME) is None
    assert fetcher.calls == 2


def test_success_is_cached(monkeypatch: pytest.MonkeyPatch, cache_dir: Path) -> None:
    data = gpd.GeoDataFrame(geometry=[Point(POINT[1], POINT[0])], crs="EPSG:4326")
    fetcher = FakeFetcher(data)
    _install_fetcher(monkeypatch, fetcher)

    assert cmp.fetch_features(POINT, DIST, TAGS, NAME) is data
    assert os.path.exists(cmp._cache_path(RAW_KEY))
    cached = cmp.fetch_features(POINT, DIST, TAGS, NAME)
    assert cached is not None
    assert data is not None
    assert cached.geometry.equals(data.geometry)
    assert fetcher.calls == 1


def _prepared_files(cache_dir: Path) -> list[Path]:
    return sorted(cache_dir.glob(f"{cmp.PREPARED_CACHE_VERSION}_*.pkl"))


def _patch_prepare_inputs(monkeypatch: pytest.MonkeyPatch, failed: set[str]) -> None:
    graph: nx.MultiDiGraph = ox.load_graphml(GRAPH_FIXTURE)

    def fake_graph(point: tuple[float, float], dist: float) -> nx.MultiDiGraph:
        return graph

    def fake_features(point: tuple[float, float], dist: float, tags: dict[str, Any], name: str) -> gpd.GeoDataFrame | None:
        return None if name in failed else _empty_gdf()

    monkeypatch.setattr(cmp, "fetch_graph", fake_graph)
    monkeypatch.setattr(cmp, "fetch_features", fake_features)


def test_prepare_does_not_cache_when_layer_failed(
    monkeypatch: pytest.MonkeyPatch, cache_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _patch_prepare_inputs(monkeypatch, {FAILED_LAYER})
    layers = cmp.load_layers_config()

    bundle = cmp.prepare_render_data(POINT, DIST, layers)

    assert bundle["segments"]
    assert bundle["polygons"][FAILED_LAYER] is None
    assert _prepared_files(cache_dir) == []
    out = capsys.readouterr().out
    assert f"⚠ Could not fetch: {FAILED_LAYER}." in out
    assert "not cached" in out


def test_prepare_caches_when_layers_empty(
    monkeypatch: pytest.MonkeyPatch, cache_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _patch_prepare_inputs(monkeypatch, set())
    layers = cmp.load_layers_config()

    bundle = cmp.prepare_render_data(POINT, DIST, layers)

    assert bundle["segments"]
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
    monkeypatch.chdir(work)
    monkeypatch.setattr(time, "sleep", _no_sleep)

    graph: nx.MultiDiGraph = ox.load_graphml(GRAPH_FIXTURE)

    def fake_graph_from_point(point: tuple[float, float], **_kwargs: Any) -> nx.MultiDiGraph:
        return graph

    def fake_features_from_point(point: tuple[float, float], tags: dict[str, Any], dist: float) -> gpd.GeoDataFrame:
        if "leisure" in tags:  # the parks layer
            raise ConnectionError("network down")
        raise InsufficientResponseError("No matching features. Check query location, tags, and log.")

    monkeypatch.setattr(ox, "graph_from_point", fake_graph_from_point)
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
    themes = cmp.get_available_themes()
    assert len(list((work / "posters").glob("*.png"))) == len(themes)
    assert list(cache.glob(f"{cmp.PREPARED_CACHE_VERSION}_*.pkl")) == []
