"""render.native_poster: the native PNG renderer, its eligibility and its fallbacks to matplotlib.

The posters come from the Venice fixture bundle (prepared offline, as in
test_bundle). Tests that render natively skip without the extension; the
eligibility and fallback tests that fake the extension do not need it.
"""

import hashlib
import importlib.metadata
import json
import logging
import multiprocessing
import random
import socket
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, replace
from dataclasses import field as dataclass_field
from pathlib import Path
from types import ModuleType
from typing import Any, ClassVar, Literal, cast, override

import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox
import pytest
from matplotlib.backend_bases import GraphicsContextBase
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.collections import LineCollection
from matplotlib.contour import ContourSet
from matplotlib.figure import Figure
from matplotlib.path import Path as MplPath
from matplotlib.transforms import Bbox, IdentityTransform, Transform
from numpy.typing import NDArray
from PIL import Image
from pyproj import Transformer
from shapely.geometry import LineString

from maptoposter import config, fonts, parallel, prepare, road_classes
from maptoposter import layers as layers_lib
from maptoposter import themes as theme_lib
from maptoposter.bundle import bundle_arrays, read_bundle, write_bundle
from maptoposter.features import FeatureLayer
from maptoposter.fetch import osm
from maptoposter.options import RenderOptions
from maptoposter.prepare import PreparedData
from maptoposter.render import (
    bands,
    capture_cache,
    capture_template,
    cross_template,
    fades,
    map_geometry,
    native_poster,
    poster,
    roads,
    text_content,
    text_model,
)
from maptoposter.render import native as render_native
from maptoposter.render import terrain as render_terrain
from maptoposter.render.native_poster import UnsupportedDrawError
from maptoposter.road_classes import RoadTwins
from maptoposter.terrain import TerrainGrid
from maptoposter.themes import Theme

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_DIR = REPO_ROOT / "test" / "fixtures" / "venice"
SMALL_FIXTURE = REPO_ROOT / "test" / "fixtures" / "bundle" / "small.mtpb"
POINT = (45.4371908, 12.3345898)
DIST = 666.6666666666666
LOGGER = "maptoposter.render.native_poster"


def _no_network(*_a: object, **_k: object) -> list[tuple[Any, ...]]:
    raise socket.gaierror("network disabled in test_native_poster")


def _rail() -> gpd.GeoDataFrame:
    lon, lat = POINT[1], POINT[0]
    return gpd.GeoDataFrame(
        geometry=[LineString([(lon - 0.002, lat), (lon + 0.002, lat + 0.001)]), LineString([(lon, lat - 0.002), (lon, lat + 0.002)])],
        crs="EPSG:4326",
    )


@pytest.fixture(scope="module")
def venice(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """The Venice bundle file in a module cache dir, and its layers config (rail with a core stroke)."""
    return _venice_bundle(tmp_path_factory, POINT, DIST)


def _venice_bundle(
    tmp_path_factory: pytest.TempPathFactory, point: tuple[float, float], dist: float, without: Sequence[str] = ()
) -> dict[str, Any]:
    """A bundle of the Venice fixture data around point (the feature layers in without left empty): the venice fixture's dict."""
    cache_dir = tmp_path_factory.mktemp("native-cache")
    graph: nx.MultiDiGraph = ox.load_graphml(FIXTURE_DIR / "graph.graphml.gz")
    features = {p.stem: gpd.read_file(p) for p in sorted(FIXTURE_DIR.glob("*.gpkg"))}
    features["rail"] = _rail()
    for name in without:
        del features[name]
    # layers.json with a core stroke on rail (a second line collection of the same bundle lines).
    config_text = Path(layers_lib.LAYERS_CONFIG_FILE).read_text().replace('"core_key": "rail_core"', '"core_key": "road_motorway"')
    assert "road_motorway" in config_text
    layers_file = tmp_path_factory.mktemp("native-layers") / "layers.json"
    layers_file.write_text(config_text)

    def fake_features(point: tuple[float, float], dist: float, tags: dict[str, Any], name: str) -> FeatureLayer:
        return FeatureLayer.from_frame(features.get(name, gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")))

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(socket, "getaddrinfo", _no_network)
        mp.setattr(config, "CACHE_DIR", cache_dir)
        mp.setattr(osm, "fetch_streets", lambda point, dist: graph)
        mp.setattr(osm, "fetch_features", fake_features)
        mp.setattr(layers_lib, "LAYERS_CONFIG_FILE", str(layers_file))
        layers = layers_lib.load_layers_config()
        built = prepare.prepare_render_data(point, dist, layers)
    bundle_path = built.get("bundle_path")
    assert bundle_path is not None and Path(bundle_path).is_file()
    return {"cache": cache_dir, "layers": layers, "bundle": Path(bundle_path), "point": point, "dist": dist}


@pytest.fixture
def native() -> ModuleType:
    module: ModuleType = pytest.importorskip("maptoposter_native")
    if not hasattr(module, "render_poster_png"):
        pytest.skip("the installed extension has no render_poster_png (rebuild it)")
    return module


@pytest.fixture(autouse=True)
def _fresh_lookup(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Each test looks up the extension again (cached per process), with the switches unset."""
    monkeypatch.delenv(render_native.NATIVE_ENV, raising=False)
    monkeypatch.delenv(render_native.NATIVE_RENDER_ENV, raising=False)
    native_poster._native_render_poster_png.cache_clear()
    yield
    native_poster._native_render_poster_png.cache_clear()


@pytest.fixture(autouse=True)
def _fresh_capture_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each test starts with an empty capture cache and no capture templates or x-templates of its own: a capture of another test would skip the capture tested here."""
    captures = tmp_path / "captures"
    monkeypatch.setattr(capture_cache, "capture_path", lambda key: captures / f"{key}.mtpc")
    templates = tmp_path / "capture_templates"
    monkeypatch.setattr(capture_template, "template_path", lambda key: templates / f"{key}.mtpt")
    xtemplates = tmp_path / "capture_xtemplates"
    monkeypatch.setattr(cross_template, "xtemplate_path", lambda key: xtemplates / f"{key}.mtpx")


def _options(venice: dict[str, Any], **changes: Any) -> RenderOptions:
    # Small posters: 3 x 4 in at 100 dpi.
    options = RenderOptions(
        venice["point"], venice["dist"], "png", venice["layers"], city="Venice", country="Italy", width=3.0, height=4.0, dpi=100
    )
    return replace(options, **changes)


def _render(venice: dict[str, Any], out: Path, theme: str | Theme = "noir", **changes: Any) -> bytes:
    """render_poster of the Venice bundle (loaded from its file) to out; the file bytes."""
    loaded = theme_lib.load_theme(theme) if isinstance(theme, str) else theme
    poster.render_poster(read_bundle(venice["bundle"]), loaded, str(out), _options(venice, **changes))
    return out.read_bytes()


def _render_both(venice: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
                 theme: str | Theme = "noir", **changes: Any) -> tuple[bytes, bytes, str]:
    """The poster drawn natively (if eligible) and with MAPTOPOSTER_NATIVE_RENDER=0, and the native run's log."""
    with caplog.at_level(logging.DEBUG, logger=LOGGER), caplog.at_level(logging.DEBUG, logger="maptoposter.render.poster"):
        native_bytes = _render(venice, tmp_path / "native.png", theme, **changes)
    log = caplog.text
    monkeypatch.setenv(render_native.NATIVE_RENDER_ENV, "0")
    matplotlib_bytes = _render(venice, tmp_path / "matplotlib.png", theme, **changes)
    monkeypatch.delenv(render_native.NATIVE_RENDER_ENV)
    return native_bytes, matplotlib_bytes, log


# --- Eligibility ---------------------------------------------------------------


def _prepared_with(bundle: str | None) -> PreparedData:
    """Prepared data (the small fixture) that names bundle as its file, or no file."""
    prepared = read_bundle(SMALL_FIXTURE)
    if bundle is None:
        del prepared["bundle_path"]
    else:
        prepared["bundle_path"] = bundle
    return prepared


def _fake_extension(monkeypatch: pytest.MonkeyPatch, render: object | None) -> None:
    """native_module() returns a module whose render_poster_png is render (absent if None)."""
    module = ModuleType("maptoposter_native")
    if render is not None:
        setattr(module, "render_poster_png", render)  # noqa: B010 - ModuleType has no such attribute for the type checkers
    monkeypatch.setattr(native_poster, "native_module", lambda: module)


def _noop_render(*_args: object) -> None:
    pass


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"output_format": "svg"}, "format svg"),
        ({"output_format": "pdf"}, "format pdf"),
    ],
)
def test_unsupported_options_are_ineligible(
    venice: dict[str, Any], monkeypatch: pytest.MonkeyPatch, change: dict[str, Any], reason: str
) -> None:
    _fake_extension(monkeypatch, _noop_render)
    prepared, theme = _prepared_with(str(venice["bundle"])), theme_lib.load_theme("noir")
    assert native_poster.ineligible_reason(prepared, theme, _options(venice)) is None
    assert native_poster.ineligible_reason(prepared, theme, _options(venice, **change)) == reason


def test_eligibility_needs_the_extension_an_opaque_theme_and_a_bundle_file(
    venice: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    options, theme = _options(venice), theme_lib.load_theme("noir")
    prepared = _prepared_with(str(venice["bundle"]))
    monkeypatch.setattr(native_poster, "native_module", lambda: None)
    assert "not installed" in (native_poster.ineligible_reason(prepared, theme, options) or "")
    _fake_extension(monkeypatch, None)
    assert "without render_poster_png" in (native_poster.ineligible_reason(prepared, theme, options) or "")
    native_poster._native_render_poster_png.cache_clear()
    _fake_extension(monkeypatch, _noop_render)
    assert native_poster.ineligible_reason(prepared, theme, options) is None
    transparent: Theme = {**theme, "bg": "#00000080"}
    assert native_poster.ineligible_reason(prepared, transparent, options) == "theme background is not opaque"
    assert "not cached" in (native_poster.ineligible_reason(_prepared_with(None), theme, options) or "")
    missing = _prepared_with(str(tmp_path / "gone.mtpb"))
    assert "is missing" in (native_poster.ineligible_reason(missing, theme, options) or "")
    monkeypatch.setenv(render_native.NATIVE_RENDER_ENV, "0")
    assert native_poster.ineligible_reason(prepared, theme, options) == "MAPTOPOSTER_NATIVE_RENDER=0"


def test_native_env_zero_turns_off_the_renderer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(render_native.NATIVE_ENV, "0")
    assert native_poster._native_render_poster_png() is None


# --- Native posters: byte-identical to matplotlib's ------------------------------


@pytest.mark.parametrize(
    ("theme", "changes"),
    [
        ("noir", {}),
        ("terracotta", {}),
        ("forest", {"road_twins": "keep"}),
        ("noir", {"no_text": True}),
        # Cyrillic: in the default font (Roboto), and no letter spacing (not Latin).
        ("noir", {"display_city": "Венеция", "display_country": "Италия"}),
        ("blueprint", {"dpi": 150, "width": 4.0, "height": 3.0}),
    ],
    ids=["noir", "terracotta", "keep-twins", "no-text", "non-latin", "landscape-150dpi"],
)
def test_native_poster_is_byte_identical(
    native: ModuleType, venice: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture, theme: str, changes: dict[str, Any],
) -> None:
    native_bytes, matplotlib_bytes, log = _render_both(venice, tmp_path, monkeypatch, caplog, theme, **changes)
    assert "Native render: " in log and "map layers" in log, log
    assert native_bytes == matplotlib_bytes


def test_native_poster_has_every_map_layer(native: ModuleType, venice: dict[str, Any]) -> None:
    """The capture of the Venice poster: backgrounds, polygons, roads, rail and its core; fades, text, divider after."""
    fig, native_map = _figure(venice)
    capture = native_poster.capture(fig, "#000000", 100, native_map)
    kinds = [layer["geometry"]["kind"] for layer in _layers(capture)]
    assert kinds[:2] == ["path", "path"]
    assert {"polygons", "roads", "lines"} <= set(kinds)
    assert kinds.count("lines") == 2
    assert capture.extras[:8] == b"MTPSCENE"
    # Header: 2 fades, 4 texts (city, country, coordinates, attribution) and the divider.
    assert struct.unpack_from("<I", capture.extras, 28)[0] == 7


# --- --road-render separate: one path per road edge -----------------------------------


def _class_colored_theme() -> Theme:
    """noir with a distinct color per road class, one of them translucent (overlapping edges blend twice)."""
    return {
        **theme_lib.load_theme("noir"),
        "road_motorway": "#ff3030", "road_primary": "#30ff30", "road_secondary": "#3030ff",
        "road_tertiary": "#ffff30", "road_residential": "#30ffff80", "road_default": "#ff30ff",
    }


def test_separate_roads_are_eligible(venice: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_extension(monkeypatch, _noop_render)
    prepared, theme = _prepared_with(str(venice["bundle"])), theme_lib.load_theme("noir")
    for twins in ("keep", "drop"):
        options = _options(venice, road_render="separate", road_twins=twins)
        assert native_poster.ineligible_reason(prepared, theme, options) is None


@pytest.mark.parametrize(
    ("theme", "changes"),
    [
        ("noir", {}),
        ("noir", {"road_twins": "keep"}),
        ("class-colored", {"road_twins": "keep"}),
        ("class-colored", {}),
        ("blueprint", {"dpi": 150}),
    ],
    ids=["noir-drop", "noir-keep", "class-colors-keep", "class-colors-drop", "blueprint-150dpi"],
)
def test_native_separate_poster_is_byte_identical(
    native: ModuleType, venice: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture, theme: str, changes: dict[str, Any],
) -> None:
    loaded = _class_colored_theme() if theme == "class-colored" else theme
    native_bytes, matplotlib_bytes, log = _render_both(
        venice, tmp_path, monkeypatch, caplog, loaded, road_render="separate", **changes
    )
    assert "Native render: " in log and "map layers" in log, log
    assert native_bytes == matplotlib_bytes


def test_separate_capture_has_one_road_layer_with_the_class_strokes(native: ModuleType, venice: dict[str, Any]) -> None:
    """One roads_separate layer (a stand-in path) with one stroke and width per road class, in pixels."""
    fig, native_map = _figure(venice, road_render="separate", road_twins="keep")
    capture = native_poster.capture(fig, "#000000", 100, native_map)
    assert capture.layout["version"] == native_poster.LAYOUT_VERSION == 3
    road_layers = [layer for layer in _layers(capture) if layer["geometry"]["kind"].startswith("roads")]
    assert len(road_layers) == 1
    geometry = road_layers[0]["geometry"]
    assert geometry["kind"] == "roads_separate" and geometry["twins"] == "keep"
    colors, widths = roads._separate_class_styles(theme_lib.load_theme("noir"), 3.0 / 12.0, "keep")
    assert geometry["strokes"] == colors.tolist()
    assert geometry["stroke_widths"] == [w * 100 / 72 for w in widths.tolist()]


def _odd_edges_bundle(venice: dict[str, Any], tmp_path: Path) -> PreparedData:
    """
    The Venice bundle with odd road edges first: 0 and 1 points, NaN vertices.

    The odd edges reuse vertices of the first real edges (so they are on the
    map), in every road class, twins and not.
    """
    prepared = read_bundle(venice["bundle"])
    arrays, meta = bundle_arrays(prepared)
    coords, offsets = prepared["road_coords"], prepared["road_offsets"]
    base = np.asarray(coords[: offsets[min(6, len(offsets) - 1)]], dtype=np.float64)
    assert len(base) >= 6
    nan = np.array([np.nan, np.nan])
    odd = [
        base[:0],  # no points
        base[:1],  # one point
        np.vstack([base[:2], nan, base[2:5]]),  # a NaN inside: two strokes
        np.vstack([nan, base[:4]]),  # a NaN first
        np.vstack([base[:3], nan]),  # a NaN last
        np.vstack([nan, nan]),  # only NaNs
        np.vstack([base[:1], [base[1][0], np.nan], base[2:4]]),  # one NaN coordinate
        np.vstack([base[:1], nan, base[1:2]]),  # two single points split by a NaN
    ]
    odd_offsets = np.concatenate([[0], np.cumsum([len(e) for e in odd])]).astype(np.int64)
    arrays["road_coords"] = np.vstack([*odd, coords])
    arrays["road_offsets"] = np.concatenate([odd_offsets, offsets[1:] + odd_offsets[-1]]).astype(np.int64)
    arrays["road_classes"] = np.concatenate([np.arange(len(odd)) % 6, prepared["road_classes"]]).astype(np.uint8)
    arrays["road_twins"] = np.concatenate([np.arange(len(odd)) % 3 == 2, prepared["road_twins"]])
    path = tmp_path / "odd.mtpb"
    with path.open("wb") as f:
        write_bundle(f, arrays, meta)
    return read_bundle(path)


@pytest.mark.parametrize("twins", ["keep", "drop"])
def test_native_separate_roads_with_odd_edges_are_byte_identical(
    native: ModuleType, venice: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture, twins: str,
) -> None:
    """Edges of 0 and 1 points draw nothing; NaN vertices break an edge as Agg breaks it."""
    theme = _class_colored_theme()
    options = _options(venice, road_render="separate", road_twins=twins)
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        poster.render_poster(_odd_edges_bundle(venice, tmp_path), theme, str(tmp_path / "native.png"), options)
    assert "Native render: " in caplog.text and "map layers" in caplog.text, caplog.text
    monkeypatch.setenv(render_native.NATIVE_RENDER_ENV, "0")
    poster.render_poster(_odd_edges_bundle(venice, tmp_path), theme, str(tmp_path / "matplotlib.png"), options)
    assert (tmp_path / "native.png").read_bytes() == (tmp_path / "matplotlib.png").read_bytes()


@pytest.mark.parametrize("twins", ["keep", "drop"])
def test_a_failing_native_separate_render_falls_back_with_a_warning(
    venice: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
    twins: str,
) -> None:
    """The extension raising: a warning, and matplotlib draws the same poster (the stand-in edges filled in)."""
    theme = _class_colored_theme()
    monkeypatch.setenv(render_native.NATIVE_RENDER_ENV, "0")
    reference = _render(venice, tmp_path / "reference.png", theme, road_render="separate", road_twins=twins)
    monkeypatch.delenv(render_native.NATIVE_RENDER_ENV)
    layouts: list[str] = []

    def failing(bundle_path: str, layout_json: str, *_args: object) -> None:
        layouts.append(layout_json)
        raise RuntimeError("renderer exploded")

    _fake_extension(monkeypatch, failing)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert _render(venice, tmp_path / "fallback.png", theme, road_render="separate", road_twins=twins) == reference
    assert len(layouts) == 1 and '"kind": "roads_separate"' in layouts[0]
    assert "Native render failed (RuntimeError: renderer exploded); drawing with matplotlib" in caplog.text


@pytest.mark.parametrize("twins", ["keep", "drop"])
def test_separate_stand_in_is_filled_as_without_defer_paths(venice: dict[str, Any], twins: RoadTwins) -> None:
    """_fill_separate_road_paths gives the stand-in the segments, colors and widths of the collection without defer_paths."""
    prepared, theme = read_bundle(venice["bundle"]), _class_colored_theme()
    collections: list[LineCollection] = []
    for defer in (False, True):
        ax = Figure().add_subplot()
        added = roads._add_road_artists(ax, prepared, theme, 0.5, "separate", twins, defer_paths=defer)
        assert [label for label, _ in added] == ([roads.SEPARATE_ROADS] if defer else [])
        if defer:
            stand_in = added[0][1]
            assert [len(np.asarray(p.vertices)) for p in stand_in.get_paths()] == [0]
            assert len(stand_in.get_edgecolor()) == np.size(stand_in.get_linewidth()) == 6
            roads._fill_separate_road_paths(prepared, theme, 0.5, twins, stand_in)
        (collection,) = ax.collections
        assert isinstance(collection, LineCollection)
        collections.append(collection)
    real, filled = collections
    assert len(real.get_paths()) == len(filled.get_paths()) > 0
    for a, b in zip(real.get_paths(), filled.get_paths(), strict=True):
        np.testing.assert_array_equal(a.vertices, b.vertices)
        assert a.codes is None and b.codes is None
    np.testing.assert_array_equal(real.get_edgecolor(), filled.get_edgecolor())
    np.testing.assert_array_equal(real.get_linewidth(), filled.get_linewidth())
    np.testing.assert_array_equal(real.get_facecolor(), filled.get_facecolor())
    assert real.get_linestyle() == filled.get_linestyle()


def test_capture_refuses_a_separate_stand_in_without_class_styles(venice: dict[str, Any]) -> None:
    fig, native_map = _figure(venice, road_render="separate")
    (stand_in,) = [
        c for c in fig.axes[0].collections
        if (layer := native_map.layers.get(id(c.get_paths()))) is not None and layer.geometry["kind"] == "roads_separate"
    ]
    stand_in.set_color("#ffffff")
    with pytest.raises(UnsupportedDrawError, match="one edge color and line width per road class"):
        native_poster.capture(fig, "#000000", 100, native_map)


# --- --topo: hillshade and contours ------------------------------------------------


def _terrain(venice: dict[str, Any], peak: float = 180.0, span: float = 1.3, shape: tuple[int, int] = (50, 40)) -> TerrainGrid:
    """
    A synthetic terrain grid around the Venice map centre, span x DIST to each side (no tiles).

    Hills up to peak metres and a sea corner (< 0 m: flat in the hillshade, no contours).
    """
    crs = read_bundle(venice["bundle"])["crs"]
    cx, cy = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(POINT[1], POINT[0])
    ny, nx = shape
    x = np.linspace(cx - span * DIST, cx + span * DIST, nx)
    y = np.linspace(cy - span * DIST, cy + span * DIST, ny)
    gx, gy = np.meshgrid(np.linspace(0.0, 3.0, nx), np.linspace(0.0, 2.0, ny))
    elevation = (peak / 2) * (1 + np.sin(2.1 * gx) * np.cos(1.7 * gy)) - 25.0 * np.exp(-((gx - 3) ** 2 + gy**2))
    return TerrainGrid(elevation.astype(np.float32), x, y, zoom=12)


def _colored_theme() -> Theme:
    """noir with its own contour and hillshade colors (contours at alpha 1)."""
    return {**theme_lib.load_theme("noir"), "contour": "#3fa34d", "hillshade": "#d0b080"}


def test_topo_is_eligible(venice: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_extension(monkeypatch, _noop_render)
    prepared, theme = _prepared_with(str(venice["bundle"])), theme_lib.load_theme("noir")
    assert native_poster.ineligible_reason(prepared, theme, _options(venice, terrain_grid=_terrain(venice))) is None


@pytest.mark.parametrize(
    ("theme", "changes"),
    [
        ("noir", {}),
        ("terracotta", {"contour_interval": 10.0}),
        ("colored", {"dpi": 150}),
        # A flat grid: the hillshade alone (no contour levels).
        ("blueprint", {"peak": 0.0}),
    ],
    ids=["noir", "terracotta-10m", "contour-and-hillshade-colors-150dpi", "flat-no-contours"],
)
def test_native_topo_poster_is_byte_identical(
    native: ModuleType, venice: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture, theme: str, changes: dict[str, Any],
) -> None:
    peak = changes.pop("peak", 180.0)
    loaded = _colored_theme() if theme == "colored" else theme
    native_bytes, matplotlib_bytes, log = _render_both(
        venice, tmp_path, monkeypatch, caplog, loaded, terrain_grid=_terrain(venice, peak), **changes
    )
    assert "Native render: " in log and "map layers" in log, log
    assert native_bytes == matplotlib_bytes


def test_topo_capture_puts_the_hillshade_below_the_map_layers(native: ModuleType, venice: dict[str, Any]) -> None:
    """The hillshade record comes right after the two backgrounds; the contours are PATH records before the roads."""
    fig, native_map = _figure(venice, terrain_grid=_terrain(venice))
    capture = native_poster.capture(fig, "#000000", 100, native_map)
    layers = _layers(capture)
    kinds = [layer["geometry"]["kind"] for layer in layers]
    at = capture.layout["extras_at"]
    assert isinstance(at, list) and capture.layout["version"] == native_poster.LAYOUT_VERSION
    tags = _record_tags(capture.extras)
    assert len(tags) == len(at)
    assert tags[0] == 5 and at[0] == 2 and kinds[:2] == ["path", "path"]
    # Contours: PATH records after the polygon layers and before the first road layer.
    first_road = kinds.index("roads")
    contour_at = [a for tag, a in zip(tags, at, strict=True) if tag == 1 and a < len(layers)]
    assert contour_at and set(contour_at) == {first_road}
    assert all(kind == "polygons" for kind in kinds[2:first_road])
    # Everything after the map (fades, text, divider) stays after every layer.
    assert at[-1] == len(layers)


def _route(points: int, lat_span: float, lon_span: float, phase: float = 0.0) -> NDArray[np.float64]:
    """A wavy (lat, lon) route of points points around POINT; spans in degrees."""
    t = np.linspace(-1.0, 1.0, points)
    return np.column_stack((POINT[0] + lat_span * t, POINT[1] + lon_span * np.sin(3.0 * t + phase)))


def test_gpx_is_eligible(venice: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_extension(monkeypatch, _noop_render)
    prepared, theme = _prepared_with(str(venice["bundle"])), theme_lib.load_theme("noir")
    assert native_poster.ineligible_reason(prepared, theme, _options(venice, routes=[_route(50, 0.004, 0.004)])) is None


@pytest.mark.parametrize(
    ("theme", "routes", "changes"),
    [
        ("noir", [_route(200, 0.004, 0.004)], {}),
        # Two routes, one far past the map edge (clipped), at 150 dpi.
        ("terracotta", [_route(200, 0.004, 0.004), _route(300, 0.05, 0.05, 1.0)], {"dpi": 150}),
        # One point (Agg draws nothing) and two points.
        ("blueprint", [_route(1, 0.0, 0.0), _route(2, 0.003, 0.0)], {}),
        # With --topo: the routes are drawn after the contours and the map.
        ("noir", [_route(120, 0.004, 0.002)], {"topo": True}),
    ],
    ids=["one-route", "two-routes-clipped-150dpi", "one-and-two-points", "with-topo"],
)
def test_native_gpx_poster_is_byte_identical(
    native: ModuleType, venice: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture, theme: str, routes: list[NDArray[np.float64]], changes: dict[str, Any],
) -> None:
    if changes.pop("topo", False):
        changes["terrain_grid"] = _terrain(venice)
    native_bytes, matplotlib_bytes, log = _render_both(venice, tmp_path, monkeypatch, caplog, theme, routes=routes, **changes)
    assert "Native render: " in log and "map layers" in log, log
    assert native_bytes == matplotlib_bytes


def test_gpx_capture_puts_the_routes_after_the_map_and_before_the_fades(native: ModuleType, venice: dict[str, Any]) -> None:
    """One PATH record per route, after every map layer and before the first FADE record."""
    routes = [_route(100, 0.004, 0.004), _route(80, 0.003, 0.002, 0.5)]
    fig, native_map = _figure(venice, routes=routes)
    capture = native_poster.capture(fig, "#000000", 100, native_map)
    layers = _layers(capture)
    tags = _record_tags(capture.extras)
    at = capture.layout["extras_at"]
    assert isinstance(at, list) and len(tags) == len(at)
    first_fade = tags.index(3)
    assert tags[first_fade - len(routes):first_fade] == [1] * len(routes)
    assert all(a == len(layers) for a in at[first_fade - len(routes):])


def test_unsupported_contours_fall_back_quietly(
    native: ModuleType, venice: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Contours the capture cannot describe (here dashed) send the --topo poster to matplotlib, without a warning."""
    add_terrain_artists = render_terrain._add_terrain_artists

    def dashed(*args: Any, **kwargs: Any) -> ContourSet | None:
        contours = add_terrain_artists(*args, **kwargs)
        assert contours is not None
        contours.set_linestyle("--")
        return contours

    monkeypatch.setattr(poster, "_add_terrain_artists", dashed)
    native_bytes, matplotlib_bytes, log = _render_both(venice, tmp_path, monkeypatch, caplog, terrain_grid=_terrain(venice))
    assert "Native render: not supported (dashed strokes are not supported); drawing with matplotlib" in log
    assert "⚠" not in log
    assert native_bytes == matplotlib_bytes


def test_a_failing_native_topo_render_falls_back_with_a_warning(
    venice: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    grid = _terrain(venice)
    monkeypatch.setenv(render_native.NATIVE_RENDER_ENV, "0")
    reference = _render(venice, tmp_path / "reference.png", terrain_grid=grid)
    monkeypatch.delenv(render_native.NATIVE_RENDER_ENV)
    extras: list[bytes] = []

    def failing(bundle_path: str, layout_json: str, extra_records: bytes, *_args: object) -> None:
        extras.append(extra_records)
        raise ValueError("invalid extra records: hillshade")

    _fake_extension(monkeypatch, failing)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert _render(venice, tmp_path / "fallback.png", terrain_grid=grid) == reference
    assert len(extras) == 1 and 5 in _record_tags(extras[0])
    assert "Native render failed (ValueError: invalid extra records: hillshade); drawing with matplotlib" in caplog.text


def test_native_hillshade_over_transparent_pixels_is_an_error(
    native: ModuleType, venice: dict[str, Any], tmp_path: Path
) -> None:
    """matplotlib blends the hillshade only over opaque pixels: without the backgrounds the render fails."""
    fig, native_map = _figure(venice, terrain_grid=_terrain(venice))
    capture = native_poster.capture(fig, "#000000", 100, native_map)
    layout = dict(capture.layout)
    layers = _layers(capture)
    at = capture.layout["extras_at"]
    assert isinstance(at, list)
    layout["layers"] = layers[2:]
    layout["extras_at"] = [max(a - 2, 0) for a in at]
    out = tmp_path / "out.png"
    with pytest.raises(RuntimeError, match="hillshade over a pixel that is not opaque"):
        native.render_poster_png(str(venice["bundle"]), json.dumps(layout), capture.extras, str(out), None, 1, 1)
    assert not out.exists()


# --- Fallbacks -------------------------------------------------------------------


def _reference(venice: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> bytes:
    monkeypatch.setenv(render_native.NATIVE_RENDER_ENV, "0")
    data = _render(venice, tmp_path / "reference.png")
    monkeypatch.delenv(render_native.NATIVE_RENDER_ENV)
    return data


def test_a_failing_native_render_falls_back_to_matplotlib(
    venice: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The extension raising: a warning, and matplotlib draws the same poster (the deferred paths filled in)."""
    reference = _reference(venice, tmp_path, monkeypatch)
    calls: list[str] = []

    def failing(bundle_path: str, layout_json: str, extras: bytes, out_path: str, *_args: object) -> None:
        calls.append(bundle_path)
        raise RuntimeError("renderer exploded")

    _fake_extension(monkeypatch, failing)
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        assert _render(venice, tmp_path / "fallback.png") == reference
    assert calls == [str(venice["bundle"])]
    assert "Native render failed (RuntimeError: renderer exploded); drawing with matplotlib" in caplog.text


def test_an_invalid_bundle_file_is_a_value_error_and_falls_back(
    native: ModuleType, venice: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A bundle file the Rust reader refuses: ValueError from the extension, then matplotlib."""
    reference = _reference(venice, tmp_path, monkeypatch)
    prepared = read_bundle(venice["bundle"])
    broken = tmp_path / "broken.mtpb"
    broken.write_bytes(b"not a bundle" * 10)
    prepared["bundle_path"] = str(broken)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        poster.render_poster(prepared, theme_lib.load_theme("noir"), str(tmp_path / "out.png"), _options(venice))
    assert "Native render failed (ValueError: invalid bundle" in caplog.text
    assert (tmp_path / "out.png").read_bytes() == reference


def test_an_unsupported_drawing_falls_back_quietly(
    native: ModuleType, venice: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    reference = _reference(venice, tmp_path, monkeypatch)

    def unsupported(self: object, fade: object) -> None:
        raise UnsupportedDrawError("test fade")

    monkeypatch.setattr(native_poster._CaptureRenderer, "record_fade", unsupported)
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        assert _render(venice, tmp_path / "out.png") == reference
    assert "Native render: not supported (test fade); drawing with matplotlib" in caplog.text
    assert "⚠" not in caplog.text


def test_an_error_in_the_capture_falls_back_with_a_warning(
    native: ModuleType, venice: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    reference = _reference(venice, tmp_path, monkeypatch)

    def broken(self: object, *args: object) -> None:
        raise KeyError("capture bug")

    monkeypatch.setattr(native_poster._CaptureRenderer, "path_collection", broken)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert _render(venice, tmp_path / "out.png") == reference
    assert "Native render failed (KeyError" in caplog.text


@pytest.mark.parametrize(
    ("layout", "extras", "error", "message"),
    [
        ("{", b"", ValueError, "invalid layout"),
        ('{"format": "maptoposter-layout", "version": 1, "width": 4, "height": 4, "dpi": 72, "layers": []}',
         b"MTPSCENE", ValueError, "invalid extra records"),
    ],
)
def test_native_bad_inputs_raise(
    native: ModuleType, venice: dict[str, Any], tmp_path: Path, layout: str, extras: bytes,
    error: type[Exception], message: str,
) -> None:
    out = tmp_path / "out.png"
    with pytest.raises(error, match=message):
        native.render_poster_png(str(venice["bundle"]), layout, extras, str(out), None, 1, 1)
    assert not out.exists()


def test_native_missing_files_raise_os_error(native: ModuleType, venice: dict[str, Any], tmp_path: Path) -> None:
    fig, native_map = _figure(venice)
    capture = native_poster.capture(fig, "#000000", 100, native_map)
    layout = json.dumps(capture.layout)
    with pytest.raises(OSError, match="cannot read the bundle"):
        native.render_poster_png(str(tmp_path / "missing.mtpb"), layout, capture.extras, str(tmp_path / "a.png"), None, 1, 1)
    with pytest.raises(OSError, match="cannot write the PNG"):
        native.render_poster_png(str(venice["bundle"]), layout, capture.extras, str(tmp_path / "no/dir.png"), None, 1, 1)
    with pytest.raises(ValueError, match="at least 1"):
        native.render_poster_png(str(venice["bundle"]), layout, capture.extras, str(tmp_path / "b.png"), None, 0, 1)


# --- --all-themes worker -----------------------------------------------------------


def _worker_render(cache_dir: str, theme: Theme, key: str, out: str, options: RenderOptions) -> tuple[bool, int]:
    """In a spawned worker: parallel._render_worker; whether it drew natively, and its render thread count."""
    config.CACHE_DIR = Path(cache_dir)
    used: list[bool] = []
    save_png = native_poster.save_png

    def spy(*args: Any) -> bool:
        used.append(save_png(*args))
        return used[-1]

    setattr(native_poster, "save_png", spy)  # noqa: B010 - a spy of another signature
    parallel._render_worker(theme, key, out, options)
    return used == [True], render_native.render_threads()


def test_all_themes_worker_draws_natively_on_one_thread(
    native: ModuleType, venice: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    theme = theme_lib.load_theme("neon_cyberpunk")
    key = venice["bundle"].stem
    options = _options(venice)
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
        drew, threads = pool.submit(_worker_render, str(venice["cache"]), theme, key, str(tmp_path / "w.png"), options).result()
    assert (drew, threads) == (True, 1)
    monkeypatch.setenv(render_native.NATIVE_RENDER_ENV, "0")
    poster.render_poster(read_bundle(venice["bundle"]), theme, str(tmp_path / "m.png"), options)
    assert (tmp_path / "w.png").read_bytes() == (tmp_path / "m.png").read_bytes()


# --- --all-themes in one process (parallel.render_all_themes) ------------------------

ALL_THEMES = ("noir", "terracotta", "forest", "blueprint", "neon_cyberpunk")


@dataclass(slots=True)
class _RenderSpy:
    """Wraps the extension's render_poster_png: records each call's thread, thread counts and output; can fail or wait."""

    real: Callable[..., None]
    fail_for: str | None = None
    delay: float = 0.0
    gate: threading.Event | None = None
    calls: list[tuple[str, int, int, str]] = dataclass_field(default_factory=list)
    finished: int = 0
    lock: threading.Lock = dataclass_field(default_factory=threading.Lock)

    def __call__(self, bundle_path: str, layout_json: str, extras: bytes, out_path: str, software: bytes | None,
                 threads: int, png_threads: int) -> None:
        with self.lock:
            self.calls.append((threading.current_thread().name, threads, png_threads, out_path))
        if self.gate is not None:
            self.gate.wait()
        time.sleep(self.delay)
        if out_path == self.fail_for:
            raise RuntimeError("renderer exploded")
        self.real(bundle_path, layout_json, extras, out_path, software, threads, png_threads)
        with self.lock:
            self.finished += 1


def _spy_render(monkeypatch: pytest.MonkeyPatch, native: ModuleType, **kwargs: Any) -> _RenderSpy:
    spy = _RenderSpy(native.render_poster_png, **kwargs)
    _fake_extension(monkeypatch, spy)
    return spy


@pytest.fixture
def venice_cache(venice: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> str:
    """The Venice bundle's cache key, its cache dir set for this process and spawned workers; a fresh bundle memo."""
    monkeypatch.setattr(config, "CACHE_DIR", venice["cache"])
    monkeypatch.setenv("CACHE_DIR", str(venice["cache"]))
    monkeypatch.setattr(parallel, "_PREPARED_CACHE_MEMO", {})
    key: str = venice["bundle"].stem
    return key


def _jobs(tmp_path: Path, themes: Sequence[str | Theme], prefix: str = "all") -> list[parallel.ThemeJob]:
    jobs = []
    for i, theme in enumerate(themes):
        loaded = theme_lib.load_theme(theme) if isinstance(theme, str) else theme
        jobs.append(parallel.ThemeJob(loaded, str(tmp_path / f"{prefix}-{i}.png")))
    return jobs


def _matplotlib_posters(venice: dict[str, Any], monkeypatch: pytest.MonkeyPatch, jobs: Sequence[parallel.ThemeJob],
                        options: RenderOptions) -> list[bytes]:
    """The posters of jobs drawn one by one by matplotlib (MAPTOPOSTER_NATIVE_RENDER=0), in job order."""
    with monkeypatch.context() as mp:
        mp.setenv(render_native.NATIVE_RENDER_ENV, "0")
        posters = []
        for i, job in enumerate(jobs):
            out = Path(job.output_file).with_name(f"reference-{i}.png")
            poster.render_poster(read_bundle(venice["bundle"]), job.theme, str(out), options)
            posters.append(out.read_bytes())
    return posters


class _NoProcessPool:
    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise AssertionError("the process pool is not used for native posters")


def test_all_themes_renders_native_posters_on_threads_of_this_process(
    native: ModuleType, venice: dict[str, Any], venice_cache: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every poster native, rendered on the render threads (one thread each), no process pool; same bytes as matplotlib."""
    spy = _spy_render(monkeypatch, native)
    monkeypatch.setattr(parallel, "ProcessPoolExecutor", _NoProcessPool)
    jobs, options = _jobs(tmp_path, ALL_THEMES), _options(venice)
    done = list(parallel.render_all_themes(venice_cache, jobs, options, verbose=False))
    assert sorted(done) == sorted(job.output_file for job in jobs)
    assert sorted(out for _, _, _, out in spy.calls) == sorted(done)
    per_poster = (parallel.NATIVE_THREADS_PER_POSTER, parallel.NATIVE_PNG_THREADS_PER_POSTER)
    assert all(name.startswith("maptoposter-render") and (threads, png_threads) == per_poster
               for name, threads, png_threads, _ in spy.calls), spy.calls
    want = _matplotlib_posters(venice, monkeypatch, jobs, options)
    assert [Path(job.output_file).read_bytes() for job in jobs] == want


def test_all_themes_is_byte_identical_to_the_sequential_native_render(
    native: ModuleType, venice: dict[str, Any], venice_cache: str, tmp_path: Path
) -> None:
    jobs, options = _jobs(tmp_path, ALL_THEMES), _options(venice, road_render="separate")
    list(parallel.render_all_themes(venice_cache, jobs, options, verbose=False))
    for i, job in enumerate(jobs):
        sequential = tmp_path / f"sequential-{i}.png"
        poster.render_poster(read_bundle(venice["bundle"]), job.theme, str(sequential), options)
        assert Path(job.output_file).read_bytes() == sequential.read_bytes(), job.theme["name"]


class _RecordingProcessPool(ProcessPoolExecutor):
    """A spawn ProcessPoolExecutor that records the output file of each submitted render."""

    submitted: ClassVar[list[str]] = []

    def __init__(
        self, max_workers: int | None = None, *, initializer: Callable[[bool], None], initargs: tuple[bool]
    ) -> None:
        super().__init__(
            max_workers, mp_context=multiprocessing.get_context("spawn"), initializer=initializer, initargs=initargs
        )

    @override
    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Future[Any]:
        _RecordingProcessPool.submitted.append(args[2])
        return super().submit(fn, *args, **kwargs)


def test_all_themes_sends_ineligible_posters_to_the_process_pool(
    native: ModuleType, venice: dict[str, Any], venice_cache: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A theme with a translucent background goes to the process pool, the others are rendered here; same bytes."""
    spy = _spy_render(monkeypatch, native)
    monkeypatch.setattr(_RecordingProcessPool, "submitted", [])
    monkeypatch.setattr(parallel, "ProcessPoolExecutor", _RecordingProcessPool)
    translucent: Theme = {**theme_lib.load_theme("noir"), "bg": "#20304080"}
    jobs, options = _jobs(tmp_path, ["terracotta", translucent, "forest"]), _options(venice)
    done = list(parallel.render_all_themes(venice_cache, jobs, options, verbose=False))
    assert sorted(done) == sorted(job.output_file for job in jobs)
    assert _RecordingProcessPool.submitted == [jobs[1].output_file]
    assert sorted(out for _, _, _, out in spy.calls) == sorted([jobs[0].output_file, jobs[2].output_file])
    want = _matplotlib_posters(venice, monkeypatch, jobs, options)
    assert [Path(job.output_file).read_bytes() for job in jobs] == want


def test_all_themes_svg_uses_only_the_process_pool(
    venice: dict[str, Any], venice_cache: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No native poster (SVG): every theme goes to the process pool, as before, and no render thread is started."""
    monkeypatch.setattr(_RecordingProcessPool, "submitted", [])
    monkeypatch.setattr(parallel, "ProcessPoolExecutor", _RecordingProcessPool)

    def no_threads(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("no render threads without native posters")

    monkeypatch.setattr(parallel, "ThreadPoolExecutor", no_threads)
    jobs = [parallel.ThemeJob(job.theme, job.output_file.replace(".png", ".svg")) for job in _jobs(tmp_path, ("noir", "forest"))]
    done = list(parallel.render_all_themes(venice_cache, jobs, _options(venice, output_format="svg"), verbose=False))
    assert sorted(done) == sorted(_RecordingProcessPool.submitted) == sorted(job.output_file for job in jobs)
    assert all(Path(job.output_file).read_bytes().lstrip().startswith(b"<?xml") for job in jobs)


def test_all_themes_native_error_falls_back_for_that_theme_only(
    native: ModuleType, venice: dict[str, Any], venice_cache: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    jobs, options = _jobs(tmp_path, ALL_THEMES), _options(venice)
    spy = _spy_render(monkeypatch, native, fail_for=jobs[2].output_file)
    with caplog.at_level(logging.DEBUG, logger=LOGGER), caplog.at_level(logging.DEBUG, logger="maptoposter.render.poster"):
        done = list(parallel.render_all_themes(venice_cache, jobs, options, verbose=False))
    assert sorted(done) == sorted(job.output_file for job in jobs)
    assert len(spy.calls) == len(jobs)
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings == ["⚠ Native render failed (RuntimeError: renderer exploded); drawing with matplotlib"]
    assert caplog.text.count("map layers") == len(jobs) - 1  # the debug line of each native success
    assert caplog.text.count("✓ Done! Poster saved as") == len(jobs)
    want = _matplotlib_posters(venice, monkeypatch, jobs, options)
    assert [Path(job.output_file).read_bytes() for job in jobs] == want


def test_render_workers_share_the_cpus() -> None:
    per = parallel.NATIVE_THREADS_PER_POSTER
    assert parallel._render_workers(8 * per) == 8
    assert parallel._render_workers(per + 1) == 1
    assert parallel._render_workers(1) == 1


def test_all_themes_holds_a_bounded_number_of_captures(
    native: ModuleType, venice: dict[str, Any], venice_cache: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On one thread, the main thread stops capturing at 1 + QUEUED_CAPTURES unfinished captures."""
    monkeypatch.setattr(bands, "thread_count", lambda: 1)
    # Renders wait until the main thread first waits for one: until then, no render finishes.
    gate = threading.Event()
    spy = _spy_render(monkeypatch, native, gate=gate)
    in_flight: list[int] = []
    real_render_poster = poster.render_poster
    real_completed = parallel._completed

    def counting(*args: Any, **kwargs: Any) -> capture_cache.NativeJob | None:
        job = real_render_poster(*args, **kwargs)
        with spy.lock:
            # Captures made (this one included) minus renders finished.
            in_flight.append(len(in_flight) + 1 - spy.finished)
        return job

    def gated(pending: dict[Future[str], capture_cache.NativeJob | None], block: bool) -> Iterator[str]:
        if block:
            gate.set()
        yield from real_completed(pending, block)

    monkeypatch.setattr(parallel, "render_poster", counting)
    monkeypatch.setattr(parallel, "_completed", gated)
    jobs = _jobs(tmp_path, ALL_THEMES * 2)
    assert len(list(parallel.render_all_themes(venice_cache, jobs, _options(venice), verbose=False))) == len(jobs)
    assert max(in_flight) == 1 + parallel.QUEUED_CAPTURES, in_flight
    assert in_flight[: 1 + parallel.QUEUED_CAPTURES] == list(range(1, 2 + parallel.QUEUED_CAPTURES)), in_flight


def _render_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name.startswith("maptoposter-render")]


def test_all_themes_error_stops_cleanly(
    native: ModuleType, venice: dict[str, Any], venice_cache: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A theme that raises: the error comes out, queued renders are cancelled, no render thread is left, no hang."""
    monkeypatch.setattr(bands, "thread_count", lambda: 1)
    spy = _spy_render(monkeypatch, native, delay=0.05)
    real_render_poster = poster.render_poster
    jobs = _jobs(tmp_path, ALL_THEMES)

    def raising(prepared: PreparedData, theme: Theme, output_file: str, options: RenderOptions, **kwargs: Any) -> capture_cache.NativeJob | None:
        if output_file == jobs[3].output_file:
            raise ValueError("bad theme")
        return real_render_poster(prepared, theme, output_file, options, **kwargs)

    monkeypatch.setattr(parallel, "render_poster", raising)
    result: list[BaseException | None] = []

    def run() -> None:
        try:
            list(parallel.render_all_themes(venice_cache, jobs, _options(venice), verbose=False))
            result.append(None)
        except BaseException as e:  # noqa: BLE001 - the test inspects it.
            result.append(e)

    runner = threading.Thread(target=run)
    runner.start()
    runner.join(timeout=60)
    assert not runner.is_alive(), "render_all_themes hung after an error"
    assert len(result) == 1 and isinstance(result[0], ValueError) and str(result[0]) == "bad theme"
    # Captured before the error: themes 0-2; on one thread, at most the running one finishes after it.
    assert len(spy.calls) <= 3
    assert not _render_threads()


def test_all_themes_stopped_by_the_caller_does_not_hang(
    native: ModuleType, venice: dict[str, Any], venice_cache: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Closing the iteration early (as a KeyboardInterrupt in the caller's loop does) waits for running renders and returns."""
    monkeypatch.setattr(bands, "thread_count", lambda: 1)
    _spy_render(monkeypatch, native, delay=0.05)
    renders = parallel.render_all_themes(venice_cache, _jobs(tmp_path, ALL_THEMES), _options(venice), verbose=False)
    next(renders)
    renders.close()
    assert not _render_threads()


# --- Deferred road and line geometry -----------------------------------------------


def test_combined_road_classes_are_those_of_the_paths() -> None:
    rng = np.random.default_rng(3)
    for _ in range(20):
        lengths = rng.integers(0, 4, rng.integers(0, 30))
        offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
        coords = rng.random((int(offsets[-1]), 2))
        classes = rng.integers(0, 6, len(lengths)).astype(np.uint8)
        edges = rng.random(len(lengths)) < 0.7
        want = [c for c, _ in roads._combined_road_paths(coords, offsets, classes, edges)]
        assert road_classes._combined_road_classes(offsets, classes, edges) == want


# --- Private matplotlib API guard ---------------------------------------------------


def _layers(capture: native_poster.Capture) -> list[dict[str, Any]]:
    layers = capture.layout["layers"]
    assert isinstance(layers, list)
    return layers


def _record_tags(extras: bytes) -> list[int]:
    """The record tags of a scene (FORMAT.md), in order."""
    count = struct.unpack_from("<I", extras, 28)[0]
    pos = 32
    (name_len,) = struct.unpack_from("<I", extras, pos)
    pos += 4 + name_len
    tags = []
    for _ in range(count):
        tag, _sub, _layer, length = struct.unpack_from("<BBHI", extras, pos)
        tags.append(tag)
        pos += 8 + length
    assert pos == len(extras)
    return tags


def _figure(venice: dict[str, Any], **changes: Any) -> tuple[Figure, native_poster.NativeMap]:
    """The Venice poster figure as render_poster builds it for the native renderer, and its NativeMap."""
    built: dict[str, Any] = {}
    save = poster._save_poster

    def keep(fig: Figure, *args: Any, **_kwargs: Any) -> None:
        built["fig"], built["native"] = fig, args[-1]

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(poster, "_save_poster", keep)
        _fake = native_poster._native_render_poster_png() or _noop_render
        mp.setattr(native_poster, "_native_render_poster_png", lambda: _fake)
        poster.render_poster(read_bundle(venice["bundle"]), theme_lib.load_theme("noir"), "unused.png", _options(venice, **changes))
    assert save is poster._save_poster
    assert isinstance(built["native"], native_poster.NativeMap)
    return built["fig"], built["native"]


def test_private_matplotlib_api_is_as_the_capture_expects(venice: dict[str, Any]) -> None:
    """
    Fails loudly if matplotlib changes what _CaptureRenderer relies on: RendererAgg
    keeps its C++ renderer in _renderer, binds the collection calls from it in
    _update_methods, and draws text glyphs through _renderer.draw_text_image.
    """
    # No type hints in RendererAgg: bound to typed names before the calls.
    new_renderer: Callable[[int, int, float], RendererAgg] = RendererAgg
    renderer = new_renderer(4, 4, 72)
    for name in ("draw_path", "draw_text_image", "draw_path_collection", "draw_markers", "draw_image"):
        assert callable(getattr(renderer._renderer, name)), name
    update_methods: Callable[[], None] = getattr(renderer, "_update_methods")  # noqa: B009 - private matplotlib method, not in the stubs
    update_methods()
    assert renderer.draw_path_collection == renderer._renderer.draw_path_collection
    # The capture receives the glyphs of RendererAgg.draw_text and the paths of RendererAgg.draw_path.
    fig, native_map = _figure(venice)
    capture = native_poster.capture(fig, "#000000", 100, native_map)
    text_records = capture.extras.count(b"V  E  N  I  C  E")
    assert text_records == 1
    assert len(_layers(capture)) >= 5


def test_capture_refuses_unsupported_drawing(venice: dict[str, Any]) -> None:
    fig, native_map = _figure(venice)
    ax = fig.axes[0]
    ax.plot([0, 1], [0, 1], linestyle="--", transform=ax.transAxes, zorder=12)
    with pytest.raises(UnsupportedDrawError, match="dashed"):
        native_poster.capture(fig, "#000000", 100, native_map)
    fig, native_map = _figure(venice)
    fig.axes[0].text(0.5, 0.5, r"$x^2$", transform=fig.axes[0].transAxes)
    with pytest.raises(UnsupportedDrawError, match="mathtext"):
        native_poster.capture(fig, "#000000", 100, native_map)
    fig, native_map = _figure(venice)
    fig.axes[0].add_collection(LineCollection([np.array([[0.0, 0.0], [1.0, 1.0]])], zorder=1))
    with pytest.raises(UnsupportedDrawError, match="not a map layer"):
        native_poster.capture(fig, "#000000", 100, native_map)


# --- Stroker against matplotlib's Agg ------------------------------------------------

# A nearly straight road vertex (Mumbai, top-down pixels): its joins are within
# rounding of the next 1/256 px, so they need Agg's arithmetic bit for bit.
NEAR_STRAIGHT = [(544.6875, 1147.2342427587137), (542.1877233514388, 1144.6875), (535.3125, 1137.6831041094847)]


def _stroke_scene(canvas: tuple[int, int, float], xy: Sequence[tuple[float, float]], rgba: native_poster.RGBA, width_px: float,
                  cap: str, join: str, clip: native_poster.Rect) -> bytes:
    """A scene (FORMAT.md) for canvas (width, height, dpi) of one antialiased, clipped, stroke-only PATH record of the polyline xy (top-down pixels)."""
    vertices = np.ascontiguousarray(xy, dtype="<f8")
    codes = np.array([MplPath.MOVETO] + [MplPath.LINETO] * (len(xy) - 1), dtype=np.uint8)
    flags = native_poster._PATH_STROKE | native_poster._PATH_ANTIALIASED | native_poster._PATH_CLIP_RECT
    payload = b"".join((
        struct.pack("<BBBBI", flags, native_poster.CAPS.index(cap), native_poster.JOINS.index(join), 0, len(xy)),
        struct.pack("<4d4dd4ddI", *(0.0,) * 4, *rgba, width_px, *clip, 0.0, 0),
        struct.pack("<I", len(xy)), vertices.tobytes(), codes.tobytes(),
    ))
    header = native_poster._SCENE_HEADER.pack(native_poster._SCENE_MAGIC, native_poster._SCENE_VERSION, 8, *canvas, 1, 1)
    record = native_poster._RECORD_HEADER.pack(native_poster._TAG_PATH, 0, 0, len(payload)) + payload
    return header + native_poster._string("extras") + record


@pytest.mark.parametrize("join", ["round", "bevel", "miter"])
def test_nearly_straight_join_is_drawn_as_matplotlib_draws_it(native: ModuleType, join: Literal["round", "bevel", "miter"],
                                                              tmp_path: Path) -> None:
    """One stroked polyline on black, drawn natively and by RendererAgg.draw_path_collection: the same pixels."""
    width, height, dpi = 640, 1200, 300.0
    rgba, linewidth_pt = (1.0, 1.0, 1.0, 0.35), 0.25
    cap: Literal["butt"] = "butt"
    x0, y0, x1, y1 = clip = (15.0, 15.0, width - 15.0, height - 15.0)
    # matplotlib flips the y-up vertices back to y * -1 + height: exact for these.
    assert all(-(height - y) + height == y for _, y in NEAR_STRAIGHT)
    square = {"kind": "path", "vertices": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]], "codes": [1, 2, 2, 2, 79]}
    black = {"label": "background", "geometry": square, "source": "draw_path",
             "affine": [float(width), 0.0, 0.0, -float(height), 0.0, float(height)], "fill": [0.0, 0.0, 0.0, 1.0], "stroke": None,
             "stroke_width": 0.0, "cap": "butt", "join": "miter", "antialiased": False, "clip_rect": None, "snap": None, "simplify": False}
    layout = {"format": "maptoposter-layout", "version": native_poster.LAYOUT_VERSION, "width": width, "height": height, "dpi": dpi,
              "layers": [black], "extras_at": [1]}
    out = tmp_path / "native.png"
    scene = _stroke_scene((width, height, dpi), NEAR_STRAIGHT, rgba, linewidth_pt * dpi / 72.0, cap, join, clip)
    native.render_poster_png(str(SMALL_FIXTURE), json.dumps(layout), scene, str(out), None, 1, 1)
    drawn = np.asarray(Image.open(out).convert("RGB"))

    new_renderer: Callable[[int, int, float], RendererAgg] = RendererAgg
    renderer = new_renderer(width, height, dpi)
    # No type hints in RendererAgg: bound to typed names before the calls.
    draw_path: Callable[[GraphicsContextBase, MplPath, Transform, native_poster.RGBA], None] = renderer.draw_path
    buffer_rgba: Callable[[], memoryview] = renderer.buffer_rgba
    gc = renderer.new_gc()
    gc.set_foreground((0.0, 0.0, 0.0, 1.0))
    draw_path(gc, MplPath([[0, 0], [width, 0], [width, height], [0, height], [0, 0]], [1, 2, 2, 2, 79]), IdentityTransform(),
              (0.0, 0.0, 0.0, 1.0))
    gc = renderer.new_gc()
    gc.set_linewidth(linewidth_pt)
    gc.set_foreground(rgba, isRGBA=True)
    gc.set_capstyle(cap)
    gc.set_joinstyle(join)
    gc.set_antialiased(True)
    gc.set_clip_rectangle(Bbox([[x0, height - y1], [x1, height - y0]]))
    path = MplPath([(x, height - y) for x, y in NEAR_STRAIGHT], [MplPath.MOVETO] + [MplPath.LINETO] * (len(NEAR_STRAIGHT) - 1))
    # Agg's own draw_path_collection (bound by _update_methods; no type hints): no simplification, as in a poster.
    draw_collection: Callable[[GraphicsContextBase, Transform, list[MplPath], NDArray[np.float64], NDArray[np.float64], Transform,
                               NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], list[tuple[int, None]], NDArray[np.bool_],
                               list[None], str], None] = renderer._renderer.draw_path_collection
    draw_collection(gc, IdentityTransform(), [path], np.empty((0, 3, 3)), np.empty((0, 2)), IdentityTransform(), np.empty((0, 4)),
                    np.array([rgba]), np.array([linewidth_pt]), [(0, None)], np.array([True]), [None], "screen")
    expected = np.asarray(buffer_rgba())[..., :3]
    assert drawn.shape == expected.shape
    differ = np.argwhere((drawn != expected).any(axis=2))
    assert differ.size == 0, f"{len(differ)} pixels differ, first (y, x): {differ[:5].tolist()}"


# --- Capture cache (render.capture_cache) ------------------------------------------


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _captures(tmp_path: Path) -> list[Path]:
    """The capture cache files of the test (_fresh_capture_cache)."""
    return sorted((tmp_path / "captures").glob("*.mtpc"))


def _no_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail on a capture: a poster must come from the capture cache."""

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("captured, not read from the capture cache")

    monkeypatch.setattr(native_poster, "capture", refuse)


@pytest.mark.parametrize(
    "changes",
    [{}, {"road_render": "separate", "road_twins": "keep"}, {"gpx": True}, {"topo": True, "gpx": True}, {"no_text": True}],
    ids=["default", "separate-keep", "gpx", "topo-gpx", "no-text"],
)
def test_cached_capture_gives_the_same_bytes(
    native: ModuleType, venice: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changes: dict[str, Any]
) -> None:
    """Miss (capture written), then hit (no capture): the same PNG as the miss and as matplotlib."""
    if changes.pop("gpx", False):
        changes["routes"] = [_route(200, 0.004, 0.004)]
    if changes.pop("topo", False):
        changes["terrain_grid"] = _terrain(venice)
    miss = _render(venice, tmp_path / "miss.png", **changes)
    assert len(_captures(tmp_path)) == 1
    written = _captures(tmp_path)[0].read_bytes()
    with monkeypatch.context() as mp:
        _no_capture(mp)
        hit = _render(venice, tmp_path / "hit.png", **changes)
    assert _captures(tmp_path)[0].read_bytes() == written
    monkeypatch.setenv(render_native.NATIVE_RENDER_ENV, "0")
    reference = _render(venice, tmp_path / "matplotlib.png", **changes)
    assert _sha256(hit) == _sha256(miss) == _sha256(reference)


def test_cached_capture_deferred_and_all_themes(
    native: ModuleType, venice: dict[str, Any], venice_cache: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """render_all_themes captures each poster once; the second run renders every poster from the cache, same bytes."""
    jobs, options = _jobs(tmp_path, ALL_THEMES, "first"), _options(venice)
    list(parallel.render_all_themes(venice_cache, jobs, options, verbose=False))
    assert len(_captures(tmp_path)) == len(ALL_THEMES)
    again = _jobs(tmp_path, ALL_THEMES, "again")
    with monkeypatch.context() as mp:
        _no_capture(mp)
        list(parallel.render_all_themes(venice_cache, again, options, verbose=False))
    for first, second in zip(jobs, again, strict=True):
        assert _sha256(Path(first.output_file).read_bytes()) == _sha256(Path(second.output_file).read_bytes())


def test_render_cached_themes_needs_no_capture_and_falls_back(
    native: ModuleType, venice: dict[str, Any], venice_cache: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """parallel.render_cached_themes: the cached posters on the render threads; a failed render goes to the fallback."""
    jobs, options = _jobs(tmp_path, ALL_THEMES, "first"), _options(venice)
    list(parallel.render_all_themes(venice_cache, jobs, options, verbose=False))
    bundle = str(venice["bundle"])
    posters: list[capture_cache.CapturedPoster] = []
    for job in jobs:
        key = capture_cache.capture_key(bundle, job.theme, options)
        assert key is not None
        cached = capture_cache.load(key)
        assert cached is not None
        posters.append(cached)
    again = _jobs(tmp_path, ALL_THEMES, "again")
    spy = _RenderSpy(native.render_poster_png, fail_for=again[1].output_file)
    fell_back: list[str] = []

    def fallback(job: parallel.ThemeJob) -> None:
        fell_back.append(job.output_file)
        poster.draw_matplotlib(read_bundle(venice["bundle"]), job.theme, job.output_file, options)

    _no_capture(monkeypatch)
    with caplog.at_level(logging.WARNING):
        done = list(parallel.render_cached_themes(spy, bundle, again, posters, options, fallback))
    assert sorted(done) == sorted(job.output_file for job in again)
    assert fell_back == [again[1].output_file]
    assert "⚠ Native render failed (RuntimeError: renderer exploded); drawing with matplotlib" in caplog.text
    per_poster = (parallel.NATIVE_THREADS_PER_POSTER, parallel.NATIVE_PNG_THREADS_PER_POSTER)
    assert all(name.startswith("maptoposter-render") and (t, pt) == per_poster for name, t, pt, _ in spy.calls)
    for first, second in zip(jobs, again, strict=True):
        assert _sha256(Path(first.output_file).read_bytes()) == _sha256(Path(second.output_file).read_bytes())


@dataclass(slots=True)
class _CoverageSpy:
    """Wraps the extension's MapCoverage class: counts the maps built and the posters rendered with them."""

    real: Callable[[str, str, int], Any]
    built: list[int] = dataclass_field(default_factory=list)
    rendered: list[str] = dataclass_field(default_factory=list)

    def __call__(self, bundle_path: str, layout_json: str, threads: int) -> Any:
        coverage = self.real(bundle_path, layout_json, threads)
        self.built.append(threads)
        spy = self

        class Recorded:
            def render_poster_png(self, layout_json: str, extras: bytes, out_path: str, software: bytes | None,
                                  threads: int, png_threads: int) -> None:
                spy.rendered.append(out_path)
                coverage.render_poster_png(layout_json, extras, out_path, software, threads, png_threads)

        return Recorded()


def test_render_cached_themes_share_the_map_and_a_bad_poster_falls_back(
    native: ModuleType, venice: dict[str, Any], venice_cache: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """One MapCoverage for all posters, the bytes of render_poster_png; a poster that fails falls back alone."""
    if not hasattr(native, "MapCoverage"):
        pytest.skip("the installed extension has no MapCoverage (rebuild it)")
    jobs, options = _jobs(tmp_path, ALL_THEMES, "first"), _options(venice)
    with monkeypatch.context() as mp:
        # The reference: each poster rendered on its own.
        mp.delattr(native, "MapCoverage")
        list(parallel.render_all_themes(venice_cache, jobs, options, verbose=False))
    bundle = str(venice["bundle"])
    posters: list[capture_cache.CapturedPoster] = []
    for job in jobs:
        key = capture_cache.capture_key(bundle, job.theme, options)
        assert key is not None
        cached = capture_cache.load(key)
        assert cached is not None
        posters.append(cached)
    bad = 2
    posters[bad] = replace(posters[bad], extras=b"not a scene")
    spy = _CoverageSpy(native.MapCoverage)
    monkeypatch.setattr(native, "MapCoverage", spy)
    again = _jobs(tmp_path, ALL_THEMES, "again")
    fell_back: list[str] = []

    def fallback(job: parallel.ThemeJob) -> None:
        fell_back.append(job.output_file)
        poster.draw_matplotlib(read_bundle(venice["bundle"]), job.theme, job.output_file, options)

    _no_capture(monkeypatch)
    with caplog.at_level(logging.WARNING):
        done = list(parallel.render_cached_themes(native.render_poster_png, bundle, again, posters, options, fallback))
    assert sorted(done) == sorted(job.output_file for job in again)
    assert spy.built == [bands.thread_count()]
    assert sorted(spy.rendered) == sorted(job.output_file for job in again)
    assert fell_back == [again[bad].output_file]
    assert "⚠ Native render failed (ValueError: invalid extra records" in caplog.text
    for first, second in zip(jobs, again, strict=True):
        assert _sha256(Path(first.output_file).read_bytes()) == _sha256(Path(second.output_file).read_bytes())


@pytest.mark.parametrize(
    "changes",
    [{}, {"road_render": "separate", "road_twins": "keep"}, {"gpx": True}, {"topo": True, "gpx": True}],
    ids=["default", "separate-keep", "gpx", "topo-gpx"],
)
def test_all_themes_share_one_map_with_the_matplotlib_bytes(
    native: ModuleType, venice: dict[str, Any], venice_cache: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    changes: dict[str, Any],
) -> None:
    """render_all_themes builds one MapCoverage for its native posters; each poster has the bytes of matplotlib."""
    if not hasattr(native, "MapCoverage"):
        pytest.skip("the installed extension has no MapCoverage (rebuild it)")
    if changes.pop("gpx", False):
        changes["routes"] = [_route(200, 0.004, 0.004)]
    if changes.pop("topo", False):
        changes["terrain_grid"] = _terrain(venice)
    spy = _CoverageSpy(native.MapCoverage)
    monkeypatch.setattr(native, "MapCoverage", spy)
    jobs, options = _jobs(tmp_path, ALL_THEMES), _options(venice, **changes)
    list(parallel.render_all_themes(venice_cache, jobs, options, verbose=False))
    assert len(spy.built) == 1
    assert sorted(spy.rendered) == sorted(job.output_file for job in jobs)
    want = _matplotlib_posters(venice, monkeypatch, jobs, options)
    assert [_sha256(Path(job.output_file).read_bytes()) for job in jobs] == [_sha256(png) for png in want]


def test_shared_render_function_falls_back_to_render_png(
    native: ModuleType, venice: dict[str, Any], tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """No shared map for a render function other than the extension's, or when MapCoverage fails."""
    if not hasattr(native, "MapCoverage"):
        pytest.skip("the installed extension has no MapCoverage (rebuild it)")
    bundle = str(venice["bundle"])
    render_png: capture_cache.RenderPosterPng = native.render_poster_png
    layout = json.dumps({"format": "maptoposter-layout", "version": 1, "width": 4, "height": 4, "dpi": 72, "layers": []})

    def other_render(bundle_path: str, layout_json: str, extras: bytes, out_path: str, software: bytes | None,
                     threads: int, png_threads: int) -> None:
        pass

    assert capture_cache.shared_render_function(other_render, bundle, layout, 1) is other_render
    with caplog.at_level(logging.DEBUG, logger="maptoposter.render.native_poster"):
        assert capture_cache.shared_render_function(render_png, bundle, "{", 1) is render_png
        assert capture_cache.shared_render_function(render_png, str(tmp_path / "missing.mtpb"), layout, 1) is render_png
        assert capture_cache.shared_render_function(render_png, bundle, layout, 0) is render_png
        assert capture_cache.shared_render_function(render_png, bundle, layout, 1) is not render_png
    assert caplog.text.count("Shared map coverage failed") == 3
    assert "ValueError" in caplog.text and "OSError" in caplog.text


@pytest.mark.parametrize("error", [RuntimeError("map exploded"), TypeError("map exploded")], ids=["expected", "unexpected"])
def test_all_themes_with_a_failing_map_coverage_have_the_matplotlib_bytes(
    native: ModuleType, venice: dict[str, Any], venice_cache: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture, error: Exception,
) -> None:
    """
    MapCoverage fails on its own thread: each poster is rendered with render_poster_png (an error MapCoverage may
    raise, debug log) or drawn by matplotlib (any other error, a warning each), with the bytes of matplotlib.
    """
    if not hasattr(native, "MapCoverage"):
        pytest.skip("the installed extension has no MapCoverage (rebuild it)")

    def failing(*_args: object) -> None:
        raise error

    monkeypatch.setattr(native, "MapCoverage", failing)
    jobs, options = _jobs(tmp_path, ALL_THEMES), _options(venice)
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        done = list(parallel.render_all_themes(venice_cache, jobs, options, verbose=False))
    assert sorted(done) == sorted(job.output_file for job in jobs)
    if isinstance(error, RuntimeError):
        assert "Shared map coverage failed (RuntimeError: map exploded)" in caplog.text
        assert "Native render failed" not in caplog.text
    else:
        assert caplog.text.count("⚠ Native render failed (TypeError: map exploded); drawing with matplotlib") == len(jobs)
    want = _matplotlib_posters(venice, monkeypatch, jobs, options)
    assert [_sha256(Path(job.output_file).read_bytes()) for job in jobs] == [_sha256(png) for png in want]


def test_all_themes_compute_the_map_while_the_capture_template_is_made(
    native: ModuleType, venice: dict[str, Any], venice_cache: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The shared map is computed on its own thread: it starts before the capture template is made, not after."""
    if not hasattr(native, "MapCoverage"):
        pytest.skip("the installed extension has no MapCoverage (rebuild it)")
    coverage_started = threading.Event()
    real_save, real_coverage = capture_template.save, native.MapCoverage
    waited: list[bool] = []

    def save(*args: Any, **kwargs: Any) -> None:
        waited.append(coverage_started.wait(timeout=10))
        real_save(*args, **kwargs)

    def coverage(bundle_path: str, layout_json: str, threads: int) -> Any:
        coverage_started.set()
        return real_coverage(bundle_path, layout_json, threads)

    monkeypatch.setattr(capture_template, "save", save)
    monkeypatch.setattr(native, "MapCoverage", coverage)
    jobs, options = _jobs(tmp_path, ALL_THEMES), _options(venice)
    list(parallel.render_all_themes(venice_cache, jobs, options, verbose=False))
    assert waited == [True]
    assert len(list((tmp_path / "capture_templates").glob("*.mtpt"))) == 1
    want = _matplotlib_posters(venice, monkeypatch, jobs, options)
    assert [_sha256(Path(job.output_file).read_bytes()) for job in jobs] == [_sha256(png) for png in want]


def test_one_poster_renders_while_the_capture_template_is_made(
    native: ModuleType, venice: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """save_png renders the poster on another thread while this one makes the capture template."""
    reference = _reference(venice, tmp_path, monkeypatch)
    render_started = threading.Event()
    real_save = capture_template.save
    waited: list[bool] = []

    def save(*args: Any, **kwargs: Any) -> None:
        waited.append(render_started.wait(timeout=10))
        real_save(*args, **kwargs)

    def render(*args: Any) -> None:
        render_started.set()
        native.render_poster_png(*args)

    monkeypatch.setattr(capture_template, "save", save)
    _fake_extension(monkeypatch, render)
    assert _render(venice, tmp_path / "native.png") == reference
    assert waited == [True]
    assert len(list((tmp_path / "capture_templates").glob("*.mtpt"))) == 1


def test_a_failing_capture_template_changes_no_poster(
    native: ModuleType, venice: dict[str, Any], venice_cache: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """capture_template.save raising while the posters render (one poster, --all-themes): the same bytes, no template."""

    def failing(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("template exploded")

    monkeypatch.setattr(capture_template, "save", failing)
    jobs, options = _jobs(tmp_path, ALL_THEMES), _options(venice)
    with caplog.at_level(logging.DEBUG, logger="maptoposter.render.poster"):
        one = _render(venice, tmp_path / "one.png", jobs[1].theme)
        list(parallel.render_all_themes(venice_cache, jobs, options, verbose=False))
    # Each captured poster tries to make the template: the one poster, then the other themes.
    assert caplog.text.count("Capture template: not made (RuntimeError: template exploded)") == len(jobs)
    assert not (tmp_path / "capture_templates").exists()
    want = _matplotlib_posters(venice, monkeypatch, jobs, options)
    assert _sha256(one) == _sha256(want[1])
    assert [_sha256(Path(job.output_file).read_bytes()) for job in jobs] == [_sha256(png) for png in want]


def test_a_failing_native_render_still_makes_the_capture_template(
    native: ModuleType, venice: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The render failing while the template is made: matplotlib draws the poster; the template is written all the same."""
    reference = _reference(venice, tmp_path, monkeypatch)

    def failing(*_args: object) -> None:
        raise RuntimeError("renderer exploded")

    _fake_extension(monkeypatch, failing)
    with caplog.at_level(logging.WARNING):
        assert _render(venice, tmp_path / "fallback.png") == reference
    assert "Native render failed (RuntimeError: renderer exploded); drawing with matplotlib" in caplog.text
    assert len(list((tmp_path / "capture_templates").glob("*.mtpt"))) == 1


def test_failed_render_of_a_cached_capture_falls_back_to_matplotlib(
    native: ModuleType, venice: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    reference = _reference(venice, tmp_path, monkeypatch)
    _render(venice, tmp_path / "miss.png")

    def failing(*_args: object) -> None:
        raise RuntimeError("renderer exploded")

    _fake_extension(monkeypatch, failing)
    native_poster._native_render_poster_png.cache_clear()
    _no_capture(monkeypatch)
    with caplog.at_level(logging.WARNING):
        assert _render(venice, tmp_path / "fallback.png") == reference
    assert "Native render failed (RuntimeError: renderer exploded); drawing with matplotlib" in caplog.text


def _key(venice: dict[str, Any], theme: Theme | None = None, bundle: Path | None = None, **changes: Any) -> str:
    key = capture_cache.capture_key(
        str(bundle or venice["bundle"]), theme or theme_lib.load_theme("noir"), _options(venice, **changes)
    )
    assert key is not None and len(key) == 64
    return key


def test_capture_key_is_stable(venice: dict[str, Any]) -> None:
    """The same inputs give the same key (theme key order does not count)."""
    theme = theme_lib.load_theme("noir")
    reordered = cast("Theme", dict(reversed(list(theme.items()))))
    assert _key(venice) == _key(venice) == _key(venice, reordered)


def test_capture_key_changes_with_each_input(venice: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base = _key(venice)
    noir = theme_lib.load_theme("noir")
    keys: dict[str, str] = {
        "theme colour": _key(venice, {**noir, "road_primary": "#fefefe"}),
        "theme name": _key(venice, {**noir, "name": "Noir 2"}),
        "dpi": _key(venice, dpi=101),
        "width": _key(venice, width=3.5),
        "height": _key(venice, height=4.5),
        "city": _key(venice, city="Venezia"),
        "display city": _key(venice, display_city="VENEZIA"),
        "country label": _key(venice, country_label="Italia"),
        "no text": _key(venice, no_text=True),
        "point": _key(venice, point=(POINT[0] + 1e-9, POINT[1])),
        "dist": _key(venice, dist=DIST + 0.5),
        "road render": _key(venice, road_render="separate"),
        "road twins": _key(venice, road_twins="keep"),
        "gpx": _key(venice, routes=[_route(50, 0.004, 0.004)]),
        "gpx point": _key(venice, routes=[_route(50, 0.004, 0.004, 1e-9)]),
        "topo": _key(venice, terrain_grid=_terrain(venice)),
        "topo elevation": _key(venice, terrain_grid=_terrain(venice, peak=181.0)),
        "contour interval": _key(venice, contour_interval=5.0),
        "layers config": _key(venice, layers_config={**venice["layers"], "line_layers": []}),
    }
    # A font file byte (--font-family fonts).
    font_files: dict[str, str] = {}
    for weight in ("bold", "regular", "light"):
        font_files[weight] = str(tmp_path / f"{weight}.ttf")
        Path(font_files[weight]).write_bytes(Path(fonts.default_font_paths()[weight]).read_bytes())
    keys["fonts"] = _key(venice, fonts=font_files)
    light = bytearray(Path(font_files["light"]).read_bytes())
    light[1000] ^= 1
    Path(font_files["light"]).write_bytes(bytes(light))
    keys["a font file byte"] = _key(venice, fonts=font_files)
    # The bundle rebuilt (same bytes, a new file), and another bundle file.
    copy = tmp_path / "bundle.mtpb"
    copy.write_bytes(venice["bundle"].read_bytes())
    keys["bundle copy"] = _key(venice, bundle=copy)
    rebuilt = tmp_path / "rebuilt.tmp"
    rebuilt.write_bytes(copy.read_bytes())
    rebuilt.replace(copy)
    keys["bundle rebuilt"] = _key(venice, bundle=copy)
    # A user matplotlibrc.
    with monkeypatch.context() as mp:
        (tmp_path / "matplotlibrc").write_text("text.hinting: none\n")
        mp.setenv("MATPLOTLIBRC", str(tmp_path / "matplotlibrc"))
        keys["matplotlibrc"] = _key(venice)
    # The matplotlib version, the code and the file format.
    real_version = capture_cache._version
    with monkeypatch.context() as mp:
        mp.setattr(capture_cache, "_version", lambda name: "0.0.0" if name == "matplotlib" else real_version(name))
        capture_cache._runtime_digest.cache_clear()
        keys["matplotlib version"] = _key(venice)
    capture_cache._runtime_digest.cache_clear()
    with monkeypatch.context() as mp:
        mp.setattr(capture_cache, "_code_digest", lambda: b"other code")
        capture_cache._runtime_digest.cache_clear()
        keys["code"] = _key(venice)
    capture_cache._runtime_digest.cache_clear()
    with monkeypatch.context() as mp:
        mp.setattr(capture_cache, "FORMAT_VERSION", capture_cache.FORMAT_VERSION + 1)
        keys["format version"] = _key(venice)
    assert _key(venice) == base, "the key is back after the changes"
    assert base not in keys.values()
    assert len(set(keys.values())) == len(keys), "each input gives its own key"


def test_version_is_that_of_importlib_metadata() -> None:
    """capture_cache._version reads METADATA itself: the same versions as importlib.metadata.version, None if not installed."""
    for name in (*capture_cache._DISTRIBUTIONS, "pytest"):
        assert capture_cache._version(name) == importlib.metadata.version(name)
    assert capture_cache._version("no-such-distribution-maptoposter") is None


def test_version_falls_back_to_importlib_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    """No METADATA file, or no Version field in it: importlib.metadata.version gives the version."""
    for text in (None, "Metadata-Version: 2.4\nName: matplotlib\n\nVersion: 9.9.9 (in the body)\n"):
        with monkeypatch.context() as mp:
            mp.setattr(importlib.metadata.PathDistribution, "read_text", lambda _self, _name, text=text: text)
            mp.setattr(importlib.metadata, "version", lambda name: f"fallback {name}")
            assert capture_cache._version("matplotlib") == "fallback matplotlib"


def test_code_digest_changes_with_a_source_byte(tmp_path: Path) -> None:
    package = Path(capture_cache.__file__).resolve().parent.parent
    copy = tmp_path / "maptoposter"
    for source in package.rglob("*.py"):
        target = copy / source.relative_to(package)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
    before = capture_cache._code_digest(copy)
    assert before == capture_cache._code_digest(package)
    capture_cache._code_digest.cache_clear()
    poster_source = copy / "render" / "native_poster.py"
    poster_source.write_bytes(poster_source.read_bytes().replace(b"LAYOUT_VERSION = 3", b"LAYOUT_VERSION = 4"))
    assert capture_cache._code_digest(copy) != before
    capture_cache._code_digest.cache_clear()


def _rglob_code_digest(package: Path) -> bytes:
    """The code digest as Path.rglob gives the files: the reference of capture_cache._code_digest."""
    h = hashlib.sha256()
    for path in sorted(package.rglob("*.py"), key=lambda p: p.relative_to(package).as_posix()):
        capture_cache._feed(h, (path.relative_to(package).as_posix(), path.read_bytes()))
    return h.digest()


def test_code_digest_covers_the_files_of_rglob(tmp_path: Path) -> None:
    """Every *.py file at any depth (hidden ones too, not under a symlinked directory); a file added, removed or renamed is a new digest."""
    package = Path(capture_cache.__file__).resolve().parent.parent
    assert capture_cache._code_digest(package) == _rglob_code_digest(package)
    copy = tmp_path / "pkg"
    (copy / "a" / "b").mkdir(parents=True)
    (copy / "x.py").write_bytes(b"x = 1\n")
    (copy / "a" / "b" / "deep.py").write_bytes(b"deep = 1\n")
    (copy / "a" / ".hidden.py").write_bytes(b"hidden = 1\n")
    (copy / "a" / "data.txt").write_bytes(b"not code\n")
    (copy / "a" / "b" / "link").symlink_to(copy / "a")
    digests = []
    for change in (None, "add", "remove", "rename"):
        if change == "add":
            (copy / "a" / "new.py").write_bytes(b"")
        elif change == "remove":
            (copy / "a" / "new.py").unlink()
            (copy / "a" / "b" / "deep.py").unlink()
        elif change == "rename":
            (copy / "x.py").rename(copy / "y.py")
        capture_cache._code_digest.cache_clear()
        digest = capture_cache._code_digest(copy)
        assert digest == _rglob_code_digest(copy), change
        digests.append(digest)
    capture_cache._code_digest.cache_clear()
    assert len(set(digests)) == len(digests)


def test_version_skips_missing_path_entries_and_keeps_the_path_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A distribution earlier on sys.path wins, as for importlib.metadata.version: a new version is a new runtime digest."""
    capture_cache._runtime_digest.cache_clear()
    before = capture_cache._runtime_digest()
    site = tmp_path / "site"
    (site / "matplotlib-0.0.1.dist-info").mkdir(parents=True)
    (site / "matplotlib-0.0.1.dist-info" / "METADATA").write_text("Metadata-Version: 2.1\nName: matplotlib\nVersion: 0.0.1\n\n")
    monkeypatch.setattr(sys, "path", [str(tmp_path / "missing.zip"), str(site), *sys.path])
    assert capture_cache._version("matplotlib") == importlib.metadata.version("matplotlib") == "0.0.1"
    capture_cache._runtime_digest.cache_clear()
    assert capture_cache._runtime_digest() != before
    monkeypatch.undo()
    capture_cache._runtime_digest.cache_clear()
    assert capture_cache._runtime_digest() == before


def test_version_does_not_import_zipfile() -> None:
    """A sys.path entry that does not exist is not tried as a zip file (importlib.metadata would import zipfile)."""
    code = (
        "import sys; sys.path.insert(0, '/no-such-dir/python.zip'); from maptoposter.render import capture_cache; "
        "assert capture_cache._version('numpy'); print('zipfile' in sys.modules)"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=60)
    assert result.stdout.strip() == "False"


def test_no_key_without_the_default_fonts_or_with_the_cache_off(
    venice: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The monospace fallback depends on the system fonts: not cached. MAPTOPOSTER_CAPTURE_CACHE=0: no key."""
    theme = theme_lib.load_theme("noir")
    with monkeypatch.context() as mp:
        mp.setattr(capture_cache, "default_font_paths", lambda: {"bold": str(tmp_path / "missing.ttf")})
        assert capture_cache.capture_key(str(venice["bundle"]), theme, _options(venice)) is None
    with monkeypatch.context() as mp:
        mp.setenv(capture_cache.CAPTURE_CACHE_ENV, "0")
        assert capture_cache.capture_key(str(venice["bundle"]), theme, _options(venice)) is None
    assert capture_cache.capture_key(str(tmp_path / "missing.mtpb"), theme, _options(venice)) is None
    missing_font = _options(venice, fonts={"bold": str(tmp_path / "no.ttf")})
    assert capture_cache.capture_key(str(venice["bundle"]), theme, missing_font) is None


def _corrupt(data: bytes, kind: str, other: bytes) -> bytes:
    header = capture_cache.HEADER_SIZE
    match kind:
        case "empty":
            return b""
        case "header-only":
            return data[:header - 1]
        case "truncated":
            return data[: len(data) // 2]
        case "longer":
            return data + b"\0"
        case "payload-byte":
            return data[:header + 10] + bytes([data[header + 10] ^ 1]) + data[header + 11:]
        case "magic":
            return b"MTPCAPTX" + data[8:]
        case "version":
            return data[:8] + struct.pack("<I", capture_cache.FORMAT_VERSION + 1) + data[12:]
        case "other-key":
            return other
    raise AssertionError(kind)


@pytest.mark.parametrize(
    "kind", ["empty", "header-only", "truncated", "longer", "payload-byte", "magic", "version", "other-key"]
)
def test_a_bad_capture_file_is_a_miss_and_is_written_again(
    native: ModuleType, venice: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture, kind: str,
) -> None:
    good = _render(venice, tmp_path / "good.png")
    _render(venice, tmp_path / "blueprint.png", "blueprint")
    files = {path.name: path.read_bytes() for path in _captures(tmp_path)}
    key = _key(venice)
    path = capture_cache.capture_path(key)
    other = next(data for name, data in files.items() if name != path.name)
    path.write_bytes(_corrupt(files[path.name], kind, other))
    assert capture_cache.load(key, report=False) is None
    with caplog.at_level(logging.WARNING):
        again = _render(venice, tmp_path / "again.png")
    assert "⚠ Capture cache file unreadable" in caplog.text
    assert _sha256(again) == _sha256(good)
    assert path.read_bytes() == files[path.name], "written again"
    with monkeypatch.context() as mp:
        _no_capture(mp)
        assert _sha256(_render(venice, tmp_path / "hit.png")) == _sha256(good)


def test_an_unreadable_capture_path_is_a_miss(
    native: ModuleType, venice: dict[str, Any], tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A directory where the file goes: a warning on read and on write; the poster is still drawn."""
    good = _render(venice, tmp_path / "good.png")
    path = capture_cache.capture_path(_key(venice))
    path.unlink()
    path.mkdir()
    with caplog.at_level(logging.WARNING):
        assert _render(venice, tmp_path / "again.png") == good
    assert "⚠ Capture cache file unreadable" in caplog.text
    assert "⚠ Capture cache write failed" in caplog.text


@pytest.mark.parametrize("case", ["svg", "translucent", "native-render-off", "cache-off"])
def test_posters_without_the_cache_are_unchanged(
    venice: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Non-native posters (and MAPTOPOSTER_CAPTURE_CACHE=0) read and write no capture file; same output without the cache code."""

    def refuse(*_args: object) -> None:
        raise AssertionError("the capture cache is not used for this poster")

    theme: Theme = theme_lib.load_theme("noir")
    changes: dict[str, Any] = {}
    suffix = ".png"
    if case == "svg":
        changes["output_format"], suffix = "svg", ".svg"
    elif case == "translucent":
        theme = {**theme, "bg": "#20304080"}
    elif case == "native-render-off":
        monkeypatch.setenv(render_native.NATIVE_RENDER_ENV, "0")
    else:
        monkeypatch.setenv(capture_cache.CAPTURE_CACHE_ENV, "0")
    with monkeypatch.context() as mp:
        for name in ("load", "store", *(("capture_key",) if case != "cache-off" else ())):
            mp.setattr(capture_cache, name, refuse)
        first = _render(venice, tmp_path / f"first{suffix}", theme, **changes)
        again = _render(venice, tmp_path / f"again{suffix}", theme, **changes)
    assert not (tmp_path / "captures").exists()
    assert not (tmp_path / "capture_templates").exists()
    if suffix == ".png":
        assert _sha256(first) == _sha256(again)


def test_concurrent_writers_never_leave_a_partial_file(tmp_path: Path) -> None:
    """Threads write the same key (atomic replace) while a reader reads it: every read is a miss or the whole capture."""
    key = "ab" * 32
    poster = capture_cache.CapturedPoster(30, 40, json.dumps({"layers": list(range(1000))}), bytes(range(256)) * 4000, b"sw")
    stop = threading.Event()
    reads: list[capture_cache.CapturedPoster | None] = []

    def read() -> None:
        while not stop.is_set():
            reads.append(capture_cache.load(key, report=False))

    def write(_: int) -> None:
        for _ in range(20):
            capture_cache.store(key, poster)

    reader = threading.Thread(target=read)
    reader.start()
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(write, range(8)))
    stop.set()
    reader.join()
    assert reads and all(r is None or r == poster for r in reads)
    assert capture_cache.load(key) == poster
    assert sorted(p.name for p in (tmp_path / "captures").iterdir()) == [f"{key}.mtpc"], "no temporary file left"


# --- Capture templates (render.capture_template) ------------------------------------------

# Theme keys a random theme may have on top of the keys of every theme in themes/:
# rail_core adds a layer (core_key), farmland, forest and grass other polygon colors.
_OPTIONAL_KEYS = ("farmland", "forest", "grass", "rail", "rail_core", "route")


def _random_theme(rng: random.Random, extra: Sequence[str] = ()) -> Theme:
    """A theme with the keys of noir (and extra), each color a random "#RRGGBB" (random case)."""
    keys = [k for k in theme_lib.load_theme("noir") if k not in ("name", "description")]
    theme: dict[str, object] = {"name": f"random {rng.random()}", "description": "random"}
    for key in [*keys, *extra]:
        color = f"#{rng.randrange(1 << 24):06x}"
        theme[key] = color.upper() if rng.random() < 0.5 else color
    return cast("Theme", theme)


def _template_capture(venice: dict[str, Any], theme: Theme, **changes: Any) -> capture_cache.CapturedPoster:
    """A fresh matplotlib capture of the Venice poster (no cache, no template)."""
    prepared = read_bundle(venice["bundle"])
    options = _options(venice, **changes)
    fig, native_map, _, _ = poster._figure(prepared, theme, options, native=True)
    assert native_map is not None
    return native_poster.captured_poster(fig, theme["bg"], options.dpi, native_map)


def _bundle_path(venice: dict[str, Any]) -> str:
    path: str = read_bundle(venice["bundle"])["bundle_path"]
    return path


def _make_template(venice: dict[str, Any], theme: Theme, **changes: Any) -> capture_template.Template:
    """The template written from the capture of theme (its probe captured with matplotlib)."""
    options = _options(venice, **changes)
    capture_template.save(
        _bundle_path(venice), theme, options, _template_capture(venice, theme, **changes),
        lambda probe: _template_capture(venice, probe, **changes),
    )
    key = capture_template.template_key(_bundle_path(venice), theme, options)
    assert key is not None and capture_template.template_path(key).is_file()
    template = capture_template.load(key)
    assert template is not None
    return template


def _matplotlib_fade(color: str, location: str) -> NDArray[np.uint8]:
    """The RGBA pixels of a fade drawn by matplotlib (its rows and edge blocks), 1200 pixel rows high."""
    fig = Figure(figsize=(0.1, 4), dpi=300)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fades.create_gradient_fade(ax, color, location=location)
    image = cast("fades._FadeImage", ax.images[-1])
    width, height = fig.canvas.get_width_height(physical=True)
    fade = image._agg_fade(width, height)
    assert isinstance(fade, map_geometry.FadeBlend)
    return np.concatenate([fade.rows, fade.left.reshape(-1, 4), fade.right.reshape(-1, 4)])


def test_fade_table_is_matplotlib_for_every_channel_and_alpha() -> None:
    """fade_table against matplotlib's fade drawing: every 8-bit channel value with every alpha (256 x 256)."""
    seen = np.zeros((256, 256), dtype=bool)  # [channel value, alpha]
    for value in range(256):
        rgb = (value, 255 - value, (value * 97 + 13) % 256)
        for location in ("bottom", "top"):
            pixels = _matplotlib_fade("#{:02x}{:02x}{:02x}".format(*rgb), location)
            alphas = pixels[:, 3]
            for channel, channel_value in enumerate(rgb):
                table = np.frombuffer(capture_template.fade_table(channel_value), dtype=np.uint8)
                np.testing.assert_array_equal(pixels[:, channel], table[alphas], err_msg=f"value {channel_value}")
                seen[channel_value, alphas] = True
    assert seen.all(), "every channel value was checked with every alpha"


@pytest.mark.parametrize(
    "changes",
    [{}, {"road_render": "separate", "road_twins": "keep"}, {"no_text": True}, {"width": 2.0, "height": 2.5}],
    ids=["default", "separate-keep", "no-text", "other-size"],
)
def test_derived_capture_is_the_matplotlib_capture_for_every_theme(venice: dict[str, Any], changes: dict[str, Any]) -> None:
    """
    The gate: for every theme in themes/ and random "#RRGGBB" themes (also with optional keys, which add or change
    layers), the capture derived from a template made with another theme is the matplotlib capture, byte for byte.
    """
    rng = random.Random(20261203)
    themes: list[Theme] = [theme_lib.load_theme(name) for name in theme_lib.get_available_themes()]
    themes += [_random_theme(rng) for _ in range(4)]
    extra_sets: list[tuple[str, ...]] = [("rail_core",), ("farmland", "forest", "grass", "rail"), _OPTIONAL_KEYS]
    for extra in extra_sets:
        themes += [_random_theme(rng, extra) for _ in range(2)]
    templates: dict[str | None, capture_template.Template] = {}
    options = _options(venice, **changes)
    for theme in themes:
        key = capture_template.template_key(_bundle_path(venice), theme, options)
        if key not in templates:
            # A template from a random theme with these keys: never the theme derived here.
            maker = _random_theme(rng, [k for k in theme if k in _OPTIONAL_KEYS])
            templates[key] = _make_template(venice, maker, **changes)
        derived = templates[key].derive(theme)
        assert derived == _template_capture(venice, theme, **changes), theme.get("name")
    assert len(templates) == 1 + len(extra_sets)


@pytest.mark.parametrize("theme_name", ["noir", "terracotta", "neon_cyberpunk"])
def test_poster_from_a_derived_capture_is_byte_identical_to_matplotlib(
    native: ModuleType, venice: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, theme_name: str
) -> None:
    """render_poster with only a template (of another theme): no figure, and the PNG of matplotlib."""
    _make_template(venice, _random_theme(random.Random(7)))
    with monkeypatch.context() as mp:
        _no_capture(mp)
        derived = _render(venice, tmp_path / "derived.png", theme_name)
    assert len(_captures(tmp_path)) == 1, "the derived capture is written to the capture cache"
    monkeypatch.setenv(render_native.NATIVE_RENDER_ENV, "0")
    assert _sha256(derived) == _sha256(_render(venice, tmp_path / "matplotlib.png", theme_name))


def _count_figures(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The names of the themes whose poster figure is built from now on."""
    figures: list[str] = []
    real_figure = poster._figure

    def counted(prepared: PreparedData, theme: Theme, *args: Any, **kwargs: Any) -> Any:
        figures.append(str(theme.get("name")))
        return real_figure(prepared, theme, *args, **kwargs)

    monkeypatch.setattr(poster, "_figure", counted)
    return figures


def test_a_capturing_run_writes_one_template_and_derives_the_rest(
    native: ModuleType, venice: dict[str, Any], venice_cache: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    render_all_themes with no capture and no template: a figure for the first theme, its probe and the x-template's check only
    (render.cross_template: the probe theme on another center); the PNGs of matplotlib.
    """
    jobs, options = _jobs(tmp_path, ALL_THEMES, "first"), _options(venice)
    references = _matplotlib_posters(venice, monkeypatch, _jobs(tmp_path, ALL_THEMES, "reference"), options)
    figures = _count_figures(monkeypatch)
    list(parallel.render_all_themes(venice_cache, jobs, options, verbose=False))
    assert figures == ["Noir", "probe text 0", "probe text 0"], "the first theme, its probe and the x-template check only"
    assert len(list((tmp_path / "capture_templates").glob("*.mtpt"))) == 1
    assert len(list((tmp_path / "capture_xtemplates").glob("*.mtpx"))) == 1
    assert len(_captures(tmp_path)) == len(ALL_THEMES)
    for job, reference in zip(jobs, references, strict=True):
        assert _sha256(Path(job.output_file).read_bytes()) == _sha256(reference)


def test_one_theme_that_does_not_derive_falls_back_alone(
    native: ModuleType, venice: dict[str, Any], venice_cache: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A named color ("white"): that theme alone is captured with matplotlib; the others are derived. The PNGs of matplotlib."""
    _make_template(venice, _random_theme(random.Random(3)))
    named: Theme = {**theme_lib.load_theme("noir"), "name": "Named", "water": "white"}
    themes: list[str | Theme] = ["terracotta", named, "forest"]
    jobs, options = _jobs(tmp_path, themes, "first"), _options(venice)
    references = _matplotlib_posters(venice, monkeypatch, _jobs(tmp_path, themes, "reference"), options)
    figures = _count_figures(monkeypatch)
    list(parallel.render_all_themes(venice_cache, jobs, options, verbose=False))
    # The named theme has a template key of its own (a text, not a color, for water). Its probe
    # ("probe text" for water) is no color, so no template is written for it.
    assert figures[0] == "Named"
    assert "Terracotta" not in figures and "Forest" not in figures
    assert len(list((tmp_path / "capture_templates").glob("*.mtpt"))) == 1
    for job, reference in zip(jobs, references, strict=True):
        assert _sha256(Path(job.output_file).read_bytes()) == _sha256(reference)


def _with_slots(data: bytes, change: Callable[[dict[str, Any]], object]) -> bytes:
    """A template file with its slots JSON changed by change, the payload checksum made valid again."""
    header = list(capture_template._HEADER.unpack_from(data))
    slots_length = header[7]
    start = capture_template.HEADER_SIZE
    slots = json.loads(data[start:start + slots_length])
    change(slots)
    new_slots = json.dumps(slots).encode()
    payload = new_slots + data[start + slots_length:]
    header[4] = hashlib.sha256(payload).digest()
    header[7] = len(new_slots)
    packed: bytes = capture_template._HEADER.pack(*header)
    return packed + payload


def _wrong_probe_digest(slots: dict[str, Any]) -> None:
    slots["probe_sha256"] = "0" * 64


def _shifted_color_slot(slots: dict[str, Any]) -> None:
    slots["colors"][0]["offset"] += 8


def _other_slot_key(slots: dict[str, Any]) -> None:
    slots["layout"][0]["key"] = "text" if slots["layout"][0]["key"] != "text" else "bg"


def _no_fade_slots(slots: dict[str, Any]) -> None:
    slots["fades"] = []


def _bad_path(slots: dict[str, Any]) -> None:
    slots["layout"][0]["path"] = [999]


@pytest.mark.parametrize(
    "damage",
    [
        lambda data: b"",
        lambda data: data[: capture_template.HEADER_SIZE],
        lambda data: data[:-1],
        lambda data: data + b"\0",
        lambda data: data[:-10] + bytes([data[-10] ^ 1]) + data[-9:],
        lambda data: b"XXXXXXXX" + data[8:],
        lambda data: data[:8] + struct.pack("<I", 99) + data[12:],
        lambda data: data[:16] + bytes(32) + data[48:],
        lambda data: _with_slots(data, _wrong_probe_digest),
        lambda data: _with_slots(data, _shifted_color_slot),
        lambda data: _with_slots(data, _other_slot_key),
        lambda data: _with_slots(data, _no_fade_slots),
        lambda data: _with_slots(data, lambda slots: slots.pop("layout")),
        lambda data: _with_slots(data, _bad_path),
    ],
    ids=["empty", "header-only", "truncated", "longer", "payload-byte", "magic", "version", "other-key",
         "probe-check", "slot-offset", "slot-key", "no-fade-slots", "no-layout-slots", "bad-path"],
)
def test_a_bad_template_file_is_a_miss_and_is_written_again(
    native: ModuleType, venice: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    damage: Callable[[bytes], bytes], caplog: pytest.LogCaptureFixture,
) -> None:
    """
    A damaged template, or one whose slots do not give its recorded probe capture, is a miss: the poster is captured
    with matplotlib (its PNG bytes) and the template is written again.
    """
    _make_template(venice, _random_theme(random.Random(5)))
    (path,) = sorted((tmp_path / "capture_templates").glob("*.mtpt"))
    path.write_bytes(damage(path.read_bytes()))
    monkeypatch.setattr(capture_template, "_TEMPLATES", {})
    monkeypatch.setattr(capture_template, "_ATTEMPTED", set())
    with caplog.at_level(logging.DEBUG, logger="maptoposter.render.capture_template"):
        rendered = _render(venice, tmp_path / "poster.png", "terracotta")
    assert "Capture template unreadable" in caplog.text or "cache miss: capture template" in caplog.text
    assert "Capture derived from its template" not in caplog.text
    assert capture_template.read_template(path.read_bytes(), path.stem).base.width > 0, "written again, valid"
    monkeypatch.setenv(render_native.NATIVE_RENDER_ENV, "0")
    assert _sha256(rendered) == _sha256(_render(venice, tmp_path / "matplotlib.png", "terracotta"))


def test_template_is_not_made_when_the_captures_differ_in_more_than_colors(venice: dict[str, Any]) -> None:
    """discover refuses a pair of captures that differ in anything but theme colors."""
    theme = _random_theme(random.Random(11))
    probe = capture_template.probe_theme(theme)
    base, probe_capture = _template_capture(venice, theme), _template_capture(venice, probe)
    key = "ab" * 32
    assert capture_template.discover(theme, base, probe, probe_capture, key).key == key
    layout = json.loads(probe_capture.layout_json)
    layout["layers"][0]["stroke_width"] += 1.0
    for bad in (
        replace(probe_capture, layout_json=json.dumps(layout)),
        replace(probe_capture, extras=probe_capture.extras[:-1] + bytes([probe_capture.extras[-1] ^ 1])),
        replace(probe_capture, width=probe_capture.width + 1),
    ):
        with pytest.raises(capture_template.TemplateError):
            capture_template.discover(theme, base, probe, bad, key)
    # The same capture twice: no color slot, so the template would give the base for any theme; refused.
    with pytest.raises(capture_template.TemplateError):
        capture_template.discover(theme, base, probe, base, key)


def test_probe_theme_colors_differ_from_the_theme_and_each_other() -> None:
    rng = random.Random(1)
    themes = [theme_lib.load_theme(name) for name in theme_lib.get_available_themes()]
    for theme in themes + [_random_theme(rng, _OPTIONAL_KEYS) for _ in range(50)]:
        values = cast("dict[str, object]", theme)
        probe = cast("dict[str, object]", capture_template.probe_theme(theme))
        assert list(probe) == list(values)
        colors = {k: capture_template.hex_rgb(v) for k, v in probe.items() if capture_template.hex_rgb(values[k]) is not None}
        assert len(set(colors.values())) == len(colors), "unique"
        for key, rgb in colors.items():
            theme_rgb = capture_template.hex_rgb(values[key])
            assert rgb is not None and theme_rgb is not None
            assert all(abs(a - b) >= 2 for a, b in zip(rgb, theme_rgb, strict=True))
        assert capture_template.theme_shape(cast("Theme", probe)) == capture_template.theme_shape(theme)


@pytest.mark.parametrize("change", ["routes", "terrain_grid", "cache-off"])
def test_no_template_key_for_gpx_topo_or_without_the_capture_cache(
    venice: dict[str, Any], monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    theme = theme_lib.load_theme("noir")
    assert capture_template.template_key(_bundle_path(venice), theme, _options(venice)) is not None
    changes: dict[str, Any] = {}
    if change == "routes":
        changes["routes"] = [_route(20, 0.004, 0.004)]
    elif change == "terrain_grid":
        changes["terrain_grid"] = _terrain(venice)
    else:
        monkeypatch.setenv(capture_cache.CAPTURE_CACHE_ENV, "0")
    assert capture_template.template_key(_bundle_path(venice), theme, _options(venice, **changes)) is None


def test_template_header_is_as_documented() -> None:
    """CAPTURE_FORMAT.md: a 120-byte header, magic MTPTMPL\\0, format version 1."""
    assert capture_template.HEADER_SIZE == 120
    assert capture_template.MAGIC == b"MTPTMPL\0"
    assert capture_template.FORMAT_VERSION == 1


def test_template_key_depends_on_the_keys_not_the_colors(venice: dict[str, Any]) -> None:
    bundle, options = _bundle_path(venice), _options(venice)
    noir, terracotta = theme_lib.load_theme("noir"), theme_lib.load_theme("terracotta")
    key = capture_template.template_key(bundle, noir, options)
    assert key == capture_template.template_key(bundle, terracotta, options)
    for other in ({**noir, "rail_core": "#123456"}, {**noir, "water": "blue"}, {**noir, "water": "#12345678"}):
        assert capture_template.template_key(bundle, cast("Theme", other), options) != key
    assert capture_template.template_key(bundle, noir, _options(venice, city="Other")) != key


def test_a_failing_probe_or_template_write_leaves_the_poster_unchanged(
    native: ModuleType, venice: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The template is optional: a probe that raises or a write that fails changes nothing in the poster."""
    good = _render(venice, tmp_path / "good.png")
    templates = tmp_path / "capture_templates"
    assert len(list(templates.glob("*.mtpt"))) == 1

    def fresh() -> None:
        monkeypatch.setattr(capture_template, "_TEMPLATES", {})
        monkeypatch.setattr(capture_template, "_ATTEMPTED", set())
        for path in [*_captures(tmp_path), *templates.glob("*.mtpt")]:
            path.unlink()

    def exploding(*_args: object, **_kwargs: object) -> Theme:
        raise RuntimeError("probe exploded")

    fresh()
    with monkeypatch.context() as mp:
        mp.setattr(capture_template, "probe_theme", exploding)
        assert _render(venice, tmp_path / "probe.png") == good
    assert not list(templates.glob("*.mtpt"))
    fresh()
    monkeypatch.setattr(capture_template, "template_path", lambda key: tmp_path / "good.png" / f"{key}.mtpt")
    with caplog.at_level(logging.WARNING):
        assert _render(venice, tmp_path / "write.png") == good
    assert "⚠ Capture template write failed" in caplog.text


# --- Text context (render.text_model) ----------------------------------------------------


@pytest.mark.parametrize("no_text", [False, True])
def test_capture_keeps_a_text_context_that_the_text_model_makes_again(venice: dict[str, Any], no_text: bool) -> None:
    """Each TEXT record of a full poster capture has its slot (with its role); the model makes every record again."""
    theme = theme_lib.load_theme("noir")
    options = _options(venice, display_city="Exampleville", display_country="Freedonia", no_text=no_text)
    fig, native_map, _, _ = poster._figure(read_bundle(venice["bundle"]), theme, options, native=True)
    assert native_map is not None
    capture = native_poster.capture(fig, theme["bg"], options.dpi, native_map)
    context = capture.text_context
    assert context is not None
    roles = [text_content.ROLE_CITY, text_content.ROLE_COUNTRY, text_content.ROLE_COORDINATES]
    assert [slot.role if slot else None for slot in context.slots] == [*([] if no_text else roles), text_content.ROLE_ATTRIBUTION]
    check = text_model.self_check(capture.extras, context)
    assert check.ok, check


# --- Cross-city templates (render.cross_template) ------------------------------------------

# Map B: another center and radius in the fixture's area (a bundle of its own).
POINT_B = (45.4384, 12.333)
DIST_B = 480.0
XTEMPLATE_HIT = "Capture derived from an x-template"


@pytest.fixture(scope="module")
def venice_b(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return _venice_bundle(tmp_path_factory, POINT_B, DIST_B)


@pytest.fixture(scope="module")
def venice_sparse(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Map B without the parks polygons and the rail lines."""
    return _venice_bundle(tmp_path_factory, POINT_B, DIST_B, without=("parks", "rail"))


def _xtemplates(tmp_path: Path) -> list[Path]:
    return sorted((tmp_path / "capture_xtemplates").glob("*.mtpx"))


def _new_process(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No capture or capture template file, and no template or x-template kept in this process: the x-template files stay."""
    for path in [*_captures(tmp_path), *(tmp_path / "capture_templates").glob("*.mtpt")]:
        path.unlink()
    monkeypatch.setattr(capture_template, "_TEMPLATES", {})
    monkeypatch.setattr(capture_template, "_ATTEMPTED", set())
    monkeypatch.setattr(cross_template, "_XTEMPLATES", {})
    monkeypatch.setattr(cross_template, "_ATTEMPTED", set())
    monkeypatch.setattr(cross_template, "_FIRST_DERIVED", {})


def _matplotlib_png(venice: dict[str, Any], out: Path, monkeypatch: pytest.MonkeyPatch, theme: str | Theme = "noir",
                    **changes: Any) -> bytes:
    """The poster drawn by matplotlib alone (MAPTOPOSTER_NATIVE_RENDER=0, no capture cache)."""
    with monkeypatch.context() as mp:
        mp.setenv(render_native.NATIVE_RENDER_ENV, "0")
        mp.setenv(capture_cache.CAPTURE_CACHE_ENV, "0")
        return _render(venice, out, theme, **changes)


@dataclass(frozen=True, slots=True)
class _Cross:
    derived: bytes
    matplotlib: bytes
    figures: list[str]
    log: str


def _cross(
    a: dict[str, Any], b: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
    a_theme: str | Theme = "noir", theme: str | Theme = "noir", **changes: Any,
) -> _Cross:
    """
    Map A's poster (it writes the x-template), then map B's with no capture or template of its own:
    B's PNG, B's PNG by matplotlib, the figures built for B, and the log of B's run.
    """
    _render(a, tmp_path / "a.png", a_theme, **changes)
    assert len(_xtemplates(tmp_path)) == 1
    _new_process(tmp_path, monkeypatch)
    caplog.clear()
    with monkeypatch.context() as mp, caplog.at_level(logging.DEBUG, logger="maptoposter.render.cross_template"):
        figures = _count_figures(mp)
        derived = _render(b, tmp_path / "b.png", theme, **changes)
    log = caplog.text
    return _Cross(derived, _matplotlib_png(b, tmp_path / "b-matplotlib.png", monkeypatch, theme, **changes), figures, log)


@pytest.mark.parametrize(
    ("a_theme", "theme", "changes"),
    [
        ("noir", "noir", {}),
        ("noir", "terracotta", {}),
        ("forest", "blueprint", {"width": 4.0, "height": 3.0}),
        ("noir", "noir", {"width": 3, "height": 5, "dpi": 120}),
        ("noir", "neon_cyberpunk", {"road_render": "separate", "road_twins": "keep"}),
        ("noir", "noir", {"road_twins": "keep"}),
        ("noir", "noir", {"no_text": True}),
    ],
    ids=["same-theme", "other-theme", "landscape", "int-size-dpi", "separate-keep", "keep-twins", "no-text"],
)
def test_a_new_map_is_derived_from_an_x_template_with_the_bytes_of_matplotlib(
    native: ModuleType, venice: dict[str, Any], venice_b: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture, a_theme: str, theme: str, changes: dict[str, Any],
) -> None:
    """Map B at A's size, theme shape and options: derived with no figure, the PNG of matplotlib."""
    cross = _cross(venice, venice_b, tmp_path, monkeypatch, caplog, a_theme, theme, **changes)
    assert XTEMPLATE_HIT in cross.log, cross.log
    assert cross.figures == [], "no matplotlib figure for map B"
    assert _sha256(cross.derived) == _sha256(cross.matplotlib)


def test_an_x_template_works_in_both_directions(
    native: ModuleType, venice: dict[str, Any], venice_b: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    cross = _cross(venice_b, venice, tmp_path, monkeypatch, caplog)
    assert XTEMPLATE_HIT in cross.log and cross.figures == []
    assert _sha256(cross.derived) == _sha256(cross.matplotlib)


def test_a_bundle_without_a_center_projects_the_point_with_pyproj(
    native: ModuleType, venice: dict[str, Any], venice_b: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    real_read_map = cross_template.read_map
    monkeypatch.setattr(cross_template, "read_map", lambda path: replace(real_read_map(path), center_xy=None))
    cross = _cross(venice, venice_b, tmp_path, monkeypatch, caplog)
    assert XTEMPLATE_HIT in cross.log and cross.figures == []
    assert _sha256(cross.derived) == _sha256(cross.matplotlib)


def test_map_b_without_layers_of_map_a_is_derived(
    native: ModuleType, venice_b: dict[str, Any], venice_sparse: dict[str, Any], tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """B has no parks and no rail: A's other layers only."""
    cross = _cross(venice_b, venice_sparse, tmp_path, monkeypatch, caplog)
    assert XTEMPLATE_HIT in cross.log and cross.figures == []
    assert _sha256(cross.derived) == _sha256(cross.matplotlib)


def test_map_b_with_a_line_layer_map_a_lacks_falls_back(
    native: ModuleType, venice_b: dict[str, Any], venice_sparse: dict[str, Any], tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """A has no rail (no style for it): B is captured with matplotlib."""
    cross = _cross(venice_sparse, venice_b, tmp_path, monkeypatch, caplog)
    assert "line layer rail not in map A" in cross.log
    assert XTEMPLATE_HIT not in cross.log and cross.figures
    assert _sha256(cross.derived) == _sha256(cross.matplotlib)


def test_map_b_with_a_road_class_map_a_lacks_falls_back(
    native: ModuleType, venice: dict[str, Any], venice_b: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """B's bundle read as drawing every road class (after A's x-template is written): B is captured with matplotlib."""
    _render(venice, tmp_path / "a.png")
    assert len(_xtemplates(tmp_path)) == 1
    _new_process(tmp_path, monkeypatch)
    real_read_map = cross_template.read_map

    def every_class(path: str) -> cross_template.MapSource:
        source = real_read_map(path)
        return replace(source, road_classes={mode: list(road_classes.ROAD_CLASSES) for mode in source.road_classes})

    monkeypatch.setattr(cross_template, "read_map", every_class)
    with caplog.at_level(logging.DEBUG, logger="maptoposter.render.cross_template"):
        rendered = _render(venice_b, tmp_path / "b.png")
    assert "not in map A" in caplog.text
    assert XTEMPLATE_HIT not in caplog.text
    assert _sha256(rendered) == _sha256(_matplotlib_png(venice_b, tmp_path / "b-matplotlib.png", monkeypatch))


# Invented display names (no places). derived: True (from the x-template), False (falls back), None (either).
TEXT_CORPUS = [
    ("Qwerty Vale", "Examplia", True),
    ("Ab", "Cd", True),
    ("Ñandú Öster-Çay", "Réunité Îles", True),
    ("Жёлтый Брод", "Примерия", True),
    ("Ωμέγα Λόφος", "Ελλάδεια", None),
    ("Zyx " * 12, "Examplia", None),
    ("東京風", "Examplia", False),
    ("Line\nBreak", "Examplia", False),
    ("Price $5$", "Examplia", False),
    ("Qwerty Vale", "", None),
]


@pytest.mark.parametrize(("city", "country", "derived"), TEXT_CORPUS, ids=[f"text-{i}" for i in range(len(TEXT_CORPUS))])
def test_text_corpus_through_the_derive_path(
    native: ModuleType, venice: dict[str, Any], venice_b: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture, city: str, country: str, derived: bool | None,
) -> None:
    """Map B's names through the text model: derived or not as expected, the PNG of matplotlib either way."""
    names = {"display_city": city, "display_country": country}
    _render(venice, tmp_path / "a.png")
    assert len(_xtemplates(tmp_path)) == 1
    _new_process(tmp_path, monkeypatch)
    with monkeypatch.context() as mp, caplog.at_level(logging.DEBUG, logger="maptoposter.render.cross_template"):
        figures = _count_figures(mp)
        rendered = _render(venice_b, tmp_path / "b.png", **names)
    if derived is not None:
        assert (XTEMPLATE_HIT in caplog.text) is derived, caplog.text
        assert (figures == []) is derived
    assert _sha256(rendered) == _sha256(_matplotlib_png(venice_b, tmp_path / "b-matplotlib.png", monkeypatch, **names))


def test_all_themes_of_a_new_map_derive_from_the_x_template(
    native: ModuleType, venice: dict[str, Any], venice_b: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """render_all_themes of map B: no figure; B's own capture template is made from its first two derived captures; matplotlib's PNGs."""
    _render(venice, tmp_path / "a.png")
    _new_process(tmp_path, monkeypatch)
    monkeypatch.setattr(config, "CACHE_DIR", venice_b["cache"])
    monkeypatch.setenv("CACHE_DIR", str(venice_b["cache"]))
    monkeypatch.setattr(parallel, "_PREPARED_CACHE_MEMO", {})
    jobs, options = _jobs(tmp_path, ALL_THEMES, "first"), _options(venice_b)
    references = _matplotlib_posters(venice_b, monkeypatch, _jobs(tmp_path, ALL_THEMES, "reference"), options)
    figures = _count_figures(monkeypatch)
    with caplog.at_level(logging.DEBUG, logger="maptoposter.render.cross_template"):
        list(parallel.render_all_themes(venice_b["bundle"].stem, jobs, options, verbose=False))
    assert figures == []
    assert caplog.text.count(XTEMPLATE_HIT) == 2, "the first theme and the second (B's template); the rest from that template"
    assert len(list((tmp_path / "capture_templates").glob("*.mtpt"))) == 1
    assert len(_captures(tmp_path)) == len(ALL_THEMES)
    for job, reference in zip(jobs, references, strict=True):
        assert _sha256(Path(job.output_file).read_bytes()) == _sha256(reference)


# --- derive_capture: every check that refuses -----------------------------------------------


def _xtemplate_of(venice: dict[str, Any], tmp_path: Path) -> cross_template.XTemplate:
    _render(venice, tmp_path / "a.png")
    (path,) = _xtemplates(tmp_path)
    return cross_template.read_xtemplate(path.read_bytes(), path.stem)


def _next_up(m: cross_template.Matrix) -> cross_template.Matrix:
    r0, r1, r2 = m
    return ((float(np.nextafter(r0[0], np.inf)), r0[1], r0[2]), r1, r2)


def _fades(xt: cross_template.XTemplate, **changes: Any) -> cross_template.XTemplate:
    return replace(xt, map=replace(xt.map, fades=tuple(replace(f, **changes) for f in xt.map.fades)))


TAMPERS: dict[str, Callable[[cross_template.XTemplate], cross_template.XTemplate]] = {
    "trans-data-ulp": lambda xt: replace(xt, map=replace(xt.map, trans_data=_next_up(xt.map.trans_data))),
    "trans-axes-ulp": lambda xt: replace(xt, map=replace(xt.map, trans_axes=_next_up(xt.map.trans_axes))),
    "flip": lambda xt: replace(xt, map=replace(xt.map, flip=_next_up(xt.map.flip))),
    "limits": lambda xt: replace(xt, map=replace(xt.map, xlim=(xt.map.xlim[0] + 1.0, xt.map.xlim[1]))),
    "fade-not-fast": lambda xt: _fades(xt, fast=False),
    "fade-interpolation": lambda xt: _fades(xt, interpolation="bilinear"),
    "fade-extent": lambda xt: _fades(xt, extent=(0.0, 1.0, 0.0, 1.0)),
    "fade-clip-box": lambda xt: _fades(xt, clip_box=(0.0, 0.0, 1.0, 1.0)),
    "no-fades": lambda xt: replace(xt, map=replace(xt.map, fades=())),
    "text-slot-missing": lambda xt: replace(xt, text=replace(xt.text, slots=xt.text.slots[:-1])),
    "figure-box": lambda xt: replace(xt, map=replace(xt.map, figure_box=(0.0, 0.0, 1.0, 1.0))),
}


@pytest.mark.parametrize("tamper", list(TAMPERS), ids=list(TAMPERS))
def test_derive_capture_refuses_a_context_it_cannot_check(
    native: ModuleType, venice: dict[str, Any], venice_b: dict[str, Any], tmp_path: Path, tamper: str
) -> None:
    xt = _xtemplate_of(venice, tmp_path)
    source = cross_template.read_map(_bundle_path(venice_b))
    assert source.center_xy is not None
    theme, options = theme_lib.load_theme("noir"), _options(venice_b)
    cross_template.derive_capture(xt, theme, options, source, source.center_xy)  # the untampered x-template derives
    with pytest.raises(cross_template.Unsupported):
        cross_template.derive_capture(TAMPERS[tamper](xt), theme, options, source, source.center_xy)


def test_derive_capture_refuses_a_gradient_that_is_not_a_hex_color_or_missing_extensions(
    native: ModuleType, venice: dict[str, Any], venice_b: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    xt = _xtemplate_of(venice, tmp_path)
    source = cross_template.read_map(_bundle_path(venice_b))
    assert source.center_xy is not None
    options = _options(venice_b)
    named: Theme = {**theme_lib.load_theme("noir"), "gradient_color": "white"}
    with pytest.raises(cross_template.Unsupported):
        cross_template.derive_capture(xt, named, options, source, source.center_xy)
    monkeypatch.setattr(text_model, "matplotlib_extension", lambda name: None)
    with pytest.raises(cross_template.Unsupported):
        cross_template.derive_capture(xt, theme_lib.load_theme("noir"), options, source, source.center_xy)


def test_derive_never_raises(
    native: ModuleType, venice: dict[str, Any], venice_b: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Any error in a derive is a miss (debug log): None, and matplotlib captures the poster."""
    _render(venice, tmp_path / "a.png")
    _new_process(tmp_path, monkeypatch)

    def exploding(path: str) -> cross_template.MapSource:
        raise RuntimeError("read exploded")

    monkeypatch.setattr(cross_template, "read_map", exploding)
    with caplog.at_level(logging.DEBUG, logger="maptoposter.render.cross_template"):
        assert cross_template.derive(_bundle_path(venice_b), theme_lib.load_theme("noir"), _options(venice_b)) is None
    assert "capture not derived (RuntimeError: read exploded)" in caplog.text


def test_x_template_save_writes_nothing_when_its_check_capture_differs(
    native: ModuleType, venice: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """The check capture of save (matplotlib, another center and theme) must be the derived one: else no x-template."""
    real = cross_template.derive_capture
    calls: list[int] = []

    def off_on_check(*args: Any) -> capture_cache.CapturedPoster:
        poster = real(*args)
        calls.append(1)
        return replace(poster, width=poster.width + 1) if len(calls) == 2 else poster

    monkeypatch.setattr(cross_template, "derive_capture", off_on_check)
    with caplog.at_level(logging.DEBUG, logger="maptoposter.render.cross_template"):
        _render(venice, tmp_path / "a.png")
    assert "the derived check capture is not matplotlib's" in caplog.text
    assert _xtemplates(tmp_path) == []


# --- X-template files --------------------------------------------------------------------------


def _with_context(data: bytes, change: Callable[[dict[str, Any]], object]) -> bytes:
    """An x-template file with its context JSON changed by change, the payload checksum made valid again."""
    header = list(cross_template._HEADER.unpack_from(data))
    context_length = header[5]
    start = cross_template.HEADER_SIZE
    context = json.loads(data[start:start + context_length])
    change(context)
    new_context = json.dumps(context).encode()
    payload = new_context + data[start + context_length:]
    header[4] = hashlib.sha256(payload).digest()
    header[5] = len(new_context)
    packed: bytes = cross_template._HEADER.pack(*header)
    return packed + payload


def _with_template_byte(data: bytes) -> bytes:
    """The last byte of the embedded template file flipped, the x-template checksum made valid again."""
    header = list(cross_template._HEADER.unpack_from(data))
    payload = data[cross_template.HEADER_SIZE:-1] + bytes([data[-1] ^ 1])
    header[4] = hashlib.sha256(payload).digest()
    packed: bytes = cross_template._HEADER.pack(*header)
    return packed + payload


def _bad_matrix(context: dict[str, Any]) -> None:
    context["map"]["trans_data"] = [[1, 2], [3]]


def _string_fade(context: dict[str, Any]) -> None:
    context["map"]["fades"][0]["fast"] = "yes"


def _bad_template_key(context: dict[str, Any]) -> None:
    context["template_key"] = "zz"


@pytest.mark.parametrize(
    "damage",
    [
        lambda data: b"",
        lambda data: data[: cross_template.HEADER_SIZE],
        lambda data: data[:-1],
        lambda data: data + b"\0",
        lambda data: data[:-10] + bytes([data[-10] ^ 1]) + data[-9:],
        lambda data: b"XXXXXXXX" + data[8:],
        lambda data: data[:8] + struct.pack("<I", 99) + data[12:],
        lambda data: data[:12] + struct.pack("<I", 95) + data[16:],
        lambda data: data[:16] + bytes(32) + data[48:],
        lambda data: _with_context(data, lambda context: context.pop("map")),
        lambda data: _with_context(data, _bad_matrix),
        lambda data: _with_context(data, _string_fade),
        lambda data: _with_context(data, _bad_template_key),
        _with_template_byte,
    ],
    ids=["empty", "header-only", "truncated", "longer", "payload-byte", "magic", "version", "header-size", "other-key",
         "no-map", "bad-matrix", "string-flag", "bad-template-key", "template-byte"],
)
def test_a_bad_x_template_file_is_a_miss_and_is_written_again(
    native: ModuleType, venice: dict[str, Any], venice_b: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    damage: Callable[[bytes], bytes], caplog: pytest.LogCaptureFixture,
) -> None:
    _render(venice, tmp_path / "a.png")
    (path,) = _xtemplates(tmp_path)
    path.write_bytes(damage(path.read_bytes()))
    _new_process(tmp_path, monkeypatch)
    with caplog.at_level(logging.DEBUG, logger="maptoposter.render.cross_template"):
        rendered = _render(venice_b, tmp_path / "b.png")
    assert "X-template unreadable" in caplog.text or "cache miss: x-template" in caplog.text
    assert XTEMPLATE_HIT not in caplog.text
    assert cross_template.read_xtemplate(path.read_bytes(), path.stem).key == path.stem, "written again (from map B), valid"
    assert _sha256(rendered) == _sha256(_matplotlib_png(venice_b, tmp_path / "matplotlib.png", monkeypatch))


def test_an_x_template_of_another_runtime_is_a_miss(
    native: ModuleType, venice: dict[str, Any], venice_b: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An upgrade (another runtime digest: versions, code): another key, so the old file is not read; matplotlib captures B."""
    _render(venice, tmp_path / "a.png")
    (old,) = _xtemplates(tmp_path)
    _new_process(tmp_path, monkeypatch)
    capture_cache._runtime_digest.cache_clear()
    try:
        with monkeypatch.context() as mp, caplog.at_level(logging.DEBUG, logger="maptoposter.render.cross_template"):
            mp.setattr(capture_cache, "_code_digest", lambda: b"upgraded code")
            rendered = _render(venice_b, tmp_path / "b.png")
    finally:
        capture_cache._runtime_digest.cache_clear()
    assert XTEMPLATE_HIT not in caplog.text
    assert len(_xtemplates(tmp_path)) == 2 and old in _xtemplates(tmp_path), "B's run writes the x-template of the new key"
    assert _sha256(rendered) == _sha256(_matplotlib_png(venice_b, tmp_path / "matplotlib.png", monkeypatch))


def test_capture_cache_off_reads_and_writes_no_x_template(
    native: ModuleType, venice: dict[str, Any], venice_b: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _render(venice, tmp_path / "a.png")
    (path,) = _xtemplates(tmp_path)
    _new_process(tmp_path, monkeypatch)
    monkeypatch.setenv(capture_cache.CAPTURE_CACHE_ENV, "0")
    assert cross_template.xtemplate_key(theme_lib.load_theme("noir"), _options(venice_b)) is None
    path.unlink()
    with caplog.at_level(logging.DEBUG, logger="maptoposter.render.cross_template"):
        _render(venice_b, tmp_path / "b.png")
        _render(venice, tmp_path / "a2.png")
    assert XTEMPLATE_HIT not in caplog.text
    assert _xtemplates(tmp_path) == []


def test_x_template_header_is_as_documented() -> None:
    """CAPTURE_FORMAT.md: a 96-byte header, magic MTPXTPL\\0, format version 1."""
    assert cross_template.HEADER_SIZE == 96
    assert cross_template.MAGIC == b"MTPXTPL\0"
    assert cross_template.FORMAT_VERSION == 1


def test_x_template_key_has_no_map_but_every_other_option(venice: dict[str, Any], venice_b: dict[str, Any]) -> None:
    noir, terracotta = theme_lib.load_theme("noir"), theme_lib.load_theme("terracotta")
    named_water: Theme = {**noir, "water": "blue"}
    key = cross_template.xtemplate_key(noir, _options(venice))
    assert key is not None
    for same in (_options(venice_b), _options(venice, city="Other", country="Elsewhere", display_city="X", name_label="Y")):
        assert cross_template.xtemplate_key(noir, same) == key
    assert cross_template.xtemplate_key(terracotta, _options(venice)) == key, "theme colors are template slots"
    others = [
        cross_template.xtemplate_key(noir, _options(venice, width=4.0)),
        cross_template.xtemplate_key(noir, _options(venice, dpi=101)),
        cross_template.xtemplate_key(noir, _options(venice, road_render="separate")),
        cross_template.xtemplate_key(noir, _options(venice, no_text=True)),
        cross_template.xtemplate_key(named_water, _options(venice)),
    ]
    assert key not in others and len(set(others)) == len(others)
    assert cross_template.xtemplate_key(noir, _options(venice, output_format="svg")) is None
    assert cross_template.xtemplate_key(noir, _options(venice, routes=[_route(20, 0.004, 0.004)])) is None
