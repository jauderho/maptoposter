"""render.native_poster: the native PNG renderer, its eligibility and its fallbacks to matplotlib.

The posters come from the Venice fixture bundle (prepared offline, as in
test_bundle). Tests that render natively skip without the extension; the
eligibility and fallback tests that fake the extension do not need it.
"""

import json
import logging
import multiprocessing
import socket
import struct
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import Any

import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox
import pytest
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.collections import LineCollection
from matplotlib.contour import ContourSet
from matplotlib.figure import Figure
from numpy.typing import NDArray
from pyproj import Transformer
from shapely.geometry import LineString

from maptoposter import config, parallel, prepare
from maptoposter import layers as layers_lib
from maptoposter import themes as theme_lib
from maptoposter.bundle import bundle_arrays, read_bundle, write_bundle
from maptoposter.fetch import osm
from maptoposter.options import RenderOptions
from maptoposter.prepare import PreparedData
from maptoposter.render import native_poster, poster, roads
from maptoposter.render import native as render_native
from maptoposter.render import terrain as render_terrain
from maptoposter.render.native_poster import UnsupportedDrawError
from maptoposter.render.roads import RoadTwins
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
    cache_dir = tmp_path_factory.mktemp("native-cache")
    graph: nx.MultiDiGraph = ox.load_graphml(FIXTURE_DIR / "graph.graphml.gz")
    features = {p.stem: gpd.read_file(p) for p in sorted(FIXTURE_DIR.glob("*.gpkg"))}
    features["rail"] = _rail()
    # layers.json with a core stroke on rail (a second line collection of the same bundle lines).
    config_text = Path(layers_lib.LAYERS_CONFIG_FILE).read_text().replace('"core_key": "rail_core"', '"core_key": "road_motorway"')
    assert "road_motorway" in config_text
    layers_file = tmp_path_factory.mktemp("native-layers") / "layers.json"
    layers_file.write_text(config_text)

    def fake_features(point: tuple[float, float], dist: float, tags: dict[str, Any], name: str) -> gpd.GeoDataFrame:
        return features.get(name, gpd.GeoDataFrame(geometry=[], crs="EPSG:4326"))

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(socket, "getaddrinfo", _no_network)
        mp.setattr(config, "CACHE_DIR", cache_dir)
        mp.setattr(osm, "fetch_streets", lambda point, dist: graph)
        mp.setattr(osm, "fetch_features", fake_features)
        mp.setattr(layers_lib, "LAYERS_CONFIG_FILE", str(layers_file))
        layers = layers_lib.load_layers_config()
        built = prepare.prepare_render_data(POINT, DIST, layers)
    bundle_path = built.get("bundle_path")
    assert bundle_path is not None and Path(bundle_path).is_file()
    return {"cache": cache_dir, "layers": layers, "bundle": Path(bundle_path)}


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
    monkeypatch.delenv(native_poster.NATIVE_RENDER_ENV, raising=False)
    native_poster._native_render_poster_png.cache_clear()
    yield
    native_poster._native_render_poster_png.cache_clear()


def _options(venice: dict[str, Any], **changes: Any) -> RenderOptions:
    # Small posters: 3 x 4 in at 100 dpi.
    options = RenderOptions(POINT, DIST, "png", venice["layers"], city="Venice", country="Italy", width=3.0, height=4.0, dpi=100)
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
    monkeypatch.setenv(native_poster.NATIVE_RENDER_ENV, "0")
    matplotlib_bytes = _render(venice, tmp_path / "matplotlib.png", theme, **changes)
    monkeypatch.delenv(native_poster.NATIVE_RENDER_ENV)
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
        setattr(module, "render_poster_png", render)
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
    monkeypatch.setenv(native_poster.NATIVE_RENDER_ENV, "0")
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
    monkeypatch.setenv(native_poster.NATIVE_RENDER_ENV, "0")
    poster.render_poster(_odd_edges_bundle(venice, tmp_path), theme, str(tmp_path / "matplotlib.png"), options)
    assert (tmp_path / "native.png").read_bytes() == (tmp_path / "matplotlib.png").read_bytes()


@pytest.mark.parametrize("twins", ["keep", "drop"])
def test_a_failing_native_separate_render_falls_back_with_a_warning(
    venice: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
    twins: str,
) -> None:
    """The extension raising: a warning, and matplotlib draws the same poster (the stand-in edges filled in)."""
    theme = _class_colored_theme()
    monkeypatch.setenv(native_poster.NATIVE_RENDER_ENV, "0")
    reference = _render(venice, tmp_path / "reference.png", theme, road_render="separate", road_twins=twins)
    monkeypatch.delenv(native_poster.NATIVE_RENDER_ENV)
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
    monkeypatch.setenv(native_poster.NATIVE_RENDER_ENV, "0")
    reference = _render(venice, tmp_path / "reference.png", terrain_grid=grid)
    monkeypatch.delenv(native_poster.NATIVE_RENDER_ENV)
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
    monkeypatch.setenv(native_poster.NATIVE_RENDER_ENV, "0")
    data = _render(venice, tmp_path / "reference.png")
    monkeypatch.delenv(native_poster.NATIVE_RENDER_ENV)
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

    setattr(native_poster, "save_png", spy)
    parallel._render_worker(theme, key, out, options)
    return used == [True], native_poster.render_threads()


def test_all_themes_worker_draws_natively_on_one_thread(
    native: ModuleType, venice: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    theme = theme_lib.load_theme("neon_cyberpunk")
    key = venice["bundle"].stem
    options = _options(venice)
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
        drew, threads = pool.submit(_worker_render, str(venice["cache"]), theme, key, str(tmp_path / "w.png"), options).result()
    assert (drew, threads) == (True, 1)
    monkeypatch.setenv(native_poster.NATIVE_RENDER_ENV, "0")
    poster.render_poster(read_bundle(venice["bundle"]), theme, str(tmp_path / "m.png"), options)
    assert (tmp_path / "w.png").read_bytes() == (tmp_path / "m.png").read_bytes()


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
        assert roads._combined_road_classes(offsets, classes, edges) == want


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
    update_methods: Callable[[], None] = getattr(renderer, "_update_methods")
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
