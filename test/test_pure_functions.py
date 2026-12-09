"""Offline unit tests for pure / near-pure functions in maptoposter."""

import io
import math
import re
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, cast

import geopandas as gpd
import matplotlib
import networkx as nx
import numpy as np
import osmnx as ox
import pytest
import shapely
from matplotlib.backend_bases import RendererBase
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from matplotlib.patches import Rectangle
from matplotlib.path import Path as MplPath
from PIL import Image
from pyproj import Transformer
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box

from maptoposter import cache as pickle_cache
from maptoposter import cli, config, prepare, road_classes
from maptoposter import layers as layers_lib
from maptoposter import themes as theme_lib
from maptoposter.features import FeatureLayer
from maptoposter.fetch import ocean
from maptoposter.options import RenderOptions
from maptoposter.render import bands, fades, poster, roads, text_content
from maptoposter.render import png as render_png

ROAD_CLASSES = ("motorway", "primary", "secondary", "tertiary", "residential", "default")
THEME_KEYS = ("bg", "text", "gradient_color", "water", "parks", *(f"road_{c}" for c in ROAD_CLASSES))

# These hashes are part of on-disk prepared-cache keys. If a refactor changes
# them, every user's prepared cache is silently invalidated: change on purpose only.
PINNED_DEFAULT_LAYERS_HASH = "a1409fc7"
PINNED_REPO_LAYERS_HASH = "a1409fc7"


# --- is_latin_script ---


@pytest.mark.parametrize("text", ["", "Paris", "São Paulo", "12345", "!!! 42 ???"])
def test_is_latin_script_true(text: str) -> None:
    assert text_content.is_latin_script(text) is True


@pytest.mark.parametrize("text", ["東京", "กรุงเทพมหานคร", "القاهرة"])
def test_is_latin_script_false_for_non_latin(text: str) -> None:
    assert text_content.is_latin_script(text) is False


def test_is_latin_script_ratio_exactly_080_is_false() -> None:
    assert text_content.is_latin_script("abcd東") is False


def test_is_latin_script_ratio_090_is_true() -> None:
    assert text_content.is_latin_script("abcdefghi東") is True


# --- text_content: the poster strings and font sizes ---


@pytest.mark.parametrize(("city", "expected"), [("Qx", "Q  X"), ("Ñu 7", "Ñ  U     7"), ("架空市", "架空市"), ("", "")])
def test_city_text_spaces_latin_names_only(city: str, expected: str) -> None:
    assert text_content.city_text(city) == expected


@pytest.mark.parametrize(
    ("city", "scale", "expected"),
    [("Exampleton", 1.0, 60.0), ("Exampletown", 1.0, 60 * 10 / 11), ("x" * 100, 1.0, 10.0), ("Qx", 0.5, 30.0)],
)
def test_city_font_size_shrinks_long_names_to_a_floor(city: str, scale: float, expected: float) -> None:
    assert text_content.city_font_size(city, scale) == expected


@pytest.mark.parametrize(
    ("point", "expected"),
    [
        ((12.5, 3.25), "12.5000° N / 3.2500° E"),
        ((-12.5, 3.25), "12.5000° S / 3.2500° E"),
        ((12.5, -3.25), "12.5000° N / 3.2500° W"),
        ((-0.00001, -0.00001), "0.0000° S / 0.0000° W"),
    ],
)
def test_coordinates_text(point: tuple[float, float], expected: str) -> None:
    assert text_content.coordinates_text(point) == expected


def test_attribution_text_adds_the_elevation_credit() -> None:
    assert text_content.attribution_text(None) == "© OpenStreetMap contributors"
    assert text_content.attribution_text("Elevation X") == "© OpenStreetMap contributors · Elevation X"


# --- _classify_highway ---


@pytest.mark.parametrize(
    ("tag", "expected"),
    [
        ("motorway", "motorway"),
        ("motorway_link", "motorway"),
        ("trunk", "primary"),
        ("trunk_link", "primary"),
        ("primary", "primary"),
        ("primary_link", "primary"),
        ("secondary", "secondary"),
        ("secondary_link", "secondary"),
        ("tertiary", "tertiary"),
        ("tertiary_link", "tertiary"),
        ("residential", "residential"),
        ("living_street", "residential"),
        ("unclassified", "residential"),
        ("footway", "default"),
        ("service", "default"),
        ("", "default"),
    ],
)
def test_classify_highway_string(tag: str, expected: str) -> None:
    assert road_classes._classify_highway(tag) == expected


def test_classify_highway_list_uses_first_element() -> None:
    assert road_classes._classify_highway(["motorway", "residential"]) == "motorway"


def test_classify_highway_empty_list_is_residential() -> None:
    assert road_classes._classify_highway([]) == "residential"


def test_classify_highway_none_is_residential() -> None:
    assert road_classes._classify_highway(None) == "residential"


# --- _theme_road_colors ---


def test_theme_road_colors_maps_all_classes() -> None:
    theme = cast("theme_lib.Theme", {f"road_{c}": f"#{i:06x}" for i, c in enumerate(ROAD_CLASSES)})
    assert roads._theme_road_colors(theme) == {c: f"#{i:06x}" for i, c in enumerate(ROAD_CLASSES)}


# --- _layers_config_hash ---


def test_layers_hash_is_8_lowercase_hex() -> None:
    assert re.fullmatch(r"[0-9a-f]{8}", layers_lib._layers_config_hash(layers_lib.DEFAULT_LAYERS_CONFIG))


def test_layers_hash_independent_of_key_order() -> None:
    assert layers_lib._layers_config_hash({"a": 1, "b": {"x": 1, "y": 2}}) == layers_lib._layers_config_hash({"b": {"y": 2, "x": 1}, "a": 1})


def test_layers_hash_changes_with_content() -> None:
    assert layers_lib._layers_config_hash({"a": 1}) != layers_lib._layers_config_hash({"a": 2})


def test_layers_hash_default_config_is_pinned() -> None:
    assert layers_lib._layers_config_hash(layers_lib.DEFAULT_LAYERS_CONFIG) == PINNED_DEFAULT_LAYERS_HASH


def test_layers_hash_repo_layers_json_is_pinned() -> None:
    assert layers_lib._layers_config_hash(layers_lib.load_layers_config()) == PINNED_REPO_LAYERS_HASH


# --- _ocean_bbox ---


def test_ocean_bbox_equator_deltas() -> None:
    dist = 5000.0
    _minx, _miny, maxx, maxy = ocean._ocean_bbox((0.0, 0.0), dist)
    expected = dist / 111320 * 1.2
    assert maxx == pytest.approx(expected)
    assert maxy == pytest.approx(expected)


def test_ocean_bbox_symmetric_around_point() -> None:
    lat, lon = 48.85, 2.35
    minx, miny, maxx, maxy = ocean._ocean_bbox((lat, lon), 10000.0)
    assert (minx + maxx) / 2 == pytest.approx(lon)
    assert (miny + maxy) / 2 == pytest.approx(lat)


def test_ocean_bbox_lon_span_wider_at_high_latitude() -> None:
    minx, miny, maxx, maxy = ocean._ocean_bbox((60.0, 10.0), 10000.0)
    dlat = (maxy - miny) / 2
    dlon = (maxx - minx) / 2
    assert dlon == pytest.approx(dlat / math.cos(math.radians(60.0)))
    assert dlon > dlat


# --- get_crop_limits ---


def _crop_halves(size: tuple[float, float], dist: float) -> tuple[float, float]:
    lat, lon = 40.0, -74.0
    xlim, ylim = poster.get_crop_limits("EPSG:3857", (lat, lon), Figure(figsize=size), dist)
    return (xlim[1] - xlim[0]) / 2, (ylim[1] - ylim[0]) / 2


def test_crop_limits_portrait() -> None:
    half_x, half_y = _crop_halves((12, 16), 1000.0)
    assert half_y == pytest.approx(1000.0)
    assert half_x == pytest.approx(1000.0 * 12 / 16)


def test_crop_limits_landscape() -> None:
    half_x, half_y = _crop_halves((16, 12), 1000.0)
    assert half_x == pytest.approx(1000.0)
    assert half_y == pytest.approx(1000.0 / (16 / 12))


def test_crop_limits_square() -> None:
    half_x, half_y = _crop_halves((10, 10), 1000.0)
    assert half_x == pytest.approx(1000.0)
    assert half_y == pytest.approx(1000.0)


def test_crop_limits_centered_on_projected_point() -> None:
    lat, lon = 35.68, 139.69
    xlim, ylim = poster.get_crop_limits("EPSG:3857", (lat, lon), Figure(figsize=(12, 16)), 500.0)
    cx, cy = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True).transform(lon, lat)
    assert (xlim[0] + xlim[1]) / 2 == pytest.approx(cx)
    assert (ylim[0] + ylim[1]) / 2 == pytest.approx(cy)


# --- generate_output_filename ---


def test_output_filename_pattern_and_normalisation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    posters = tmp_path / "posters"
    monkeypatch.setattr(cli, "POSTERS_DIR", str(posters))
    result = Path(cli.generate_output_filename("New York", "noir", "PNG"))
    assert result.parent == posters
    assert re.fullmatch(r"new_york_noir_\d{8}_\d{6}\.png", result.name)


def test_output_filename_creates_posters_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    posters = tmp_path / "nested_posters"
    monkeypatch.setattr(cli, "POSTERS_DIR", str(posters))
    cli.generate_output_filename("Paris", "noir", "svg")
    assert posters.is_dir()


# --- get_available_themes ---


def test_available_themes_sorted_and_json_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("zeta.json", "alpha.json", "notes.txt", "mid.json.bak"):
        (tmp_path / name).write_text("{}")
    monkeypatch.setattr(theme_lib, "THEMES_DIR", str(tmp_path))
    assert theme_lib.get_available_themes() == ["alpha", "zeta"]


def test_available_themes_missing_dir_created_and_empty(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    themes = tmp_path / "themes"
    monkeypatch.setattr(theme_lib, "THEMES_DIR", str(themes))
    assert theme_lib.get_available_themes() == []
    assert themes.is_dir()


def test_available_themes_repo_contains_known_themes() -> None:
    available = theme_lib.get_available_themes()
    assert "noir" in available
    assert "terracotta" in available


# --- load_theme ---


def test_load_theme_missing_falls_back_to_terracotta(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(theme_lib, "THEMES_DIR", str(tmp_path))
    theme = theme_lib.load_theme("does_not_exist")
    assert theme["name"] == "Terracotta"
    assert set(THEME_KEYS) <= set(theme)


def test_load_theme_existing_has_required_keys() -> None:
    theme = theme_lib.load_theme("noir")
    assert set(THEME_KEYS) <= set(theme)


# --- load_layers_config ---


def test_load_layers_config_missing_returns_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(layers_lib, "LAYERS_CONFIG_FILE", str(tmp_path / "nope.json"))
    assert layers_lib.load_layers_config() is layers_lib.DEFAULT_LAYERS_CONFIG


def test_load_layers_config_repo_file_has_layer_sections() -> None:
    config = layers_lib.load_layers_config()
    assert "polygon_layers" in config
    assert "line_layers" in config


# --- cache_get / cache_set ---


def test_cache_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    value = {"a": [1, 2, 3], "b": ("x", 1.5)}
    pickle_cache.cache_set("key1", value)
    assert pickle_cache.cache_get("key1") == value


def test_cache_get_missing_key_is_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    assert pickle_cache.cache_get("absent") is None


def test_cache_get_corrupt_file_raises_cache_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    (tmp_path / "bad.pkl").write_bytes(b"this is not a pickle")
    with pytest.raises(pickle_cache.CacheError):
        pickle_cache.cache_get("bad")


# --- _polygon_layer / _line_segments projection ---

# A layer just west of the UTM 32/33 boundary (12°E), drawn on a map whose
# roads are in zone 33. Per-layer UTM estimation would pick zone 32 for it.
BOUNDARY_CRS = "EPSG:32633"


def test_polygon_paths_use_passed_crs_near_utm_zone_boundary() -> None:
    gdf = gpd.GeoDataFrame(geometry=[box(11.985, 45.0, 11.995, 45.01)], crs="EPSG:4326")
    layer = prepare._polygon_layer(FeatureLayer.from_frame(gdf), BOUNDARY_CRS)
    assert layer is not None
    paths = layer.paths()
    expected = gdf.to_crs(BOUNDARY_CRS).geometry.iloc[0].normalize()
    assert len(paths) == 1
    assert np.array_equal(paths[0].vertices, np.asarray(expected.exterior.coords)[:, :2])


def _polygon_paths_per_geometry(gdf: gpd.GeoDataFrame, crs: str) -> list[MplPath]:
    """Reference: the pre-vectorization _polygon_layer paths (one make_compound_path per polygon)."""
    polys = gdf[gdf.geometry.type.isin(["Polygon", "MultiPolygon"])].to_crs(crs)
    paths: list[MplPath] = []
    for geom in polys.geometry:
        if geom is None or geom.is_empty:
            continue
        geom = geom.normalize()
        for poly in geom.geoms if geom.geom_type == "MultiPolygon" else (geom,):
            paths.append(
                MplPath.make_compound_path(
                    MplPath(np.asarray(poly.exterior.coords)[:, :2], closed=True),
                    *[MplPath(np.asarray(ring.coords)[:, :2], closed=True) for ring in poly.interiors],
                )
            )
    return paths


def _ring(cx: float, cy: float, r: float, n: int) -> list[tuple[float, float]]:
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return list(zip((cx + r * np.cos(t)).tolist(), (cy + r * np.sin(t)).tolist(), strict=True))


def test_polygon_paths_match_per_geometry_compound_paths() -> None:
    hole = [(11.991, 45.001), (11.992, 45.001), (11.992, 45.002), (11.991, 45.002)]
    geometries = [
        box(11.99, 45.0, 11.995, 45.005),
        Polygon(_ring(11.99, 45.0, 0.01, 300), [_ring(11.99, 45.0, 0.002, 40), _ring(11.995, 45.0, 0.001, 7)]),
        None,
        Polygon(),
        MultiPolygon([Polygon(box(11.99, 45.0, 11.995, 45.005).exterior.coords, [hole]), box(12.0, 45.0, 12.001, 45.001)]),
        LineString([(11.985, 45.0), (11.995, 45.01)]),
        Point(11.99, 45.0),
        Polygon([(11.99, 45.0, 1.0), (11.995, 45.0, 2.0), (11.995, 45.005, 3.0)]),
        shapely.from_wkt("MULTIPOLYGON (((11.99 45, 11.995 45, 11.995 45.005, 11.99 45)), EMPTY)"),
        MultiPolygon(),
        Polygon(_ring(12.0, 45.0, 0.01, 200)),
    ]
    gdf = gpd.GeoDataFrame(geometry=geometries, crs="EPSG:4326")
    layer = prepare._polygon_layer(FeatureLayer.from_frame(gdf), BOUNDARY_CRS)
    expected = _polygon_paths_per_geometry(gdf, BOUNDARY_CRS)
    assert layer is not None and len(layer) == len(expected) == 8
    paths = layer.paths()
    for got, want in zip(paths, expected, strict=True):
        got_attrs, want_attrs = vars(got).copy(), vars(want).copy()
        got_v, want_v = np.asarray(got_attrs.pop("_vertices")), np.asarray(want_attrs.pop("_vertices"))
        assert got_v.dtype == want_v.dtype and got_v.shape == want_v.shape
        assert np.array_equal(got_v.view(np.uint64), want_v.view(np.uint64))
        got_c, want_c = np.asarray(got_attrs.pop("_codes")), np.asarray(want_attrs.pop("_codes"))
        assert got_c.dtype == want_c.dtype and np.array_equal(got_c, want_c)
        # _should_simplify, _simplify_threshold, _interpolation_steps, _readonly: same values and types.
        assert got_attrs == want_attrs
        assert [type(v) for v in got_attrs.values()] == [type(v) for v in want_attrs.values()]


@pytest.mark.parametrize("geometries", [[None], [Polygon()], [LineString([(11.985, 45.0), (11.995, 45.01)])]])
def test_polygon_paths_none_without_polygons(geometries: list[object]) -> None:
    gdf = gpd.GeoDataFrame(geometry=geometries, crs="EPSG:4326")
    assert prepare._polygon_layer(FeatureLayer.from_frame(gdf), BOUNDARY_CRS) is None


def test_line_segments_use_passed_crs_near_utm_zone_boundary() -> None:
    gdf = gpd.GeoDataFrame(geometry=[LineString([(11.985, 45.0), (11.995, 45.01)])], crs="EPSG:4326")
    segments = prepare._line_segments(FeatureLayer.from_frame(gdf), BOUNDARY_CRS)
    expected = gdf.to_crs(BOUNDARY_CRS).geometry.iloc[0]
    assert segments is not None and len(segments) == 1
    assert np.array_equal(segments[0], np.asarray(expected.coords)[:, :2])


# --- _project_road_segments ---


def _segments_via_project_graph(g: nx.MultiDiGraph) -> tuple[list[np.ndarray], list[str], object]:
    """Reference: the pre-optimization path (ox.project_graph, then walk its edges)."""
    g_proj = ox.project_graph(g)
    node_coords = {n: (d["x"], d["y"]) for n, d in g_proj.nodes(data=True)}
    segments: list[np.ndarray] = []
    classes: list[str] = []
    for u, v, _k, data in g_proj.edges(keys=True, data=True):
        geom = data.get("geometry")
        segments.append(np.asarray(geom.coords) if geom is not None else np.array([node_coords[u], node_coords[v]]))
        classes.append(road_classes._classify_highway(data.get("highway", "unclassified")))
    return segments, classes, g_proj.graph["crs"]


def test_project_road_segments_matches_project_graph_order_and_values() -> None:
    # Node 3 first appears as the v of node 1's edge, before node 2's edges, so
    # ox.project_graph's rebuilt graph iterates node 3's edges before node 2's.
    g = nx.MultiDiGraph(crs="epsg:4326", simplified=True)
    for n, (x, y) in {1: (12.30, 45.40), 2: (12.31, 45.41), 3: (12.32, 45.42)}.items():
        g.add_node(n, x=x, y=y)
    g.add_edge(1, 3, key=0, highway="primary", geometry=LineString([(12.30, 45.40), (12.315, 45.405), (12.32, 45.42)]))
    g.add_edge(1, 3, key=1, highway=["residential", "service"])
    g.add_edge(2, 1, key=0, highway="motorway")
    g.add_edge(3, 2, key=0, highway="tertiary", geometry=LineString([(12.32, 45.42), (12.31, 45.41)]))

    segments, classes, crs = prepare._project_road_segments(g)
    ref_segments, ref_classes, ref_crs = _segments_via_project_graph(g)

    assert classes == ["primary", "residential", "tertiary", "motorway"]  # not the raw g.edges order
    assert classes == ref_classes
    assert crs == ref_crs
    assert len(segments) == len(ref_segments)
    for got, want in zip(segments, ref_segments):
        assert got.dtype == want.dtype
        assert np.array_equal(got, want)


# --- gradient fade ---


def _fade_column(location: str, height_in: float) -> np.ndarray:
    """Red channel of the centre pixel column of a black fade over white, top row first, at 300 dpi."""
    fig = Figure(figsize=(1, height_in), dpi=300, facecolor="#000000")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 1, 1, color="#ffffff"))
    fades.create_gradient_fade(ax, "#000000", location=location)
    buf = io.BytesIO()
    fig.savefig(buf, format="raw", dpi=300)
    return np.frombuffer(buf.getvalue(), dtype=np.uint8).reshape(-1, 300, 4)[:, 150, 0].astype(int)


@pytest.mark.parametrize("location", ["bottom", "top"])
@pytest.mark.parametrize("height_in", [16 / 3, 16.0])
def test_gradient_fade_has_no_banding(location: str, height_in: float) -> None:
    """With at least 256 pixel rows in the band, the fade covers all 256 levels in steps of one level."""
    column = _fade_column(location, height_in)
    band_px = round(column.size * 0.25)
    band = column[-band_px:] if location == "bottom" else column[:band_px][::-1]
    # Opaque fade colour at the poster edge, then lighter toward the map centre.
    assert band[-1] <= 1
    assert band[0] >= 254
    steps = np.diff(band[::-1])
    assert (steps >= 0).all()
    assert steps.max() == 1
    assert np.unique(band).size == 256
    middle = column[band_px:-band_px]
    assert (middle == 255).all()


@pytest.mark.parametrize("location", ["bottom", "top"])
def test_gradient_fade_is_monotonic_when_band_has_fewer_than_256_rows(location: str) -> None:
    column = _fade_column(location, 1.0)  # 75 pixel rows per band
    band_px = round(column.size * 0.25)
    band = column[-band_px:] if location == "bottom" else column[:band_px][::-1]
    assert (np.diff(band[::-1]) >= 0).all()
    assert band[-1] <= 4
    assert band[0] >= 251


# --- fast Agg fade drawing (_FadeImage) ---

# (figure size in inches, dpi, axes position)
FADE_GEOMETRIES = {
    # Poster-like: integral pixel edges and a 30 px margin, 100 rows per band. Some
    # pixel centres are exactly between two source rows (as in the Boston poster).
    "integral": ((260 / 300, 460 / 300), 300.0, (30 / 260, 30 / 460, 200 / 260, 400 / 460)),
    # Left image edge just below a pixel centre: the first image column is transparent.
    "edge-near-centre": ((2.5, 1.5), 100.0, ((7.5 - 1e-9) / 250, 0.1, 0.8, 0.85)),
    # Fractional edges; the axes extend past the figure top.
    "fractional": ((2.583, 0.741), 150.0, (0.176, 0.298, 0.7, 0.852)),
}


def _fade_render(location: str | None, fast: bool, geometry: str, bg: str = "#204060", fmt: str = "raw", under: bool = True) -> bytes:
    """A fade (none for location None), drawn fast (_FadeImage) or plain (AxesImage). under: random pixels below it."""
    size, dpi, position = FADE_GEOMETRIES[geometry]
    fig = Figure(figsize=size, dpi=dpi, facecolor=bg)
    ax = fig.add_axes(position)
    ax.axis("off")
    if under:  # the pixels under the fade are not one color
        pixels = np.random.default_rng(0).integers(0, 256, (40, 60, 3), dtype=np.uint8)
        ax.imshow(pixels, extent=(0, 1, 0, 1), aspect="auto", interpolation="nearest", zorder=1)
    else:  # no image below: SVG and PDF draw the fade with AxesImage.draw (no compositing); bg shows through
        ax.add_patch(Rectangle((0, 0), 0.5, 1, color="#3366aa", zorder=1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    if location is not None:
        fades.create_gradient_fade(ax, "#c04020", location=location)
        if not fast:
            ax.images[-1].__class__ = AxesImage
    buf = io.BytesIO()
    # The time stamp key: "Date" in SVG, "CreationDate" in PDF.
    metadata = {"svg": {"Date": None}, "pdf": {"CreationDate": None}}.get(fmt)
    with matplotlib.rc_context({"svg.hashsalt": "fade", "pdf.compression": 0}):
        fig.savefig(buf, format=fmt, dpi=dpi, facecolor=bg, metadata=metadata)
    return buf.getvalue()


def _count_plain_fade_draws(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """AxesImage.draw calls for _FadeImage instances are appended to the returned list."""
    calls: list[object] = []
    plain_draw = AxesImage.draw

    def counting_draw(self: AxesImage, renderer: RendererBase) -> None:
        if isinstance(self, fades._FadeImage):
            calls.append(self)
        plain_draw(self, renderer)

    monkeypatch.setattr(AxesImage, "draw", counting_draw)
    return calls


@pytest.mark.parametrize("geometry", FADE_GEOMETRIES)
@pytest.mark.parametrize("location", ["bottom", "top"])
def test_fast_fade_matches_plain_drawing(monkeypatch: pytest.MonkeyPatch, location: str, geometry: str) -> None:
    """The Agg fast path gives the same bytes as AxesImage over non-uniform pixels, without the plain drawing."""
    calls = _count_plain_fade_draws(monkeypatch)
    fast = _fade_render(location, True, geometry)
    assert not calls
    plain = _fade_render(location, False, geometry)
    assert fast == plain
    assert fast != _fade_render(None, False, geometry)  # the fade is visible


@pytest.mark.parametrize("geometry", FADE_GEOMETRIES)
@pytest.mark.parametrize("location", ["bottom", "top"])
def test_threaded_fade_matches_serial_drawing(monkeypatch: pytest.MonkeyPatch, location: str, geometry: str) -> None:
    """Fade bands on the thread pool give the bytes of bands in order and of the plain drawing."""
    # Bands of 3 rows: they do not divide the rows and cut runs of equal rows.
    monkeypatch.setattr(fades, "FADE_BAND_ROWS", 3)
    serial = _fade_render(location, True, geometry)
    pools: list[ThreadPoolExecutor] = []
    thread_pool = bands._thread_pool

    def counting_thread_pool() -> ThreadPoolExecutor:
        pools.append(thread_pool())
        return pools[-1]

    monkeypatch.setattr(bands, "_thread_pool", counting_thread_pool)
    monkeypatch.setattr(bands, "BANDS_PARALLEL_MIN_PIXELS", 0)
    assert _fade_render(location, True, geometry) == serial
    assert pools  # the bands ran on the thread pool
    assert serial == _fade_render(location, False, geometry)


@pytest.mark.parametrize("location", ["bottom", "top"])
def test_fast_fade_falls_back_for_transparent_pixels(monkeypatch: pytest.MonkeyPatch, location: str) -> None:
    calls = _count_plain_fade_draws(monkeypatch)
    fast = _fade_render(location, True, "fractional", bg="#20406080", under=False)
    assert len(calls) == 1
    assert fast == _fade_render(location, False, "fractional", bg="#20406080", under=False)


@pytest.mark.parametrize("fmt", ["svg", "pdf"])
def test_fast_fade_uses_plain_drawing_for_other_renderers(monkeypatch: pytest.MonkeyPatch, fmt: str) -> None:
    calls = _count_plain_fade_draws(monkeypatch)
    fast = _fade_render("bottom", True, "integral", fmt=fmt, under=False)
    assert len(calls) == 1
    assert fast == _fade_render("bottom", False, "integral", fmt=fmt, under=False)


def test_fade_render_has_no_creation_date() -> None:
    """PDF and SVG bytes carry no time stamp, so two renders compare equal across a second boundary."""
    assert b"CreationDate" not in _fade_render("bottom", True, "integral", fmt="pdf", under=False)
    assert b"<dc:date>" not in _fade_render("bottom", True, "integral", fmt="svg", under=False)


# --- PNG output ---


def test_save_png_rgb_matches_matplotlib_rgba_png(tmp_path: Path) -> None:
    # Odd figure size so the cropped pixel size is not a round number.
    fig = Figure(figsize=(2.03, 1.37), facecolor="#123456")
    fig.add_subplot().plot([0, 1], [0, 1], color="#ffcc00")
    fig.set_dpi(300)
    bbox = fig.get_tightbbox().padded(0.05)
    fig.savefig(tmp_path / "rgba.png", format="png", facecolor="#123456", bbox_inches=bbox, dpi=300)
    render_png._save_png_rgb(fig, str(tmp_path / "rgb.png"), "#123456", bbox, 300)

    with Image.open(tmp_path / "rgba.png") as rgba_im, Image.open(tmp_path / "rgb.png") as rgb_im:
        assert rgb_im.mode == "RGB"
        assert rgb_im.info.get("dpi") == rgba_im.info.get("dpi")
        rgba, rgb = np.asarray(rgba_im), np.asarray(rgb_im)
    assert (rgba[..., 3] == 255).all()
    assert np.array_equal(rgb, rgba[..., :3])


def _png_chunks(data: bytes) -> list[tuple[bytes, bytes, int]]:
    """(type, data, stored CRC) of each chunk of a PNG file."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    chunks = []
    pos = 8
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        chunk_type, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + length]
        (crc,) = struct.unpack(">I", data[pos + 8 + length:pos + 12 + length])
        chunks.append((chunk_type, body, crc))
        pos += 12 + length
    assert pos == len(data)
    return chunks


def test_save_png_rgb_writes_valid_chunks_with_matplotlib_metadata(tmp_path: Path) -> None:
    """Every CRC is right, rows use filter 0, and dpi and Software text match matplotlib's PNG writer."""
    fig = Figure(figsize=(2.03, 1.37), facecolor="#123456")
    fig.add_subplot().plot([0, 1], [0, 1], color="#ffcc00")
    fig.set_dpi(300)
    bbox = fig.get_tightbbox().padded(0.05)
    fig.savefig(tmp_path / "rgba.png", format="png", facecolor="#123456", bbox_inches=bbox, dpi=300)
    render_png._save_png_rgb(fig, str(tmp_path / "rgb.png"), "#123456", bbox, 300)

    chunks = _png_chunks((tmp_path / "rgb.png").read_bytes())
    assert [c[0] for c in chunks] == [b"IHDR", b"tEXt", b"pHYs", b"IDAT", b"IEND"]
    for chunk_type, body, crc in chunks:
        assert zlib.crc32(chunk_type + body) == crc, chunk_type
    reference = {c[0]: c[1] for c in _png_chunks((tmp_path / "rgba.png").read_bytes())}
    assert chunks[1][1] == reference[b"tEXt"]
    assert chunks[2][1] == reference[b"pHYs"]
    width, height = struct.unpack(">II", chunks[0][1][:8])
    rows = zlib.decompress(chunks[3][1])
    assert len(rows) == height * (1 + 3 * width)
    assert rows[::1 + 3 * width] == bytes(height)  # filter type 0 on every row


def test_save_png_rgb_converts_in_row_steps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Many row steps (the last one short) give the same file as one step, and matplotlib's pixels."""
    fig = Figure(figsize=(2.03, 1.37), facecolor="#123456")
    fig.add_subplot().plot([0, 1], [0, 1], color="#ffcc00")
    fig.set_dpi(300)
    bbox = fig.get_tightbbox().padded(0.05)
    fig.savefig(tmp_path / "rgba.png", format="png", facecolor="#123456", bbox_inches=bbox, dpi=300)
    monkeypatch.setattr(render_png, "PNG_CONVERT_ROWS", 1_000_000)
    render_png._save_png_rgb(fig, str(tmp_path / "one.png"), "#123456", bbox, 300)
    monkeypatch.setattr(render_png, "PNG_CONVERT_ROWS", 7)
    render_png._save_png_rgb(fig, str(tmp_path / "steps.png"), "#123456", bbox, 300)

    assert (tmp_path / "steps.png").read_bytes() == (tmp_path / "one.png").read_bytes()
    with Image.open(tmp_path / "rgba.png") as rgba_im, Image.open(tmp_path / "steps.png") as rgb_im:
        rgba, rgb = np.asarray(rgba_im), np.asarray(rgb_im)
    assert rgb.shape[0] % 7 != 0 and rgb.shape[0] > 7 * 10
    assert np.array_equal(rgb, rgba[..., :3])


@pytest.mark.parametrize("name", ["poster.png", "POSTER.PNG", "poster.out", "poster"])
def test_save_png_rgb_writes_png_for_any_file_name(tmp_path: Path, name: str) -> None:
    fig = Figure(figsize=(1, 1), facecolor="#123456")
    fig.add_subplot().plot([0, 1], [0, 1])
    fig.set_dpi(300)
    bbox = fig.get_tightbbox().padded(0.05)
    render_png._save_png_rgb(fig, str(tmp_path / name), "#123456", bbox, 300)

    with Image.open(tmp_path / name) as im:
        assert im.format == "PNG"
        assert im.mode == "RGB"


@pytest.mark.parametrize(("bg", "mode"), [("#123456", "RGB"), ("#12345680", "RGBA")])
def test_render_poster_png_drops_alpha_only_for_opaque_background(tmp_path: Path, bg: str, mode: str) -> None:
    prepared = cast(prepare.PreparedData, {
        "road_coords": np.array([[0.0, 0.0], [1.0, 1.0]]),
        "road_offsets": np.array([0, 2]),
        "road_classes": np.array([road_classes.ROAD_CLASSES.index("primary")], dtype=np.uint8),
        "road_twins": np.array([False]),
        "polygons": {},
        "lines": {},
        "crs": "EPSG:32633",
    })
    theme = cast(theme_lib.Theme, {**theme_lib.load_theme("noir"), "bg": bg})
    out = tmp_path / "poster.png"
    poster.render_poster(prepared, theme, str(out), RenderOptions((45.0, 12.3), 500.0, "png", layers_lib.DEFAULT_LAYERS_CONFIG, width=2, height=2))
    with Image.open(out) as im:
        assert im.mode == mode


@pytest.mark.parametrize("no_text", [False, True])
def test_render_poster_no_text(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, no_text: bool) -> None:
    figures: list[Figure] = []

    class RecordingFigure(Figure):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            figures.append(self)

    monkeypatch.setattr(poster, "Figure", RecordingFigure)
    prepared = cast(prepare.PreparedData, {
        "road_coords": np.array([[0.0, 0.0], [1.0, 1.0]]),
        "road_offsets": np.array([0, 2]),
        "road_classes": np.array([road_classes.ROAD_CLASSES.index("primary")], dtype=np.uint8),
        "road_twins": np.array([False]),
        "polygons": {},
        "lines": {},
        "crs": "EPSG:32633",
    })
    out = tmp_path / "poster.png"
    poster.render_poster(prepared, theme_lib.load_theme("noir"), str(out), RenderOptions(
        (45.0, 12.3), 500.0, "png", layers_lib.DEFAULT_LAYERS_CONFIG, width=2, height=2, city="Venice", country="Italy", no_text=no_text
    ))

    (ax,) = figures[0].axes
    texts = [t.get_text() for t in ax.texts]
    dividers = [line for line in ax.lines if np.asarray(line.get_xdata()).tolist() == [0.4, 0.6]]
    assert "© OpenStreetMap contributors" in texts
    if no_text:
        assert texts == ["© OpenStreetMap contributors"]
        assert dividers == []
    else:
        assert len(texts) == 4
        assert "V  E  N  I  C  E" in texts and "ITALY" in texts
        assert len(dividers) == 1


# --- coordinates_text ---


@pytest.mark.parametrize(
    ("point", "expected"),
    [
        ((42.3588336, -71.0578303), "42.3588° N / 71.0578° W"),
        ((35.6768601, 139.7638947), "35.6769° N / 139.7639° E"),
        ((-33.8688, 151.2093), "33.8688° S / 151.2093° E"),
        ((-22.9068, -43.1729), "22.9068° S / 43.1729° W"),
        ((0.0, 0.0), "0.0000° N / 0.0000° E"),
    ],
)
def test_coordinates_text_hemispheres(point: tuple[float, float], expected: str) -> None:
    """No minus sign: the hemisphere letter gives the sign (a western longitude was printed as "-71.0578° W")."""
    assert text_content.coordinates_text(point) == expected
