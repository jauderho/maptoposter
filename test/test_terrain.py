"""Offline tests for terrain.py (--topo elevation grids) and the --topo render layers.

Every tile is synthetic (test/terrain_fixture.py); requests.get is faked, and
conftest blocks sockets as a safety net.
"""

import io
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.colors as mcolors
import numpy as np
import pytest
import requests
from matplotlib.axes import Axes
from matplotlib.backend_bases import RendererBase
from matplotlib.contour import ContourSet
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from numpy.typing import NDArray
from pyproj import Transformer
from terrain_fixture import seed_tiles, tile_png, world_pixel

from maptoposter import layers as layers_lib
from maptoposter.options import RenderOptions
from maptoposter import prepare
from maptoposter import terrain
from maptoposter import themes as theme_lib
from maptoposter.render import bands as render_bands
from maptoposter.render import png as render_png
from maptoposter.render import poster
from maptoposter.render import terrain as render_terrain

CRS = "EPSG:32633"
LON, LAT = 13.4, 52.5
CENTER_X, CENTER_Y = Transformer.from_crs("EPSG:4326", CRS, always_xy=True).transform(LON, LAT)
XLIM = (CENTER_X - 1500.0, CENTER_X + 1500.0)
YLIM = (CENTER_Y - 2000.0, CENTER_Y + 2000.0)


# --- tile math ---


@pytest.mark.parametrize("zoom", [0, 5, 10, 14])
@pytest.mark.parametrize(("lon", "lat"), [(0.0, 0.0), (LON, LAT), (-122.4, 37.8), (151.2, -33.9), (179.9, 85.0)])
def test_tile_math_round_trip(lon: float, lat: float, zoom: int) -> None:
    x, y = terrain.lonlat_to_tile(lon, lat, zoom)
    back_lon, back_lat = terrain.tile_to_lonlat(x, y, zoom)
    assert back_lon == pytest.approx(lon, abs=1e-9)
    assert back_lat == pytest.approx(lat, abs=1e-9)


def test_tile_math_known_values() -> None:
    assert terrain.lonlat_to_tile(0.0, 0.0, 1) == pytest.approx((1.0, 1.0))
    assert terrain.tile_to_lonlat(0, 0, 0) == pytest.approx((-180.0, terrain.MAX_MERCATOR_LAT))
    # Latitude is clamped to the Web-Mercator limit.
    assert terrain.lonlat_to_tile(0.0, 90.0, 3)[1] == pytest.approx(0.0, abs=1e-9)


def test_tiles_for_bbox_rows_and_boundaries() -> None:
    # Exactly one zoom-1 tile: its edges on tile boundaries do not pull in neighbours.
    west, north = terrain.tile_to_lonlat(1, 0, 1)
    east, south = terrain.tile_to_lonlat(2, 1, 1)
    assert terrain.tiles_for_bbox((west, south, east, north), 1) == [(1, 1, 0)]
    tiles = terrain.tiles_for_bbox((-1.0, -1.0, 1.0, 1.0), 2)
    assert tiles == [(2, 1, 1), (2, 2, 1), (2, 1, 2), (2, 2, 2)]


def test_choose_zoom_respects_tile_cap() -> None:
    bbox = (LON - 1.0, LAT - 0.5, LON + 1.0, LAT + 0.5)
    zoom = terrain.choose_zoom(bbox)
    assert zoom < terrain.MAX_ZOOM
    assert len(terrain.tiles_for_bbox(bbox, zoom)) <= terrain.MAX_TILES
    assert len(terrain.tiles_for_bbox(bbox, zoom + 1)) > terrain.MAX_TILES


def test_choose_zoom_never_above_max_zoom() -> None:
    tiny = (LON, LAT, LON + 1e-5, LAT + 1e-5)
    assert terrain.choose_zoom(tiny) == terrain.MAX_ZOOM == 14
    assert terrain.choose_zoom(tiny, max_zoom=9) == 9


def test_choose_zoom_honours_max_quality_limits() -> None:
    """--max-quality: zoom 15 and a 256-tile cap instead of 14 and 64."""
    tiny = (LON, LAT, LON + 1e-5, LAT + 1e-5)
    assert terrain.choose_zoom(tiny, max_zoom=15) == 15
    bbox = (LON - 1.0, LAT - 0.5, LON + 1.0, LAT + 0.5)
    zoom = terrain.choose_zoom(bbox, max_tiles=256, max_zoom=15)
    assert zoom > terrain.choose_zoom(bbox)
    assert len(terrain.tiles_for_bbox(bbox, zoom)) <= 256 < len(terrain.tiles_for_bbox(bbox, zoom + 1))


def test_choose_zoom_stops_at_target_resolution() -> None:
    tiny = (LON, LAT, LON + 1e-5, LAT + 1e-5)
    zoom = terrain.choose_zoom(tiny, resolution_m=100.0)
    assert terrain.pixel_size_m(LAT, zoom) <= 100.0 < terrain.pixel_size_m(LAT, zoom - 1)


def test_grid_shape_square_cells() -> None:
    nx, ny, cell = terrain.grid_shape(XLIM, YLIM, 400)
    assert (nx, ny, cell) == (300, 400, 10.0)
    assert terrain.grid_shape((0.0, 1.0), (0.0, 1000.0), 10)[:2] == (2, 10)


def test_bbox_of_limits_covers_the_rectangle() -> None:
    west, south, east, north = terrain.bbox_of_limits(CRS, XLIM, YLIM)
    assert west < LON < east and south < LAT < north
    # Grid convergence of UTM tilts the rectangle a little, so the bbox is slightly taller.
    assert (north - south) * 111_320 == pytest.approx(4000, rel=0.03)


def test_bbox_across_the_antimeridian_is_an_error() -> None:
    crs = "+proj=aeqd +lat_0=-17 +lon_0=180 +units=m"
    with pytest.raises(terrain.TerrainError, match="antimeridian"):
        terrain.bbox_of_limits(crs, (-5000.0, 5000.0), (-5000.0, 5000.0))


# --- Terrarium decode ---


def test_decode_terrarium_known_values() -> None:
    rgb = np.array([[[128, 0, 0], [0, 0, 0], [128, 100, 128], [127, 255, 0], [134, 160, 64]]], dtype=np.uint8)
    decoded = terrain.decode_terrarium(rgb)
    assert decoded.dtype == np.float32
    assert decoded.tolist() == [[0.0, -32768.0, 100.5, -1.0, 1696.25]]


def test_encode_decode_round_trip() -> None:
    values = np.array([-10_000.0, -0.5, 0.0, 1.25, 8848.0])
    assert terrain.decode_terrarium(terrain.encode_terrarium(values)).tolist() == values.tolist()


# --- mosaic, resample and grid cache ---


def _linear(px: NDArray[np.float64], py: NDArray[np.float64]) -> NDArray[np.float64]:
    """Linear in world pixels at the plan zoom: bilinear resampling is exact for it."""
    zoom_px, zoom_py = world_pixel(LON, LAT, ZOOM)
    result: NDArray[np.float64] = 100.0 + 0.5 * (px - zoom_px) - 0.25 * (py - zoom_py)
    return result


# Grid cells along the longer side in these tests (zoom 11 here: few, small tiles).
CELLS = 64
ZOOM = terrain.plan_terrain(CRS, XLIM, YLIM, Path("/nonexistent"), CELLS).zoom


def test_plan_lists_missing_tiles(tmp_path: Path) -> None:
    plan = terrain.plan_terrain(CRS, XLIM, YLIM, tmp_path, CELLS)
    assert plan.missing == plan.tiles and 0 < len(plan.tiles) <= terrain.MAX_TILES
    seed_tiles(tmp_path, plan.tiles[:1], _linear)
    assert terrain.plan_terrain(CRS, XLIM, YLIM, tmp_path, CELLS).missing == plan.tiles[1:]


def test_load_terrain_resamples_synthetic_tiles(tmp_path: Path) -> None:
    plan = terrain.plan_terrain(CRS, XLIM, YLIM, tmp_path, CELLS)
    seed_tiles(tmp_path, plan.tiles, _linear)

    grid = terrain.load_terrain(CRS, XLIM, YLIM, tmp_path, cells=CELLS, download=False)

    assert grid.zoom == plan.zoom == ZOOM
    assert grid.elevation.dtype == np.float32
    assert grid.elevation.shape == (64, 48) == (len(grid.y), len(grid.x))
    assert grid.extent == pytest.approx((*XLIM, *YLIM))
    assert np.all(np.diff(grid.x) > 0) and np.all(np.diff(grid.y) > 0)
    # Expected value at every cell centre, from its own lon/lat.
    gx, gy = np.meshgrid(grid.x, grid.y)
    lon, lat = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True).transform(gx, gy)
    expected = np.empty_like(gx)
    for index in np.ndindex(gx.shape):
        px, py = world_pixel(float(lon[index]), float(lat[index]), ZOOM)
        expected[index] = float(_linear(np.array(px), np.array(py)))
    np.testing.assert_allclose(grid.elevation, expected, atol=0.01)
    # North is up: the linear field falls by 0.25 m per pixel southwards (py grows).
    assert grid.elevation[-1].mean() > grid.elevation[0].mean()


def test_resample_clamps_outside_points() -> None:
    mosaic = np.arange(16, dtype=np.float32).reshape(4, 4)
    lon0, lat0 = terrain.tile_to_lonlat(0, 0, 0)
    out = terrain.resample(mosaic, 0, 0, 0, np.array([lon0 - 10.0]), np.array([lat0]))
    assert out.tolist() == [0.0]


def test_grid_cache_skips_tile_decode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan = terrain.plan_terrain(CRS, XLIM, YLIM, tmp_path, CELLS)
    seed_tiles(tmp_path, plan.tiles, _linear)
    first = terrain.load_terrain(CRS, XLIM, YLIM, tmp_path, cells=CELLS, download=False)
    (cached,) = tmp_path.glob("grid_v1_*.npz")
    assert str(int(XLIM[0])) not in cached.name, "no coordinates in the cache file name"
    assert not list(tmp_path.glob(".*tmp"))

    def no_decode(_path: Path) -> NDArray[np.float32]:
        raise AssertionError("tile decoded despite a cached grid")

    monkeypatch.setattr(terrain, "read_tile", no_decode)
    second = terrain.load_terrain(CRS, XLIM, YLIM, tmp_path, cells=CELLS, download=False)
    np.testing.assert_array_equal(first.elevation, second.elevation)
    np.testing.assert_array_equal(first.x, second.x)
    assert second.zoom == first.zoom
    # Other crop limits are another grid.
    with pytest.raises(AssertionError, match="tile decoded"):
        terrain.load_terrain(CRS, XLIM, (YLIM[0], YLIM[1] - 1.0), tmp_path, cells=CELLS, download=False)


def test_plan_terrain_honours_cells_tile_cap_and_max_zoom() -> None:
    """1024 cells (about 3.9 m) need finer tiles than z14; max_zoom=15 allows them, and the cap still holds."""
    cache = Path("/nonexistent")
    assert terrain.plan_terrain(CRS, XLIM, YLIM, cache).zoom == terrain.MAX_ZOOM == 14
    assert terrain.plan_terrain(CRS, XLIM, YLIM, cache, 1024).zoom == 14
    plan = terrain.plan_terrain(CRS, XLIM, YLIM, cache, 1024, max_tiles=256, max_zoom=15)
    assert plan.zoom == 15 and len(plan.tiles) <= 256
    capped = terrain.plan_terrain(CRS, XLIM, YLIM, cache, 1024, max_tiles=len(plan.tiles) - 1, max_zoom=15)
    assert capped.zoom < 15


def test_load_terrain_parameters_reach_the_grid_and_its_cache_key(tmp_path: Path) -> None:
    """Other cells or zoom limits give another grid with its own cache file (no collision)."""
    low = terrain.plan_terrain(CRS, XLIM, YLIM, tmp_path, CELLS, max_zoom=ZOOM - 1)
    assert low.zoom == ZOOM - 1
    for plan in [*(terrain.plan_terrain(CRS, XLIM, YLIM, tmp_path, cells) for cells in (CELLS, 2 * CELLS)), low]:
        seed_tiles(tmp_path, plan.tiles, _linear)

    default = terrain.load_terrain(CRS, XLIM, YLIM, tmp_path, cells=CELLS, download=False)
    coarse = terrain.load_terrain(CRS, XLIM, YLIM, tmp_path, cells=CELLS, download=False, max_tiles=64, max_zoom=ZOOM - 1)
    finer = terrain.load_terrain(CRS, XLIM, YLIM, tmp_path, cells=2 * CELLS, download=False)

    assert (default.zoom, coarse.zoom) == (ZOOM, ZOOM - 1)
    assert finer.elevation.shape == (2 * CELLS, 3 * CELLS // 2)
    assert len(list(tmp_path.glob("grid_v1_*.npz"))) == 3
    nx, ny, _cell = terrain.grid_shape(XLIM, YLIM, CELLS)
    paths = {
        terrain._grid_cache_path(tmp_path, CRS, XLIM, YLIM, zoom, x, y)
        for zoom, x, y in ((ZOOM, nx, ny), (ZOOM - 1, nx, ny), (ZOOM, 2 * nx, 2 * ny))
    }
    assert len(paths) == 3


def test_missing_tiles_without_download_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(terrain.TerrainError, match="not cached"):
        terrain.load_terrain(CRS, XLIM, YLIM, tmp_path, cells=CELLS, download=False)


def test_corrupt_tile_is_a_clear_error(tmp_path: Path) -> None:
    plan = terrain.plan_terrain(CRS, XLIM, YLIM, tmp_path, CELLS)
    seed_tiles(tmp_path, plan.tiles, _linear)
    terrain.tile_path(tmp_path, plan.tiles[0]).write_bytes(b"not a png")
    with pytest.raises(terrain.TerrainError, match="Cannot read elevation tile"):
        terrain.load_terrain(CRS, XLIM, YLIM, tmp_path, cells=CELLS, download=False)


# --- download ---


class _Response:
    def __init__(self, status_code: int, content: bytes = b"") -> None:
        self.status_code = status_code
        self.content = content


TILE: terrain.Tile = (3, 4, 2)
PNG = tile_png(TILE, lambda px, py: px * 0.0 + 12.0)


@pytest.fixture
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", sleeps.append)
    return sleeps


def test_download_writes_tiles_and_skips_cached(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, dict[str, str]]] = []

    def fake_get(url: str, headers: dict[str, str], timeout: tuple[float, float]) -> _Response:
        assert timeout == (terrain.CONNECT_TIMEOUT_S, terrain.READ_TIMEOUT_S)
        calls.append((url, headers))
        return _Response(200, PNG)

    monkeypatch.setattr(requests, "get", fake_get)
    tiles: list[terrain.Tile] = [TILE, (3, 5, 2)]
    assert terrain.download_tiles(tiles, tmp_path) == 2
    assert sorted(url for url, _ in calls) == [
        "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/3/4/2.png",
        "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/3/5/2.png",
    ]
    assert all(h["User-Agent"].startswith("maptoposter/") for _, h in calls)
    assert all(h.keys() == {"User-Agent"} for _, h in calls)
    assert terrain.tile_path(tmp_path, TILE).read_bytes() == PNG
    assert terrain.tile_path(tmp_path, TILE) == tmp_path / "terrarium" / "3" / "4" / "2.png"

    calls.clear()
    assert terrain.download_tiles(tiles, tmp_path) == 0
    assert calls == []


def test_download_retries_5xx_and_timeouts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_sleep: list[float]) -> None:
    answers: list[_Response | Exception] = [_Response(503), requests.Timeout("slow"), _Response(200, PNG)]

    def fake_get(url: str, headers: dict[str, str], timeout: tuple[float, float]) -> _Response:
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(requests, "get", fake_get)
    assert terrain.download_tiles([TILE], tmp_path) == 1
    assert no_sleep == [terrain.BACKOFF_S, 2 * terrain.BACKOFF_S]
    assert terrain.tile_path(tmp_path, TILE).read_bytes() == PNG


def test_download_gives_up_after_max_attempts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_sleep: list[float]) -> None:
    calls: list[str] = []

    def fake_get(url: str, headers: dict[str, str], timeout: tuple[float, float]) -> _Response:
        calls.append(url)
        return _Response(500)

    monkeypatch.setattr(requests, "get", fake_get)
    with pytest.raises(terrain.TerrainError, match=r"HTTP 500 after 3 attempts"):
        terrain.download_tiles([TILE], tmp_path)
    assert len(calls) == terrain.MAX_ATTEMPTS == 3
    assert not terrain.tile_path(tmp_path, TILE).exists()


@pytest.mark.parametrize("status", [403, 404])
def test_download_4xx_is_a_clear_error_without_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_sleep: list[float], status: int
) -> None:
    calls: list[str] = []

    def fake_get(url: str, headers: dict[str, str], timeout: tuple[float, float]) -> _Response:
        calls.append(url)
        return _Response(status)

    monkeypatch.setattr(requests, "get", fake_get)
    with pytest.raises(terrain.TerrainError, match=rf"tile 3/4/2: HTTP {status}"):
        terrain.download_tiles([TILE], tmp_path)
    assert len(calls) == 1 and no_sleep == []


def test_download_rejects_a_non_png_body(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_sleep: list[float]) -> None:
    monkeypatch.setattr(requests, "get", lambda *_a, **_k: _Response(200, b"<html>"))
    with pytest.raises(terrain.TerrainError, match="not a PNG"):
        terrain.download_tiles([TILE], tmp_path)
    assert not terrain.tile_path(tmp_path, TILE).exists()


def test_failed_write_leaves_no_partial_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(requests, "get", lambda *_a, **_k: _Response(200, PNG))

    def failing_replace(_src: object, _dst: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", failing_replace)
    with pytest.raises(OSError, match="disk full"):
        terrain.download_tiles([TILE], tmp_path)
    directory = terrain.tile_path(tmp_path, TILE).parent
    assert list(directory.iterdir()) == []


def test_download_runs_at_most_four_requests_at_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lock = threading.Lock()
    active, peak = 0, 0

    def fake_get(url: str, headers: dict[str, str], timeout: tuple[float, float]) -> _Response:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.02)
        with lock:
            active -= 1
        return _Response(200, PNG)

    monkeypatch.setattr(requests, "get", fake_get)
    tiles: list[terrain.Tile] = [(5, x, 3) for x in range(12)]
    assert terrain.download_tiles(tiles, tmp_path) == 12
    assert 1 <= peak <= terrain.MAX_PARALLEL_DOWNLOADS == 4


# --- contour levels ---


@pytest.mark.parametrize(
    ("span", "interval"),
    [(100.0, 5.0), (60.0, 2.5), (1000.0, 50.0), (3000.0, 200.0), (250.0, 10.0), (8848.0, 500.0), (10.0, 1.0), (0.0, 1.0)],
)
def test_auto_contour_interval_known_values(span: float, interval: float) -> None:
    assert terrain.auto_contour_interval(span) == pytest.approx(interval)


@pytest.mark.parametrize("span", [30.0, 47.0, 99.0, 123.0, 640.0, 999.0, 1234.5, 2600.0, 5100.0, 8000.0])
def test_auto_contour_interval_is_nice_and_gives_10_to_25_levels(span: float) -> None:
    interval = terrain.auto_contour_interval(span)
    mantissa = interval / 10 ** math.floor(math.log10(interval))
    assert round(mantissa, 9) in (1.0, 2.0, 2.5, 5.0)
    assert 10 <= span / interval <= 25


def test_contour_levels_skip_sea_and_mark_index_contours() -> None:
    elevation = np.array([[-50.0, -1.0], [3.0, 107.0]], dtype=np.float32)
    levels, is_index = terrain.contour_levels(elevation, 5.0)
    assert levels.tolist() == [5.0 * k for k in range(1, 22)]
    assert levels.min() > 0
    assert [lv for lv, idx in zip(levels, is_index) if idx] == [25.0, 50.0, 75.0, 100.0]


def test_contour_levels_auto_interval() -> None:
    levels, _ = terrain.contour_levels(np.array([0.0, 200.0]))
    assert levels.tolist() == [10.0 * k for k in range(1, 20)]


@pytest.mark.parametrize(
    "elevation",
    [np.full((4, 4), -30.0), np.full((4, 4), 12.0), np.zeros((3, 3)), np.array([np.nan, np.nan]), np.empty(0)],
)
def test_contour_levels_empty_for_sea_flat_or_no_data(elevation: NDArray[np.float64]) -> None:
    levels, is_index = terrain.contour_levels(elevation)
    assert levels.size == 0 and is_index.size == 0


# --- rendering ---


def _grid(elevation: NDArray[np.float64]) -> terrain.TerrainGrid:
    ny, nx = elevation.shape
    return terrain.TerrainGrid(
        elevation.astype(np.float32), np.linspace(0.0, 10.0, nx), np.linspace(0.0, 10.0, ny), zoom=12
    )


def _cone_grid() -> terrain.TerrainGrid:
    gx, gy = np.meshgrid(np.linspace(-1, 1, 40), np.linspace(-1, 1, 40))
    return _grid(np.maximum(300.0 * (1 - np.hypot(gx, gy)), -10.0))


def _hillshade_images(ax: Axes) -> list[AxesImage]:
    """Images at the hillshade zorder (the top/bottom gradient fades are images too, at zorder 10)."""
    return [im for im in ax.get_images() if isinstance(im, AxesImage) and im.get_zorder() == render_terrain.HILLSHADE_ZORDER]


def _rendered_figure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, theme: theme_lib.Theme, grid: terrain.TerrainGrid | None
) -> Figure:
    """Run render_poster on a tiny fake bundle and return its figure instead of saving it."""
    figures: list[Figure] = []
    monkeypatch.setattr(render_png, "_save_png_rgb", lambda fig, *_args: figures.append(fig))
    monkeypatch.setattr(poster, "get_crop_limits", lambda *_args: ((0.0, 10.0), (0.0, 10.0)))
    coords, offsets, codes = prepare._flat_roads([np.array([[1.0, 1.0], [9.0, 9.0]])], ["primary"])
    prepared: prepare.PreparedData = {
        "road_coords": coords,
        "road_offsets": offsets,
        "road_classes": codes,
        "road_twins": prepare._road_twin_flags(coords, offsets, codes),
        "polygons": {},
        "lines": {},
        "crs": CRS,
    }
    poster.render_poster(
        prepared, theme, str(tmp_path / "p.png"),
        RenderOptions((LAT, LON), 1000.0, "png", layers_lib.DEFAULT_LAYERS_CONFIG, width=2, height=2, terrain_grid=grid),
    )
    (fig,) = figures
    return fig


def test_render_with_grid_adds_hillshade_and_contours(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    theme = theme_lib.load_theme("noir")
    assert "contour" not in theme and "hillshade" not in theme
    ax = _rendered_figure(monkeypatch, tmp_path, theme, _cone_grid()).axes[0]

    (image,) = _hillshade_images(ax)
    assert image.get_zorder() == render_terrain.HILLSHADE_ZORDER == 0.4
    rgba = np.asarray(image.get_array())
    np.testing.assert_allclose(rgba[..., :3], np.broadcast_to(mcolors.to_rgb(theme["text"]), rgba[..., :3].shape))
    assert 0.0 <= rgba[..., 3].min() and rgba[..., 3].max() <= render_terrain.HILLSHADE_MAX_ALPHA
    assert rgba[..., 3].max() > 0.05, "the cone's south-east flank is in shade"

    (contours,) = [c for c in ax.collections if isinstance(c, ContourSet)]
    assert contours.get_zorder() == render_terrain.CONTOUR_ZORDER == 0.9
    assert contours.get_alpha() == render_terrain.CONTOUR_FALLBACK_ALPHA
    assert tuple(np.asarray(contours.get_edgecolor())[0, :3]) == pytest.approx(mcolors.to_rgb(theme["text"]))
    assert all(level > 0 for level in contours.levels)
    widths = np.asarray(contours.get_linewidth())
    assert set(np.round(widths, 6)) == {round(render_terrain.CONTOUR_WIDTH * 2 / 12, 6), round(render_terrain.INDEX_CONTOUR_WIDTH * 2 / 12, 6)}

    credits = [t.get_text() for t in ax.texts if "OpenStreetMap" in t.get_text()]
    assert credits == ["© OpenStreetMap contributors · Elevation: Terrain Tiles"]


def test_render_uses_theme_contour_and_hillshade_keys(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    theme: theme_lib.Theme = {**theme_lib.load_theme("noir"), "contour": "#ff0000", "hillshade": "#0000ff"}
    ax = _rendered_figure(monkeypatch, tmp_path, theme, _cone_grid()).axes[0]
    (image,) = _hillshade_images(ax)
    assert tuple(np.asarray(image.get_array())[0, 0, :3]) == (0.0, 0.0, 1.0)
    (contours,) = [c for c in ax.collections if isinstance(c, ContourSet)]
    assert contours.get_alpha() == 1.0
    assert tuple(np.asarray(contours.get_edgecolor())[0, :3]) == (1.0, 0.0, 0.0)


def test_render_flat_or_sea_grid_draws_no_contours(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for elevation in (np.full((8, 8), 20.0), np.full((8, 8), -40.0)):
        ax = _rendered_figure(monkeypatch, tmp_path, theme_lib.load_theme("noir"), _grid(elevation)).axes[0]
        assert not [c for c in ax.collections if isinstance(c, ContourSet)]
        (image,) = _hillshade_images(ax)
        assert np.asarray(image.get_array())[..., 3].max() == 0.0


def test_render_without_grid_is_unchanged(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    ax = _rendered_figure(monkeypatch, tmp_path, theme_lib.load_theme("noir"), None).axes[0]
    assert _hillshade_images(ax) == []
    assert not [c for c in ax.collections if isinstance(c, ContourSet)]
    assert [t.get_text() for t in ax.texts if "OpenStreetMap" in t.get_text()] == ["© OpenStreetMap contributors"]


def test_hillshade_lights_the_north_west() -> None:
    """Light from azimuth 315: a north-west-facing slope is lit, a south-east-facing one is in shade."""
    x = np.linspace(-1000.0, 1000.0, 21)
    gx, gy = np.meshgrid(x, x)
    ridge = 200.0 - 0.1 * np.hypot(gx, gy)  # a cone, row 0 = south
    alpha = render_terrain._hillshade_alpha(terrain.TerrainGrid(ridge.astype(np.float32), x, x, 12))
    north_west, south_east = alpha[15, 5], alpha[5, 15]
    assert north_west == 0.0 < south_east


def test_corrupt_grid_cache_is_rebuilt(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    plan = terrain.plan_terrain(CRS, XLIM, YLIM, tmp_path, CELLS)
    seed_tiles(tmp_path, plan.tiles, _linear)
    first = terrain.load_terrain(CRS, XLIM, YLIM, tmp_path, cells=CELLS, download=False)
    (cached,) = tmp_path.glob("grid_v1_*.npz")
    cached.write_bytes(b"truncated")
    second = terrain.load_terrain(CRS, XLIM, YLIM, tmp_path, cells=CELLS, download=False)
    np.testing.assert_array_equal(first.elevation, second.elevation)
    assert "Unreadable elevation grid cache" in capsys.readouterr().out


def test_grid_pickles_for_all_themes_workers() -> None:
    """--all-themes pickles the grid into each ProcessPoolExecutor task."""
    import pickle

    grid = _cone_grid()
    back = pickle.loads(pickle.dumps(grid))
    np.testing.assert_array_equal(back.elevation, grid.elevation)
    assert (back.zoom, back.extent) == (grid.zoom, grid.extent)


# --- fast Agg hillshade drawing ---


def _hillshade_pixels(bg: str, under: bool, fast: bool) -> NDArray[np.uint8]:
    """RGBA pixels of a 2x3 in, 100 dpi map with a smooth hill's hillshade, drawn fast (_HillshadeImage) or plain (AxesImage)."""
    y, x = np.mgrid[0:60, 0:80]
    elevation = (400.0 * np.exp(-((x - 40) ** 2 + (y - 30) ** 2) / (2 * 12.0**2))).astype(np.float32)
    grid = terrain.TerrainGrid(elevation=elevation, x=np.linspace(0.0, 790.0, 80), y=np.linspace(0.0, 590.0, 60), zoom=12)
    fig = Figure(figsize=(3, 2), dpi=100, facecolor=bg)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_facecolor(bg)
    ax.axis("off")
    if under:  # a layer below the hillshade, so the pixels under it are not one color
        ax.fill_between([0, 400], 0, 300, color="#3366aa", zorder=0.3)
    theme = theme_lib.load_theme("terracotta")
    render_terrain._add_terrain_artists(ax, grid, theme, 1.0, None)
    ax.set_xlim(grid.extent[:2])
    ax.set_ylim(grid.extent[2:])
    ax.set_aspect("auto")  # fill the figure, as the poster's crop does
    if not fast:
        ax.images[0].__class__ = AxesImage
    buf = io.BytesIO()
    fig.savefig(buf, format="raw", dpi=100, facecolor=bg)
    return np.frombuffer(buf.getvalue(), dtype=np.uint8).reshape(200, 300, 4).copy()


@pytest.mark.parametrize("under", [False, True])
def test_fast_hillshade_matches_plain_drawing(under: bool) -> None:
    """Both Agg paths (one background color, mixed pixels) give the AxesImage pixels within 1 level."""
    fast = _hillshade_pixels("#F5EDE3", under, fast=True).astype(int)
    plain = _hillshade_pixels("#F5EDE3", under, fast=False).astype(int)
    assert np.abs(fast - plain).max() <= 1
    assert (fast != _hillshade_pixels("#F5EDE3", under, fast=True)).sum() == 0  # deterministic
    assert np.ptp(fast[..., 0]) > 10  # the hillshade is visible


def test_fast_hillshade_falls_back_for_transparent_background() -> None:
    fast = _hillshade_pixels("#F5EDE380", False, fast=True)
    plain = _hillshade_pixels("#F5EDE380", False, fast=False)
    assert np.array_equal(fast, plain)


@pytest.mark.parametrize(("bg", "plain_draws"), [("#F5EDE3", 0), ("#F5EDE380", 1)])
def test_fast_hillshade_uses_plain_drawing_only_for_transparent_pixels(
    monkeypatch: pytest.MonkeyPatch, bg: str, plain_draws: int
) -> None:
    calls: list[object] = []
    plain_draw = AxesImage.draw

    def counting_draw(self: AxesImage, renderer: RendererBase) -> None:
        if isinstance(self, render_terrain._HillshadeImage):
            calls.append(self)
        plain_draw(self, renderer)

    monkeypatch.setattr(AxesImage, "draw", counting_draw)
    _hillshade_pixels(bg, False, fast=True)
    assert len(calls) == plain_draws


@pytest.mark.parametrize(("fmt", "image_marker"), [("svg", b"<image"), ("pdf", b"/Subtype /Image")])
def test_hillshade_is_drawn_in_vector_output(fmt: str, image_marker: bytes) -> None:
    """SVG and PDF get the hillshade from the plain AxesImage drawing."""
    y, x = np.mgrid[0:60, 0:80]
    elevation = (400.0 * np.exp(-((x - 40) ** 2 + (y - 30) ** 2) / (2 * 12.0**2))).astype(np.float32)
    grid = terrain.TerrainGrid(elevation=elevation, x=np.linspace(0.0, 790.0, 80), y=np.linspace(0.0, 590.0, 60), zoom=12)
    fig = Figure(figsize=(3, 2), dpi=100)
    ax = fig.add_axes((0, 0, 1, 1))
    render_terrain._add_terrain_artists(ax, grid, theme_lib.load_theme("terracotta"), 1.0, None)
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt)
    assert image_marker in buf.getvalue()


@pytest.mark.parametrize("under", [False, True])
@pytest.mark.parametrize("band_rows", [7, 1000])
def test_hillshade_bands_do_not_change_the_pixels(monkeypatch: pytest.MonkeyPatch, under: bool, band_rows: int) -> None:
    """Bands that do not divide the 200 rows, or that are taller than the image, give the pixels of one band per 64 rows."""
    reference = _hillshade_pixels("#F5EDE3", under, fast=True)
    monkeypatch.setattr(render_terrain, "HILLSHADE_BAND_ROWS", band_rows)
    assert np.array_equal(_hillshade_pixels("#F5EDE3", under, fast=True), reference)


@pytest.mark.parametrize("under", [False, True])
def test_threaded_hillshade_matches_serial_drawing(monkeypatch: pytest.MonkeyPatch, under: bool) -> None:
    """Hillshade bands on the thread pool (one background color, mixed pixels) give the pixels of bands in order."""
    monkeypatch.setattr(render_terrain, "_native_blend_hillshade", lambda: None)  # numpy bands (test_blend_native: Rust)
    monkeypatch.setattr(render_terrain, "HILLSHADE_BAND_ROWS", 7)
    serial = _hillshade_pixels("#F5EDE3", under, fast=True)
    pools: list[ThreadPoolExecutor] = []
    thread_pool = render_bands._thread_pool

    def counting_thread_pool() -> ThreadPoolExecutor:
        pools.append(thread_pool())
        return pools[-1]

    monkeypatch.setattr(render_bands, "_thread_pool", counting_thread_pool)
    monkeypatch.setattr(render_bands, "BANDS_PARALLEL_MIN_PIXELS", 0)
    assert np.array_equal(_hillshade_pixels("#F5EDE3", under, fast=True), serial)
    assert pools  # the bands ran on the thread pool
