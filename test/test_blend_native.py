"""The hillshade and fade Agg blends with and without the optional native kernels (maptoposter_native).

The tests that call the extension skip when it is not installed.
"""

import io
import sys
from collections.abc import Buffer, Callable, Iterator
from types import ModuleType

import numpy as np
import pytest
from matplotlib.figure import Figure
from numpy.typing import NDArray

from maptoposter import terrain
from maptoposter import themes as theme_lib
from maptoposter.render import bands, fades
from maptoposter.render import native as render_native
from maptoposter.render import terrain as render_terrain


def _clear_lookups() -> None:
    render_terrain._native_blend_hillshade.cache_clear()
    fades._native_blend_fade.cache_clear()


@pytest.fixture(autouse=True)
def _fresh_lookup() -> Iterator[None]:
    """Each test looks up the native kernels again (the lookup is cached per process)."""
    _clear_lookups()
    yield
    _clear_lookups()


@pytest.fixture
def native() -> ModuleType:
    module: ModuleType = pytest.importorskip("maptoposter_native")
    return module


def _use_numpy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(render_native.NATIVE_ENV, "0")
    _clear_lookups()


def _raw(fig: Figure) -> NDArray[np.uint8]:
    buf = io.BytesIO()
    fig.savefig(buf, format="raw", dpi=fig.dpi, facecolor=fig.get_facecolor())
    width, height = fig.canvas.get_width_height()
    return np.frombuffer(buf.getvalue(), dtype=np.uint8).reshape(height, width, 4).copy()


def _hillshade_pixels(under: bool, size: tuple[float, float] = (3.07, 2.13), dpi: float = 100) -> NDArray[np.uint8]:
    """RGBA pixels of a map with a hillshade on an odd grid (37 x 53 cells). under: a layer below, so the pixels are not one color."""
    y, x = np.mgrid[0:37, 0:53]
    elevation = (400.0 * np.exp(-((x - 20) ** 2 + (y - 17) ** 2) / (2 * 9.0**2)) + 3.0 * x).astype(np.float32)
    grid = terrain.TerrainGrid(elevation=elevation, x=np.linspace(0.0, 520.0, 53), y=np.linspace(0.0, 360.0, 37), zoom=12)
    fig = Figure(figsize=size, dpi=dpi, facecolor="#F5EDE3")
    ax = fig.add_axes((0.03, 0.05, 0.9, 0.91))
    ax.set_facecolor("#F5EDE3")
    ax.axis("off")
    if under:
        ax.fill_between([0, 260], 0, 200, color="#3366aa", zorder=0.3)
    render_terrain._add_terrain_artists(ax, grid, theme_lib.load_theme("terracotta"), 1.0, None)
    ax.set_xlim(grid.extent[:2])
    ax.set_ylim(grid.extent[2:])
    ax.set_aspect("auto")
    return _raw(fig)


def _fade_pixels(location: str) -> NDArray[np.uint8]:
    """RGBA pixels of a fade over random pixels; about 330 rows per fade, so some runs of equal rows are longer than one row."""
    fig = Figure(figsize=(2.583, 6.1), dpi=256, facecolor="#204060")
    ax = fig.add_axes((0.176, 0.098, 0.7, 0.852))
    ax.axis("off")
    pixels = np.random.default_rng(0).integers(0, 256, (40, 60, 3), dtype=np.uint8)
    ax.imshow(pixels, extent=(0, 1, 0, 1), aspect="auto", interpolation="nearest", zorder=1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fades.create_gradient_fade(ax, "#c04020", location=location)
    return _raw(fig)


def _record_threads(monkeypatch: pytest.MonkeyPatch, module: ModuleType, name: str) -> list[int]:
    """Wrap a native kernel: the thread count of each call is appended to the returned list."""
    kernel: Callable[..., None] = getattr(module, name)
    threads: list[int] = []

    def recording(*args: object) -> None:
        assert isinstance(args[-1], int)
        threads.append(args[-1])
        kernel(*args)

    monkeypatch.setattr(module, name, recording)
    _clear_lookups()
    return threads


@pytest.mark.parametrize("under", [False, True])
@pytest.mark.parametrize("parallel", [False, True])
def test_native_hillshade_matches_numpy(monkeypatch: pytest.MonkeyPatch, native: ModuleType, under: bool, parallel: bool) -> None:
    """Native and numpy blends give the same bytes: one background color, mixed pixels, bands in order and on threads."""
    if parallel:
        monkeypatch.setattr(bands, "BANDS_PARALLEL_MIN_PIXELS", 0)
    monkeypatch.setattr(render_terrain, "HILLSHADE_BAND_ROWS", 7)
    threads = _record_threads(monkeypatch, native, "blend_hillshade")
    fast = _hillshade_pixels(under)
    assert threads == [bands.thread_count() if parallel else 1]
    _use_numpy(monkeypatch)
    reference = _hillshade_pixels(under)
    assert threads == [bands.thread_count() if parallel else 1]  # the numpy path did not call it
    np.testing.assert_array_equal(fast, reference)
    assert np.ptp(fast[..., 0]) > 10  # the hillshade is visible


@pytest.mark.parametrize("location", ["bottom", "top"])
@pytest.mark.parametrize("parallel", [False, True])
def test_native_fade_matches_numpy(monkeypatch: pytest.MonkeyPatch, native: ModuleType, location: str, parallel: bool) -> None:
    """Native and numpy blends give the same bytes, with bands of 3 rows that cut runs of equal rows."""
    if parallel:
        monkeypatch.setattr(bands, "BANDS_PARALLEL_MIN_PIXELS", 0)
    monkeypatch.setattr(fades, "FADE_BAND_ROWS", 3)
    threads = _record_threads(monkeypatch, native, "blend_fade")
    fast = _fade_pixels(location)
    assert threads == [bands.thread_count() if parallel else 1]
    _use_numpy(monkeypatch)
    np.testing.assert_array_equal(fast, _fade_pixels(location))


def test_native_lookups_find_the_kernels(native: ModuleType) -> None:
    assert render_terrain._native_blend_hillshade() is native.blend_hillshade
    assert fades._native_blend_fade() is native.blend_fade


def test_native_env_zero_uses_numpy(monkeypatch: pytest.MonkeyPatch) -> None:
    _use_numpy(monkeypatch)
    assert render_terrain._native_blend_hillshade() is None
    assert fades._native_blend_fade() is None


def test_numpy_blends_without_the_extension(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(render_native.NATIVE_ENV, raising=False)
    monkeypatch.setitem(sys.modules, "maptoposter_native", None)  # import raises ImportError
    assert render_terrain._native_blend_hillshade() is None
    assert fades._native_blend_fade() is None
    assert np.ptp(_hillshade_pixels(True)[..., 0]) > 10
    _fade_pixels("top")


def test_native_hillshade_on_a_strided_view(native: ModuleType) -> None:
    """A view of a part of a canvas: only its pixels change, as with numpy."""
    rng = np.random.default_rng(3)
    canvas = rng.integers(0, 256, (30, 40, 4), dtype=np.uint8)
    region = canvas[4:29, 3:37]
    grid = rng.random((5, 7), dtype=np.float32)
    u = np.linspace(-1.0, 7.5, region.shape[1])
    v = np.linspace(5.2, -0.4, region.shape[0])
    expected = canvas.copy()
    alpha = (render_terrain._upsample_bilinear(grid, u, v) * 256 + 0.5).astype(np.intp)
    for channel, value in enumerate((250, 5, 99)):
        pixel = expected[4:29, 3:37, channel].astype(np.int32)
        expected[4:29, 3:37, channel] = pixel + (((value - pixel) * alpha) >> 8)
    native.blend_hillshade(region, grid, u, v, (250, 5, 99), 4, 3)
    np.testing.assert_array_equal(canvas, expected)


def _bad_hillshade(native: ModuleType, region: Buffer, grid: Buffer, u: Buffer, v: Buffer) -> None:
    native.blend_hillshade(region, grid, u, v, (1, 2, 3), 64, 1)


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("read-only", "writable"),
        ("shape", "shape"),
        ("strided pixels", "contiguous"),
        ("grid 1-D", "two dimensions"),
        ("grid value", "not in 0 to 1"),
        ("grid nan", "not in 0 to 1"),
        ("u length", "values, expected"),
        ("v nan", "not finite"),
    ],
)
def test_native_hillshade_bad_arguments_raise_value_error(native: ModuleType, case: str, message: str) -> None:
    region = np.zeros((4, 6, 4), np.uint8)
    grid: NDArray[np.float32] = np.full((3, 3), 0.5, np.float32)
    u, v = np.zeros(6), np.zeros(4)
    match case:
        case "read-only":
            region.flags.writeable = False
        case "shape":
            region = np.zeros((4, 6, 3), np.uint8)
        case "strided pixels":
            region = np.zeros((4, 12, 4), np.uint8)[:, ::2]
        case "grid 1-D":
            grid = np.full(9, 0.5, np.float32)
        case "grid value":
            grid[1, 1] = 1.5
        case "grid nan":
            grid[1, 1] = np.nan
        case "u length":
            u = np.zeros(5)
        case "v nan":
            v[2] = np.nan
    with pytest.raises(ValueError, match=message):
        _bad_hillshade(native, region, grid, u, v)


@pytest.mark.parametrize(
    ("starts", "tables", "band_rows", "threads", "message"),
    [
        ([1], 1, 64, 1, "run starts"),
        ([0, 0], 2, 64, 1, "run starts"),
        ([0, 4], 2, 64, 1, "run starts"),
        ([0, -1], 2, 64, 1, "run starts"),
        ([0, 2], 1, 64, 1, "tables has"),
        ([0], 1, 0, 1, "band rows"),
        ([0], 1, 64, 0, "thread count"),
    ],
)
def test_native_fade_bad_arguments_raise_value_error(
    native: ModuleType, starts: list[int], tables: int, band_rows: int, threads: int, message: str
) -> None:
    region = np.zeros((4, 6, 4), np.uint8)
    with pytest.raises(ValueError, match=message):
        native.blend_fade(region, np.zeros((tables, 256, 3), np.uint8), np.array(starts, np.int64), band_rows, threads)
    assert not region.any()
