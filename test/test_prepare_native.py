"""The native prepare kernels (maptoposter_native.utm_forward, road_twin_flags) against pyproj and numpy.

Both must give the same bits as the Python code they replace, and the prepare
stage must fall back to it without the extension, with MAPTOPOSTER_NATIVE=0,
on a native error and (projection) on a mismatch with pyproj. The tests that
call the extension skip when it is not installed.
"""

import logging
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import geopandas as gpd
import numpy as np
import pytest
import shapely
from numpy.typing import NDArray
from pyproj import Transformer
from shapely.geometry import LineString, MultiPolygon, Point, Polygon

# The venice fixture of test_bundle: offline prepare_render_data inputs.
from test_bundle import _build, _bundle_file, venice  # noqa: F401

from maptoposter import prepare
from maptoposter.render import native as render_native

type Floats = NDArray[np.float64]


@pytest.fixture(autouse=True)
def _native_utm_on() -> Iterator[None]:
    """A mismatch turns the native projection off for the process; each test starts with it on."""
    prepare._native_utm_ok = True
    yield
    prepare._native_utm_ok = True


@pytest.fixture
def native() -> ModuleType:
    module: ModuleType = pytest.importorskip("maptoposter_native")
    return module


@pytest.fixture
def utm_kernel(native: ModuleType) -> None:
    """Skip where the extension has no utm_forward (it is built for macOS arm64 only)."""
    if not hasattr(native, "utm_forward"):
        pytest.skip("maptoposter_native.utm_forward is macOS arm64 only")


def _pyproj(lon: Floats, lat: Floats, epsg: int) -> tuple[Floats, Floats]:
    x, y = Transformer.from_crs("epsg:4326", f"epsg:{epsg}", always_xy=True).transform(lon, lat)
    return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)


def _native_utm(native: ModuleType, lon: Floats, lat: Floats, zone: int, south: bool, threads: int = 4) -> tuple[Floats, Floats]:
    x, y = np.empty_like(lon), np.empty_like(lat)
    native.utm_forward(lon, lat, x, y, zone, south, threads)
    return x, y


def _same_bits(a: Floats, b: Floats) -> bool:
    return a.shape == b.shape and bool(np.array_equal(a.view(np.uint64), b.view(np.uint64)))


# --- projection: bit identity with pyproj ---


@pytest.mark.usefixtures("utm_kernel")
@pytest.mark.parametrize("zone", [1, 18, 19, 31, 50, 54, 60])
@pytest.mark.parametrize("south", [False, True])
def test_utm_matches_pyproj_bit_for_bit(native: ModuleType, zone: int, south: bool) -> None:
    rng = np.random.default_rng(zone * 2 + south)
    n = 100_000
    lam0 = (zone - 1 + 0.5) * 6 - 180
    lon = lam0 + rng.uniform(-12, 12, n)
    lat = rng.uniform(-90, 90, n)
    # Rounded inputs (as OSM coordinates are) and points far from the zone.
    lon[:1000], lat[:1000] = np.round(lon[:1000], 7), np.round(lat[:1000], 7)
    lon[1000:2000] = rng.uniform(-500, 500, 1000)
    x, y = _native_utm(native, lon, lat, zone, south)
    want_x, want_y = _pyproj(lon, lat, (32700 if south else 32600) + zone)
    assert _same_bits(x, want_x) and _same_bits(y, want_y)


@pytest.mark.usefixtures("utm_kernel")
def test_utm_edge_points_match_pyproj(native: ModuleType) -> None:
    lon = np.array([-71.0, -71.0, -71.0, -71.0, 0.0, -0.0, -69.0, -159.0, 21.0, 180.0, -180.0, 179.999999, 1e-300,
                    -71.0, np.inf, -np.inf, -71.0, -71.0, np.nan, -71.0, np.nan, 600.0, -600.0, 572.95, -572.96])
    lat = np.array([90.0, -90.0, 90.0 + 5e-11, 84.0, 0.0, -0.0, 0.0, 0.0, 0.0, 10.0, -10.0, 80.0, -1e-300,
                    -80.0, 0.0, 0.0, np.inf, -np.inf, 0.0, np.nan, np.inf, 0.0, 0.0, 0.0, 0.0])
    for zone, south in ((19, False), (1, False), (60, True)):
        x, y = _native_utm(native, lon, lat, zone, south)
        want_x, want_y = _pyproj(lon, lat, (32700 if south else 32600) + zone)
        # NaN in gives the same quiet NaN, a failure inf, as PROJ.
        assert _same_bits(x, want_x) and _same_bits(y, want_y), zone
        assert np.isnan(x[18]) and np.isinf(x[14])


@pytest.mark.usefixtures("utm_kernel")
def test_utm_does_not_depend_on_threads(native: ModuleType) -> None:
    rng = np.random.default_rng(7)
    lon, lat = rng.uniform(136, 142, 70_000), rng.uniform(30, 40, 70_000)
    one = _native_utm(native, lon, lat, 54, False, threads=1)
    for threads in (2, 8, 64):
        many = _native_utm(native, lon, lat, 54, False, threads=threads)
        assert _same_bits(one[0], many[0]) and _same_bits(one[1], many[1])


@pytest.mark.usefixtures("utm_kernel")
def test_utm_empty_and_single_point(native: ModuleType) -> None:
    x, y = _native_utm(native, np.zeros(0), np.zeros(0), 19, False)
    assert x.shape == y.shape == (0,)
    x, y = _native_utm(native, np.array([-71.05]), np.array([42.36]), 19, False)
    want = _pyproj(np.array([-71.05]), np.array([42.36]), 32619)
    assert _same_bits(x, want[0]) and _same_bits(y, want[1])


@pytest.mark.usefixtures("utm_kernel")
def test_utm_bad_arguments(native: ModuleType) -> None:
    lon, lat, out = np.zeros(3), np.zeros(3), np.zeros(3)
    with pytest.raises(ValueError, match="zone"):
        native.utm_forward(lon, lat, out, np.zeros(3), 0, False, 1)
    with pytest.raises(ValueError, match="zone"):
        native.utm_forward(lon, lat, out, np.zeros(3), 61, False, 1)
    with pytest.raises(ValueError, match="same length"):
        native.utm_forward(lon, np.zeros(2), out, np.zeros(3), 19, False, 1)
    with pytest.raises(ValueError, match="same length"):
        native.utm_forward(lon, lat, out, np.zeros(2), 19, False, 1)
    with pytest.raises(ValueError, match="threads"):
        native.utm_forward(lon, lat, out, np.zeros(3), 19, False, 0)
    with pytest.raises(ValueError, match="overlap"):
        native.utm_forward(lon, lat, lon, np.zeros(3), 19, False, 1)
    with pytest.raises(ValueError, match="overlap"):
        native.utm_forward(lon, lat, out, out, 19, False, 1)
    with pytest.raises(ValueError, match="contiguous"):
        native.utm_forward(np.zeros(6)[::2], lat, out, np.zeros(3), 19, False, 1)
    readonly = np.zeros(3)
    readonly.flags.writeable = False
    with pytest.raises(ValueError, match="writable"):
        native.utm_forward(lon, lat, readonly, np.zeros(3), 19, False, 1)
    with pytest.raises((ValueError, BufferError, TypeError)):
        native.utm_forward(lon.astype(np.float32), lat, out, np.zeros(3), 19, False, 1)


# --- projection in the prepare stage ---


@pytest.mark.usefixtures("utm_kernel")
def test_transform_uses_native_and_matches_pyproj(native: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    real = native.utm_forward

    def counting(*args: Any) -> None:
        calls.append(args[4])
        real(*args)

    monkeypatch.setattr(native, "utm_forward", counting)
    rng = np.random.default_rng(3)
    lon, lat = rng.uniform(-76, -66, 5000), rng.uniform(40, 45, 5000)
    x, y = prepare._transform("epsg:4326", "EPSG:32619", lon, lat)
    assert calls == [19]
    want = _pyproj(lon, lat, 32619)
    assert _same_bits(x, want[0]) and _same_bits(y, want[1])


@pytest.mark.parametrize(
    ("src", "dst", "zone"),
    [
        ("epsg:4326", "EPSG:32619", (19, False)),
        ("EPSG:4326", "epsg:32760", (60, True)),
        ("epsg:4326", "EPSG:32661", None),  # UPS north
        ("epsg:4326", "EPSG:3857", None),
        ("EPSG:4258", "EPSG:32619", None),  # ETRS89, not WGS 84
        ("epsg:4326", "EPSG:25832", None),  # ETRS89 / UTM
    ],
)
def test_utm_zone_only_for_wgs84_utm(src: str, dst: str, zone: tuple[int, bool] | None) -> None:
    assert prepare._utm_zone(src, dst) == zone


def test_transform_without_native_is_pyproj(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(render_native.NATIVE_ENV, "0")
    lon, lat = np.array([-71.06, -70.5]), np.array([42.36, 42.0])
    x, y = prepare._transform("epsg:4326", "EPSG:32619", lon, lat)
    want = _pyproj(lon, lat, 32619)
    assert _same_bits(x, want[0]) and _same_bits(y, want[1])
    monkeypatch.delenv(render_native.NATIVE_ENV)
    monkeypatch.setitem(sys.modules, "maptoposter_native", None)  # import raises ImportError
    x, y = prepare._transform("epsg:4326", "EPSG:32619", lon, lat)
    assert _same_bits(x, want[0]) and _same_bits(y, want[1])


def test_module_without_utm_forward_uses_pyproj_silently(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The extension has utm_forward on macOS arm64 only; elsewhere pyproj projects, with no warning."""
    module = ModuleType("maptoposter_native")
    monkeypatch.setattr(prepare, "native_module", lambda: module)
    lon, lat = np.array([-71.06, -70.5]), np.array([42.36, 42.0])
    with caplog.at_level(logging.DEBUG, logger="maptoposter.prepare"):
        x, y = prepare._transform("epsg:4326", "EPSG:32619", lon, lat)
    want = _pyproj(lon, lat, 32619)
    assert _same_bits(x, want[0]) and _same_bits(y, want[1])
    assert caplog.records == []
    assert prepare._native_utm_ok


@pytest.mark.usefixtures("utm_kernel")
def test_native_projection_error_falls_back(
    native: ModuleType, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def broken(*_args: Any) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(native, "utm_forward", broken)
    lon, lat = np.array([-71.06]), np.array([42.36])
    with caplog.at_level(logging.WARNING, logger="maptoposter.prepare"):
        x, y = prepare._transform("epsg:4326", "EPSG:32619", lon, lat)
    assert "Native projection failed (RuntimeError: boom)" in caplog.text
    want = _pyproj(lon, lat, 32619)
    assert _same_bits(x, want[0]) and _same_bits(y, want[1])
    assert prepare._native_utm_ok, "an error does not turn the kernel off"


@pytest.mark.usefixtures("utm_kernel")
def test_native_projection_mismatch_falls_back_for_the_process(
    native: ModuleType, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    real = native.utm_forward
    calls: list[int] = []

    def off_by_one_ulp(lon: Floats, lat: Floats, x: Floats, y: Floats, *rest: Any) -> None:
        calls.append(len(lon))
        real(lon, lat, x, y, *rest)
        x[len(x) // 2] = np.nextafter(x[len(x) // 2], np.inf)

    monkeypatch.setattr(native, "utm_forward", off_by_one_ulp)
    rng = np.random.default_rng(5)
    lon, lat = rng.uniform(-72, -66, 4097), rng.uniform(40, 45, 4097)
    with caplog.at_level(logging.WARNING, logger="maptoposter.prepare"):
        x, y = prepare._transform("epsg:4326", "EPSG:32619", lon, lat)
    assert "differs from pyproj" in caplog.text
    want = _pyproj(lon, lat, 32619)
    assert _same_bits(x, want[0]) and _same_bits(y, want[1])
    assert not prepare._native_utm_ok
    prepare._transform("epsg:4326", "EPSG:32619", lon, lat)
    assert calls == [4097], "not called again in this process"


@pytest.mark.usefixtures("utm_kernel")
def test_sample_covers_first_and_last_point(native: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    real = native.utm_forward

    def last_wrong(lon: Floats, lat: Floats, x: Floats, y: Floats, *rest: Any) -> None:
        real(lon, lat, x, y, *rest)
        y[-1] += 1.0

    monkeypatch.setattr(native, "utm_forward", last_wrong)
    lon, lat = np.linspace(-72, -66, 10_001), np.linspace(40, 45, 10_001)
    _x, y = prepare._transform("epsg:4326", "EPSG:32619", lon, lat)
    assert _same_bits(y, _pyproj(lon, lat, 32619)[1])


# --- projected geometries (polygon and line layers) ---


def _layer() -> gpd.GeoDataFrame:
    lon, lat = -71.06, 42.36
    hole = [(lon + 0.001, lat + 0.001), (lon + 0.002, lat + 0.001), (lon + 0.002, lat + 0.002)]
    square = [(lon, lat), (lon + 0.01, lat), (lon + 0.01, lat + 0.01), (lon, lat + 0.01)]
    return gpd.GeoDataFrame(
        geometry=[
            Polygon(square, [hole]),
            MultiPolygon([Polygon(square), Polygon([(lon - 1, lat), (lon - 1.1, lat), (lon - 1, lat + 0.1)])]),
            None,
            Polygon(),
            LineString([(lon, lat), (lon + 0.5, lat + 0.5)]),
            Point(lon, lat),
        ],
        crs="EPSG:4326",
    )


def _assert_same_geometries(got: NDArray[np.object_], want: NDArray[np.object_]) -> None:
    assert len(got) == len(want)
    got_list: list[shapely.Geometry | None] = got.tolist()
    want_list: list[shapely.Geometry | None] = want.tolist()
    for g, w in zip(got_list, want_list, strict=True):
        if w is None or g is None:
            assert g is w
            continue
        assert g.geom_type == w.geom_type
        assert _same_bits(shapely.get_coordinates(g), shapely.get_coordinates(w))
        assert shapely.equals_exact(g, w, tolerance=0)


@pytest.mark.usefixtures("utm_kernel")
def test_projected_geometries_match_to_crs(native: ModuleType) -> None:
    gdf = _layer()
    got = prepare._projected_geometries(gdf, "EPSG:32619")
    want = np.asarray(gdf.to_crs("EPSG:32619").geometry.array, dtype=object)
    _assert_same_geometries(got, want)
    # The input is not changed.
    assert gdf.geometry.iloc[0].exterior.coords[0] == (-71.06, 42.36)


@pytest.mark.usefixtures("utm_kernel")
def test_projected_geometries_fall_back_to_to_crs(native: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_args: Any) -> None:
        raise AssertionError("native projection used")

    monkeypatch.setattr(native, "utm_forward", fail)
    gdf = _layer()
    # 3D coordinates, a non-UTM target, another source CRS: geopandas' to_crs.
    z = gpd.GeoDataFrame(geometry=[LineString([(-71.0, 42.0, 5.0), (-70.0, 42.5, 6.0)])], crs="EPSG:4326")
    for frame, crs in ((z, "EPSG:32619"), (gdf, "EPSG:3857"), (gpd.GeoDataFrame(geometry=list(gdf.geometry), crs="EPSG:4258"), "EPSG:32619")):
        got = prepare._projected_geometries(frame, crs)
        _assert_same_geometries(got, np.asarray(frame.to_crs(crs).geometry.array, dtype=object))


@pytest.mark.usefixtures("utm_kernel")
def test_polygon_and_line_layers_same_with_and_without_native(native: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    gdf = _layer()
    paths = prepare._polygon_paths(gdf, "EPSG:32619")
    lines = prepare._line_segments(gdf, "EPSG:32619")
    monkeypatch.setenv(render_native.NATIVE_ENV, "0")
    want_paths = prepare._polygon_paths(gdf, "EPSG:32619")
    want_lines = prepare._line_segments(gdf, "EPSG:32619")
    assert paths is not None and want_paths is not None and len(paths) == len(want_paths) == 3
    for p, w in zip(paths, want_paths, strict=True):
        assert _same_bits(np.asarray(p.vertices, dtype=np.float64), np.asarray(w.vertices, dtype=np.float64))
        assert np.array_equal(np.asarray(p.codes), np.asarray(w.codes))
    assert lines is not None and want_lines is not None
    assert all(_same_bits(a, b) for a, b in zip(lines, want_lines, strict=True))


# --- twin flags: same flags as numpy ---


def _flat(edges: list[NDArray[np.float64]]) -> tuple[Floats, NDArray[np.int64]]:
    offsets = np.zeros(len(edges) + 1, dtype=np.int64)
    np.cumsum([len(e) for e in edges], out=offsets[1:])
    coords = np.concatenate(edges).reshape(-1, 2) if edges else np.zeros((0, 2))
    return np.ascontiguousarray(coords, dtype=np.float64), offsets


def _native_twins(native: ModuleType, coords: Floats, offsets: NDArray[np.int64], classes: NDArray[np.uint8], threads: int = 4) -> NDArray[np.bool_]:
    out = np.zeros(len(offsets) - 1, dtype=bool)
    native.road_twin_flags(coords, offsets, classes, out.view(np.uint8), threads)
    return out


def _random_edges(rng: np.random.Generator, n: int) -> tuple[list[NDArray[np.float64]], NDArray[np.uint8]]:
    """Edges drawn from a small pool, reversed, duplicated, palindromic, empty or single-vertex."""
    pool = [rng.integers(0, 4, size=(int(rng.integers(1, 5)), 2)).astype(np.float64) for _ in range(12)]
    edges: list[NDArray[np.float64]] = []
    for _ in range(n):
        base = pool[int(rng.integers(len(pool)))]
        match int(rng.integers(6)):
            case 0:
                edges.append(base[::-1].copy())
            case 1:
                edges.append(np.concatenate([base, base[-2::-1]]))  # palindrome
            case 2:
                edges.append(np.zeros((0, 2)))
            case 3:
                edges.append(-base if rng.integers(2) else base * 0.0 * -1.0)  # signed zeros
            case _:
                edges.append(base.copy())
    return edges, rng.integers(0, 3, size=n).astype(np.uint8)


@pytest.mark.parametrize("seed", range(40))
def test_twin_flags_match_numpy_on_random_edges(native: ModuleType, seed: int) -> None:
    rng = np.random.default_rng(seed)
    edges, classes = _random_edges(rng, int(rng.integers(0, 400)))
    coords, offsets = _flat(edges)
    want = prepare._road_twin_flags(coords, offsets, classes)
    assert np.array_equal(_native_twins(native, coords, offsets, classes), want)
    assert np.array_equal(_native_twins(native, coords, offsets, classes, threads=1), want)


def test_twin_flags_match_numpy_on_the_venice_fixture(native: ModuleType, venice: dict[str, Any]) -> None:  # noqa: F811
    built = _build(venice)
    coords, offsets, classes = built["road_coords"], built["road_offsets"], built["road_classes"]
    want = prepare._road_twin_flags(coords, offsets, classes)
    assert want.any() and np.array_equal(_native_twins(native, coords, offsets, classes), want)


def test_twin_flags_nan_and_empty(native: ModuleType) -> None:
    edges = [np.array([[np.nan, 1.0], [2.0, 3.0]]), np.array([[2.0, 3.0], [np.nan, 1.0]]), np.zeros((0, 2))]
    coords, offsets = _flat(edges)
    classes = np.zeros(3, dtype=np.uint8)
    want = prepare._road_twin_flags(coords, offsets, classes)
    assert want.tolist() == [False, True, False]
    assert np.array_equal(_native_twins(native, coords, offsets, classes), want)
    coords, offsets = _flat([])
    assert _native_twins(native, coords, offsets, np.zeros(0, dtype=np.uint8)).shape == (0,)


def test_twin_flags_bad_arguments(native: ModuleType) -> None:
    coords, offsets = _flat([np.array([[0.0, 0.0], [1.0, 1.0]])])
    classes, out = np.zeros(1, dtype=np.uint8), np.zeros(1, dtype=np.uint8)
    with pytest.raises(ValueError, match="offsets"):
        native.road_twin_flags(coords, np.array([0, 3]), classes, out, 1)
    with pytest.raises(ValueError, match="offsets"):
        native.road_twin_flags(coords, np.array([1, 2]), classes, out, 1)
    with pytest.raises(ValueError, match="classes"):
        native.road_twin_flags(coords, offsets, np.zeros(2, dtype=np.uint8), np.zeros(2, dtype=np.uint8), 1)
    with pytest.raises(ValueError, match="one byte per edge"):
        native.road_twin_flags(coords, offsets, classes, np.zeros(2, dtype=np.uint8), 1)
    with pytest.raises(ValueError, match="overlap"):
        native.road_twin_flags(coords, offsets, classes, classes, 1)
    with pytest.raises(ValueError, match="threads"):
        native.road_twin_flags(coords, offsets, classes, out, 0)


def test_twin_flags_error_falls_back(native: ModuleType, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    def broken(*_args: Any) -> None:
        raise ValueError("bad")

    monkeypatch.setattr(native, "road_twin_flags", broken)
    coords, offsets = _flat([np.array([[0.0, 0.0], [1.0, 1.0]]), np.array([[1.0, 1.0], [0.0, 0.0]])])
    classes = np.zeros(2, dtype=np.uint8)
    with caplog.at_level(logging.WARNING, logger="maptoposter.prepare"):
        assert prepare._twin_flags(coords, offsets, classes).tolist() == [False, True]
    assert "Native road twin flags failed (ValueError: bad)" in caplog.text


def test_twin_flags_without_native(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "maptoposter_native", None)
    coords, offsets = _flat([np.array([[0.0, 0.0], [1.0, 1.0]]), np.array([[1.0, 1.0], [0.0, 0.0]])])
    assert prepare._twin_flags(coords, offsets, np.zeros(2, dtype=np.uint8)).tolist() == [False, True]


# --- the whole bundle ---


def test_bundle_file_same_with_and_without_native(
    native: ModuleType, venice: dict[str, Any], monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    used: list[str] = []
    kernels = [name for name in ("utm_forward", "road_twin_flags") if hasattr(native, name)]
    for name in kernels:
        real = getattr(native, name)

        def spy(*args: Any, _real: Any = real, _name: str = name) -> None:
            used.append(_name)
            _real(*args)

        monkeypatch.setattr(native, name, spy)
    _build(venice)
    path: Path = _bundle_file(venice)
    with_native = path.read_bytes()
    assert set(kernels) <= set(used)
    path.unlink()
    monkeypatch.setenv(render_native.NATIVE_ENV, "0")
    used.clear()
    _build(venice)
    assert used == []
    assert path.read_bytes() == with_native
