"""Prepared bundle file (maptoposter.bundle, prepared_v5): round trip, failure paths, cache behaviour.

Offline: the bundle is built from the committed Venice fixture (street graph,
polygon layers) plus a few synthetic rail lines, as test_golden builds it.
"""

import importlib.util
import logging
import mmap
import pickle
import socket
import struct
import sys
import threading
from pathlib import Path
from types import ModuleType
from typing import Any, Literal

import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox
import pytest
from matplotlib.figure import Figure
from matplotlib.path import Path as MplPath
from pyproj import CRS, Transformer
from shapely.geometry import LineString, MultiLineString

from maptoposter import bundle, bundle_format, config, parallel, prepare
from maptoposter import cache as pickle_cache
from maptoposter import layers as layers_lib
from maptoposter import themes as theme_lib
from maptoposter.features import FeatureLayer
from maptoposter.fetch import osm
from maptoposter.options import RenderOptions
from maptoposter.prepare import PreparedData
from maptoposter.render import poster

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_DIR = REPO_ROOT / "test" / "fixtures" / "venice"
SMALL_FIXTURE = REPO_ROOT / "test" / "fixtures" / "bundle" / "small.mtpb"
POINT = (45.4371908, 12.3345898)
DIST = 666.6666666666666
ROAD_FIELDS: tuple[Literal["road_coords", "road_offsets", "road_classes", "road_twins"], ...] = (
    "road_coords", "road_offsets", "road_classes", "road_twins",
)


def _no_network(*_a: object, **_k: object) -> list[tuple[Any, ...]]:
    raise socket.gaierror("network disabled in test_bundle")


def _rail() -> gpd.GeoDataFrame:
    lon, lat = POINT[1], POINT[0]
    return gpd.GeoDataFrame(
        geometry=[
            LineString([(lon - 0.002, lat), (lon + 0.002, lat + 0.001)]),
            MultiLineString([[(lon, lat - 0.002), (lon, lat + 0.002)], [(lon + 0.001, lat), (lon + 0.003, lat), (lon + 0.003, lat + 0.001)]]),
        ],
        crs="EPSG:4326",
    )


@pytest.fixture
def venice(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """Offline inputs of prepare_render_data, a tmp cache dir, and a build counter."""
    monkeypatch.setattr(socket, "getaddrinfo", _no_network)
    graph: nx.MultiDiGraph = ox.load_graphml(FIXTURE_DIR / "graph.graphml.gz")
    features = {p.stem: gpd.read_file(p) for p in sorted(FIXTURE_DIR.glob("*.gpkg"))}
    features["rail"] = _rail()
    builds = {"streets": 0}

    def fake_streets(point: tuple[float, float], dist: float) -> nx.MultiDiGraph:
        builds["streets"] += 1
        return graph

    def fake_features(point: tuple[float, float], dist: float, tags: dict[str, Any], name: str) -> FeatureLayer:
        return FeatureLayer.from_frame(features.get(name, gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")))

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    monkeypatch.setattr(config, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(osm, "fetch_streets", fake_streets)
    monkeypatch.setattr(osm, "fetch_features", fake_features)
    layers = layers_lib.load_layers_config()
    key = pickle_cache._prepared_key(POINT, DIST, layers_lib._layers_config_hash(layers), False)
    return {"cache": cache_dir, "layers": layers, "key": key, "builds": builds}


def _assert_same(got: PreparedData, want: PreparedData) -> None:
    """Every data field equal: arrays exact with the same dtype and shape, polygon arrays and Path attributes, layer order, CRS.

    bundle_path is where the data is stored, not data: test_bundle_path_is_the_cache_file checks it.
    """
    skip = {"bundle_path", "center_xy"}
    assert [k for k in got if k not in skip] == [k for k in want if k not in skip]
    assert got.get("center_xy") == want.get("center_xy")
    for field in ROAD_FIELDS:
        assert got[field].dtype == want[field].dtype, field
        assert got[field].shape == want[field].shape, field
        assert np.array_equal(got[field], want[field]), field
    assert list(got["polygons"]) == list(want["polygons"])
    for name, want_layer in want["polygons"].items():
        got_layer = got["polygons"][name]
        if want_layer is None:
            assert got_layer is None, name
            continue
        assert type(got_layer) is bundle.PolygonLayer and len(got_layer) == len(want_layer), name
        for attr in ("vertices", "codes", "offsets"):
            ga, wa = getattr(got_layer, attr), getattr(want_layer, attr)
            assert ga.dtype == wa.dtype and ga.shape == wa.shape and np.array_equal(ga, wa), (name, attr)
        for g, w in zip(got_layer.paths(), want_layer.paths(), strict=True):
            assert type(g) is MplPath
            assert g.__dict__.keys() == w.__dict__.keys()
            for attr, wv in w.__dict__.items():
                gv = g.__dict__[attr]
                if isinstance(wv, np.ndarray):
                    assert gv.dtype == wv.dtype and gv.shape == wv.shape and np.array_equal(gv, wv), (name, attr)
                else:
                    assert type(gv) is type(wv) and gv == wv, (name, attr)
    assert list(got["lines"]) == list(want["lines"])
    for name, want_lines in want["lines"].items():
        got_lines = got["lines"][name]
        if want_lines is None:
            assert got_lines is None, name
            continue
        assert got_lines is not None and len(got_lines) == len(want_lines), name
        for got_line, want_line in zip(got_lines, want_lines, strict=True):
            assert got_line.dtype == want_line.dtype and got_line.shape == want_line.shape, name
            assert np.array_equal(got_line, want_line), name
    assert type(got["crs"]) is type(want["crs"])
    assert got["crs"] == want["crs"]
    if isinstance(want["crs"], CRS):
        assert got["crs"].srs == want["crs"].srs


def _all_arrays(prepared: PreparedData) -> list[np.ndarray]:
    arrays = [prepared[f] for f in ROAD_FIELDS]
    for layer in prepared["polygons"].values():
        if layer is not None:
            arrays += [layer.vertices, layer.codes, layer.offsets]
            for p in layer.paths():
                arrays += [np.asarray(p.vertices), np.asarray(p.codes)]
    for lines in prepared["lines"].values():
        arrays += list(lines or [])
    return arrays


def _build(venice: dict[str, Any]) -> PreparedData:
    return prepare.prepare_render_data(POINT, DIST, venice["layers"])


def _bundle_file(venice: dict[str, Any]) -> Path:
    return Path(pickle_cache._prepared_path(venice["key"]))


# --- round trip ---


def test_round_trip_every_field_equal(venice: dict[str, Any]) -> None:
    built = _build(venice)
    assert venice["builds"]["streets"] == 1
    assert _bundle_file(venice).is_file()
    # The fixture has polygon layers, a line layer and empty (None) layers.
    assert built["polygons"]["water"] and built["lines"]["rail"]
    assert any(v is None for v in built["polygons"].values())
    assert isinstance(built["crs"], CRS)

    loaded = _build(venice)

    assert venice["builds"]["streets"] == 1, "second run loads the bundle"
    _assert_same(loaded, built)


def test_bundle_path_is_the_cache_file(venice: dict[str, Any]) -> None:
    """The prepared data names the bundle file it was written to or read from (render.native_poster maps it)."""
    built = _build(venice)
    assert built.get("bundle_path") == str(_bundle_file(venice))
    loaded = bundle.load_prepared(venice["key"])
    assert loaded is not None and loaded.get("bundle_path") == str(_bundle_file(venice))
    assert bundle.read_bundle(SMALL_FIXTURE).get("bundle_path") == str(SMALL_FIXTURE)
    assert "bundle_path" not in bundle.bundle_arrays(built)[1], "not stored in the metadata"


def test_path_codes_are_matplotlib_path_codes() -> None:
    assert (bundle.MOVETO, bundle.LINETO, bundle.CLOSEPOLY) == (int(MplPath.MOVETO), int(MplPath.LINETO), int(MplPath.CLOSEPOLY))
    assert np.dtype(MplPath.code_type) == np.dtype(np.uint8)


@pytest.mark.parametrize("source", ["built", "loaded"])
def test_polygon_layer_paths_are_built_once_as_the_path_constructor_builds_them(venice: dict[str, Any], source: str) -> None:
    """
    The flat layer arrays are those of its Path list (_path_arrays, as the
    writer stored a Path list before PolygonLayer), and paths() gives, once,
    the Paths that Path(vertices, codes) gives: bit for bit, every attribute.
    """
    built = _build(venice)
    prepared = built if source == "built" else _build(venice)
    layers = [layer for layer in prepared["polygons"].values() if layer is not None]
    assert layers and all(type(layer) is bundle.PolygonLayer for layer in layers)
    for layer in layers:
        paths = layer.paths()
        assert layer.paths() is paths
        assert len(paths) == len(layer) > 0
        for got, want in zip(bundle._path_arrays(paths), (layer.vertices, layer.codes, layer.offsets), strict=True):
            assert got.dtype == want.dtype and got.shape == want.shape
            assert np.array_equal(got.view(np.uint8), np.ascontiguousarray(want).view(np.uint8))
        bounds = layer.offsets.tolist()
        for path, a, b in zip(paths, bounds[:-1], bounds[1:], strict=True):
            ref = MplPath(layer.vertices[a:b], layer.codes[a:b])
            got_attrs, want_attrs = vars(path).copy(), vars(ref).copy()
            got_v, want_v = got_attrs.pop("_vertices"), want_attrs.pop("_vertices")
            assert got_v.dtype == want_v.dtype and got_v.shape == want_v.shape
            assert np.array_equal(got_v.view(np.uint64), want_v.view(np.uint64))
            got_c, want_c = got_attrs.pop("_codes"), want_attrs.pop("_codes")
            assert got_c.dtype == want_c.dtype and np.array_equal(got_c, want_c)
            assert got_attrs == want_attrs
            assert [type(v) for v in got_attrs.values()] == [type(v) for v in want_attrs.values()]


def test_loaded_arrays_are_read_only(venice: dict[str, Any]) -> None:
    _build(venice)
    loaded = _build(venice)
    for arr in _all_arrays(loaded):
        assert not arr.flags.writeable
    with pytest.raises(ValueError):
        loaded["road_coords"][0, 0] = 0.0


@pytest.mark.parametrize("road_options", [None, ("separate", "keep"), ("combined", "keep")], ids=["default", "separate-keep", "combined-keep"])
def test_render_from_loaded_bundle_is_byte_identical(venice: dict[str, Any], tmp_path: Path, road_options: tuple[str, str] | None) -> None:
    """The renderers draw the read-only loaded bundle exactly as the bundle they built in memory."""
    built = _build(venice)
    loaded = _build(venice)
    theme = theme_lib.load_theme("forest")
    extra: dict[str, Any] = {} if road_options is None else {"road_render": road_options[0], "road_twins": road_options[1]}
    options = RenderOptions(POINT, DIST, "png", venice["layers"], width=2.0, height=2.5, city="Venice", country="Italy", **extra)
    poster.render_poster(built, theme, str(tmp_path / "built.png"), options)
    poster.render_poster(loaded, theme, str(tmp_path / "loaded.png"), options)
    assert (tmp_path / "built.png").read_bytes() == (tmp_path / "loaded.png").read_bytes()


def test_round_trip_edge_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No road edges, an empty layer list, a Path without codes, a string CRS."""
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    prepared: PreparedData = {
        "road_coords": np.zeros((0, 2)),
        "road_offsets": np.zeros(1, dtype=np.int64),
        "road_classes": np.zeros(0, dtype=np.uint8),
        "road_twins": np.zeros(0, dtype=bool),
        "polygons": {
            "water": bundle.PolygonLayer.from_paths([]),
            "parks": bundle.PolygonLayer.from_paths([MplPath(np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]))]),
        },
        "lines": {"rail": []},
        "crs": "EPSG:32633",
    }
    bundle.store_prepared("prepared_v5_edge", prepared)
    loaded = bundle.load_prepared("prepared_v5_edge")
    assert loaded is not None
    for field in ROAD_FIELDS:
        assert loaded[field].dtype == prepared[field].dtype and loaded[field].shape == prepared[field].shape
    water = loaded["polygons"]["water"]
    assert water is not None and water.paths() == [] and loaded["lines"]["rail"] == []
    parks_layer = loaded["polygons"]["parks"]
    assert parks_layer is not None and len(parks_layer) == 1
    parks = parks_layer.paths()
    # A Path without codes is stored with the codes make_compound_path would give it.
    assert parks[0].codes is not None and np.asarray(parks[0].codes).tolist() == [MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO]
    assert loaded["crs"] == "EPSG:32633"


def test_file_layout_is_aligned_and_little_endian(venice: dict[str, Any]) -> None:
    _build(venice)
    data = _bundle_file(venice).read_bytes()
    magic, version, header_size, fingerprint = struct.unpack_from("<8sIIQ", data, 0)
    assert (magic, version, header_size, fingerprint) == (bundle_format.MAGIC, bundle_format.FORMAT_VERSION, bundle_format.HEADER_SIZE, bundle_format.LAYOUT_FINGERPRINT)
    entries, meta = bundle_format.read_table(data)
    assert [e.name for e in entries][:4] == list(ROAD_FIELDS)
    assert all(e.offset % bundle_format.ALIGN == 0 for e in entries)
    assert entries[-1].offset + entries[-1].length == len(data)
    assert isinstance(meta, dict) and set(meta) == {"crs", "polygons", "lines", "center_xy"}


def test_unsupported_crs_is_not_cached(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    prepared: PreparedData = {
        "road_coords": np.zeros((0, 2)), "road_offsets": np.zeros(1, dtype=np.int64), "road_classes": np.zeros(0, dtype=np.uint8),
        "road_twins": np.zeros(0, dtype=bool), "polygons": {}, "lines": {}, "crs": 32633,
    }
    with pytest.raises(pickle_cache.CacheError, match="Cache write failed"):
        bundle.store_prepared("prepared_v5_bad", prepared)
    assert list(tmp_path.iterdir()) == []


# --- failure paths: an invalid file is a miss with a warning, then a rebuild overwrites it ---


def _patch_u32(at: int, value: int) -> Any:
    def patch(data: bytearray) -> None:
        struct.pack_into("<I", data, at, value)
    return patch


def _patch_entry(field: int, fmt: str, value: Any) -> Any:
    """Patch one field of the first table entry (name off, name len, dtype, ndim, reserved, dim0, dim1, offset, length)."""
    offsets = (0, 8, 12, 13, 14, 16, 24, 32, 40)

    def patch(data: bytearray) -> None:
        struct.pack_into(fmt, data, bundle_format.HEADER_SIZE + offsets[field], value)
    return patch


def _set_bytes(at: int, value: bytes) -> Any:
    def patch(data: bytearray) -> None:
        data[at:at + len(value)] = value
    return patch


def _road_twins_value(value: int) -> Any:
    def patch(data: bytearray) -> None:
        entry = next(e for e in bundle_format.read_table(bytes(data))[0] if e.name == "road_twins")
        data[entry.offset] = value
    return patch


CORRUPTIONS: dict[str, Any] = {
    "bad magic": _set_bytes(0, b"NOTABNDL"),
    "pickle at the bundle path": lambda data: data.__setitem__(slice(None), pickle.dumps({"road_coords": 1})),
    "bad version": _patch_u32(8, bundle_format.FORMAT_VERSION + 1),
    "bad header size": _patch_u32(12, bundle_format.HEADER_SIZE + 8),
    "bad layout fingerprint": _set_bytes(16, b"\x00" * 8),
    "array count too large": _patch_u32(24, 1_000_000),
    "table points out of bounds": _patch_entry(7, "<Q", 1 << 40),
    "offset into the header": _patch_entry(7, "<Q", 0),
    "length does not match shape": _patch_entry(8, "<Q", 8),
    "wrong dtype code": _patch_entry(2, "<B", 99),
    "valid dtype code, wrong field dtype": _patch_entry(2, "<B", 2),
    "bad ndim": _patch_entry(3, "<B", 3),
    "name out of bounds": _patch_entry(0, "<Q", 1 << 30),
    "bool array not 0 or 1": _road_twins_value(7),
    "metadata not JSON": lambda data: _set_bytes(struct.unpack_from("<Q", data, 56)[0], b"\xff")(data),
}


def _misaligned(data: bytearray) -> None:
    # Offset 8 past an aligned array start: in bounds, but not 64-byte aligned.
    entry_offset = struct.unpack_from("<Q", data, bundle_format.HEADER_SIZE + 32)[0]
    struct.pack_into("<Q", data, bundle_format.HEADER_SIZE + 32, entry_offset + 8)


CORRUPTIONS["misaligned offset"] = _misaligned


def _truncate(at: int | None) -> Any:
    def patch(data: bytearray) -> None:
        del data[(at if at is not None else len(data) // 2):]
    return patch


for _at in (0, 7, bundle_format.HEADER_SIZE - 1, bundle_format.HEADER_SIZE + 5, None, -1):
    CORRUPTIONS[f"truncated at {'half' if _at is None else _at}"] = _truncate(_at)


@pytest.mark.parametrize("name", list(CORRUPTIONS))
def test_invalid_file_is_unmapped(venice: dict[str, Any], monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """A file that fails to load is unmapped at once: Windows cannot replace a mapped file when it is rebuilt."""
    _build(venice)
    path = _bundle_file(venice)
    data = bytearray(path.read_bytes())
    CORRUPTIONS[name](data)
    path.write_bytes(bytes(data))
    maps: list[mmap.mmap] = []

    class RecordingMmap(mmap.mmap):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            maps.append(self)

    monkeypatch.setattr(mmap, "mmap", RecordingMmap)  # bundle calls mmap.mmap
    assert bundle.load_prepared(venice["key"]) is None
    assert all(m.closed for m in maps), "a mapping of the invalid file is still open"


def _corrupt_and_check_rebuild(venice: dict[str, Any], corrupt: Any, caplog: pytest.LogCaptureFixture) -> None:
    built = _build(venice)
    path = _bundle_file(venice)
    data = bytearray(path.read_bytes())
    corrupt(data)
    path.write_bytes(bytes(data))
    builds = venice["builds"]["streets"]

    with caplog.at_level(logging.WARNING, logger="maptoposter.bundle"):
        assert bundle.load_prepared(venice["key"]) is None
    assert "Prepared bundle cache unreadable" in caplog.text

    rebuilt = _build(venice)
    assert venice["builds"]["streets"] == builds + 1, "the invalid file was rebuilt from the raw data"
    _assert_same(rebuilt, built)
    loaded = bundle.load_prepared(venice["key"])
    assert loaded is not None, "the rebuild overwrote the invalid file"
    _assert_same(loaded, built)


@pytest.mark.parametrize("name", list(CORRUPTIONS))
def test_invalid_file_is_a_miss_and_is_rebuilt(
    venice: dict[str, Any], caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    def no_unpickling(*_a: object, **_k: object) -> object:
        raise AssertionError("the prepared bundle must never be unpickled")

    monkeypatch.setattr(pickle, "load", no_unpickling)
    monkeypatch.setattr(pickle, "loads", no_unpickling)
    monkeypatch.setattr(pickle_cache._CacheUnpickler, "load", no_unpickling)
    _corrupt_and_check_rebuild(venice, CORRUPTIONS[name], caplog)


def _metadata_only(meta: bytes) -> bytes:
    """A bundle with no arrays and the given metadata bytes."""
    header = struct.pack(
        "<8sIIQIIQQQQQQ", bundle_format.MAGIC, bundle_format.FORMAT_VERSION, bundle_format.HEADER_SIZE, bundle_format.LAYOUT_FINGERPRINT, 0, 0,
        bundle_format.HEADER_SIZE, bundle_format.HEADER_SIZE, 0, bundle_format.HEADER_SIZE, len(meta), bundle_format.HEADER_SIZE + len(meta),
    )
    return header + meta


# 128 MiB parses the nesting without RecursionError; Windows allows thread stacks below 256 MiB only.
@pytest.mark.parametrize("stack_mib", [0, 128], ids=["default-stack", "large-stack"])
def test_deeply_nested_metadata_is_rejected(stack_mib: int) -> None:
    """Rejected whether json.loads hits the C stack limit (RecursionError) or parses it (a large stack, as on Linux)."""
    data = _metadata_only(b"[" * 100_000 + b"]" * 100_000)
    errors: list[BaseException] = []

    def read() -> None:
        try:
            bundle_format.read_table(data)
        except BaseException as e:  # noqa: BLE001 - checked below, in the test thread.
            errors.append(e)

    if stack_mib:
        previous = threading.stack_size(stack_mib * 1024 * 1024)
        try:
            thread = threading.Thread(target=read)
            thread.start()
        finally:
            threading.stack_size(previous)
        thread.join()
    else:
        read()
    assert len(errors) == 1 and isinstance(errors[0], bundle_format.BundleError), errors
    assert "bad metadata" in str(errors[0])


@pytest.mark.parametrize("meta", [b"[]", b"1", b'"x"', b"null"])
def test_metadata_that_is_not_an_object_is_rejected(meta: bytes) -> None:
    with pytest.raises(bundle_format.BundleError, match="bad metadata: a JSON .*, expected an object"):
        bundle_format.read_table(_metadata_only(meta))


def test_empty_file_is_a_miss(venice: dict[str, Any], caplog: pytest.LogCaptureFixture) -> None:
    _bundle_file(venice).write_bytes(b"")
    with caplog.at_level(logging.WARNING, logger="maptoposter.bundle"):
        assert bundle.load_prepared(venice["key"]) is None
    assert "truncated" in caplog.text


# --- cache behaviour ---


_UNPICKLED: list[str] = []


def _record_unpickling(tag: str) -> str:
    _UNPICKLED.append(tag)
    return tag


class _Sentinel:
    """Records a call if it is ever unpickled."""

    def __reduce__(self) -> tuple[Any, ...]:
        return (_record_unpickling, ("v4 bundle unpickled",))


def test_old_v4_pickle_is_not_read(venice: dict[str, Any]) -> None:
    """A prepared_v4 pickle under the old key is ignored: the bundle is rebuilt from the raw data."""
    v4_key = venice["key"].replace(pickle_cache.PREPARED_CACHE_VERSION, "prepared_v4", 1)
    assert v4_key != venice["key"]
    v4_file = Path(pickle_cache._cache_path(v4_key))
    v4_file.write_bytes(pickle.dumps({"road_coords": _Sentinel()}))
    _UNPICKLED.clear()

    prepared = _build(venice)

    assert _UNPICKLED == []
    assert venice["builds"]["streets"] == 1
    assert len(prepared["road_classes"]) > 0
    assert v4_file.is_file(), "the old file is left alone"
    assert _bundle_file(venice).is_file()


def test_raw_caches_stay_pickles() -> None:
    assert pickle_cache._cache_path("streets_v1_1_2_3").endswith(".pkl")
    assert pickle_cache._prepared_path(pickle_cache._prepared_key((1.0, 2.0), 3.0, "h", False)).endswith(".mtpb")


def test_all_themes_worker_loads_v5_once(venice: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """The --all-themes worker loads the bundle file by key and memoizes it per process."""
    built = _build(venice)
    rendered: list[PreparedData] = []
    loads: list[str] = []
    real_load = bundle.load_prepared

    def counting_load(key: str) -> PreparedData | None:
        loads.append(key)
        return real_load(key)

    monkeypatch.setattr(parallel, "load_prepared", counting_load)
    monkeypatch.setattr(parallel, "render_poster", lambda prepared, theme, output_file, options: rendered.append(prepared))
    monkeypatch.setattr(parallel, "_PREPARED_CACHE_MEMO", {})
    options = RenderOptions(POINT, DIST, "png", venice["layers"], width=2.0, height=2.5, city="Venice", country="Italy")
    for theme in ("noir", "forest"):
        assert parallel._render_worker(theme_lib.load_theme(theme), venice["key"], "x.png", options) == "x.png"

    assert loads == [venice["key"]]
    assert len(rendered) == 2 and rendered[0] is rendered[1]
    assert not rendered[0]["road_coords"].flags.writeable
    _assert_same(rendered[0], built)


def test_all_themes_worker_without_bundle_raises(venice: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(parallel, "_PREPARED_CACHE_MEMO", {})
    options = RenderOptions(POINT, DIST, "png", venice["layers"])
    with pytest.raises(RuntimeError, match="not found in worker process"):
        parallel._render_worker(theme_lib.load_theme("noir"), venice["key"], "x.png", options)


# --- cross-language fixture ---


def _load_fixture_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("make_bundle_fixture", REPO_ROOT / "scripts" / "make_bundle_fixture.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_small_fixture_is_current(tmp_path: Path) -> None:
    """test/fixtures/bundle/small.mtpb (read by the Rust tests) is what the writer writes now."""
    script = _load_fixture_script()
    out = tmp_path / "small.mtpb"
    script.write_fixture(out, dryrun=False, verbose=False)
    assert out.read_bytes() == SMALL_FIXTURE.read_bytes()
    _assert_same(bundle.read_bundle(SMALL_FIXTURE), script.fixture_prepared())
    assert SMALL_FIXTURE.stat().st_size < 200_000


# --- projected center (meta key center_xy) ---

CENTER_POINTS = (
    (45.4371908, 12.3345898),  # Venice, UTM 33N
    (-33.8688197, 151.2092955),  # southern and eastern hemisphere
    (-34.6037, -58.3816),  # southern and western hemisphere
    (40.7127753, -74.0059728),  # western hemisphere
    (35.6811673, 138.0000001),  # on a UTM zone edge (138 E)
    (51.5, 11.9999999),  # just west of a zone edge (12 E)
    (-0.0001, 179.9999),  # near the equator and the antimeridian
)


def _utm_crs(lat: float, lon: float) -> CRS:
    zone = int((lon + 180) // 6) + 1
    return CRS.from_epsg((32600 if lat >= 0 else 32700) + zone)


def _minimal(crs: CRS | str, center: tuple[float, float] | None) -> PreparedData:
    prepared: PreparedData = {
        "road_coords": np.zeros((0, 2)),
        "road_offsets": np.zeros(1, dtype=np.int64),
        "road_classes": np.zeros(0, dtype=np.uint8),
        "road_twins": np.zeros(0, dtype=bool),
        "polygons": {},
        "lines": {},
        "crs": crs,
    }
    if center is not None:
        prepared["center_xy"] = center
    return prepared


@pytest.mark.parametrize("point", CENTER_POINTS)
def test_center_round_trips_bit_for_bit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, point: tuple[float, float]) -> None:
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    crs = _utm_crs(*point)
    center = prepare.project_center(crs, *point)
    bundle.store_prepared("prepared_v5_center", _minimal(crs, center))
    loaded = bundle.load_prepared("prepared_v5_center")
    assert loaded is not None
    stored = loaded.get("center_xy")
    assert stored is not None
    assert struct.pack("<2d", *stored) == struct.pack("<2d", *center)


def test_bundle_without_center_loads_with_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An old bundle (no center_xy key) loads, and get_crop_limits projects the center itself."""
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    point = CENTER_POINTS[0]
    crs = _utm_crs(*point)
    bundle.store_prepared("prepared_v5_old", _minimal(crs, None))
    assert "center_xy" not in bundle.bundle_arrays(_minimal(crs, None))[1]
    loaded = bundle.load_prepared("prepared_v5_old")
    assert loaded is not None and loaded["center_xy"] is None
    fig = Figure(figsize=(3, 4))
    limits = poster.get_crop_limits(loaded["crs"], point, fig, 500.0, loaded.get("center_xy"))
    assert limits == poster.get_crop_limits(crs, point, fig, 500.0)


@pytest.mark.parametrize("bad", [[1.0], [1.0, 2.0, 3.0], ["a", "b"], [1.0, float("inf")], [float("nan"), 1.0], "xy", 5, [1, 2]])
def test_bad_center_metadata_is_a_miss(bad: object) -> None:
    arrays, meta = bundle.bundle_arrays(_minimal("EPSG:32633", (1.0, 2.0)))
    meta["center_xy"] = bad
    with pytest.raises(bundle_format.BundleError, match="center_xy"):
        bundle.bundle_to_prepared(arrays, meta)


@pytest.mark.parametrize("point", CENTER_POINTS)
def test_crop_limits_with_stored_center_equal_pyproj(point: tuple[float, float]) -> None:
    crs = _utm_crs(*point)
    fig = Figure(figsize=(12, 16))
    x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(point[1], point[0])
    assert prepare.project_center(crs, *point) == (x, y)
    stored = poster.get_crop_limits(crs, point, fig, 1000.0, (x, y))
    assert stored == poster.get_crop_limits(crs, point, fig, 1000.0)
    assert stored[0][0] < x < stored[0][1] and stored[1][0] < y < stored[1][1]


def test_stored_center_does_not_use_pyproj_transformer(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_a: object, **_k: object) -> None:
        raise AssertionError("Transformer used")

    monkeypatch.setattr(prepare, "Transformer", type("T", (), {"from_crs": staticmethod(refuse)}), raising=False)
    limits = poster.get_crop_limits("EPSG:32633", POINT, Figure(figsize=(1, 1)), 10.0, (100.0, 200.0))
    assert limits == ((90.0, 110.0), (190.0, 210.0))


def test_prepared_bundle_stores_the_projected_center(venice: dict[str, Any]) -> None:
    built = _build(venice)
    center = built.get("center_xy")
    assert center is not None
    assert center == prepare.project_center(built["crs"], *POINT)
    loaded = bundle.read_bundle(_bundle_file(venice))
    assert loaded.get("center_xy") == center
