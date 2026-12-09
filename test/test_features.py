"""Raw feature layer files (maptoposter.features, features_v1): round trip, projection
identical to geopandas, invalid files, the GeoDataFrame pickles of older
versions, and fetch_layers imports. Offline."""

import io
import pickle
import struct
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import osmnx as ox
import pytest
import shapely
from shapely.geometry import (
    LineString,
    MultiLineString,
    MultiPolygon,
    Point,
    Polygon,
    box,
)
from shapely.geometry.base import BaseGeometry
from street_fixture import install_fake_download

from maptoposter import cache as pickle_cache
from maptoposter import config, features, prepare
from maptoposter import layers as layers_lib
from maptoposter.fetch import osm

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_DIR = REPO_ROOT / "test" / "fixtures" / "venice"
POINT = (45.4371908, 12.3345898)
DIST = 666.6666666666666
TAGS: dict[str, Any] = {"railway": ["rail"]}
NAME = "rail"
KEY = pickle_cache._features_key(POINT, DIST, TAGS, NAME)
LON, LAT = POINT[1], POINT[0]


def _no_sleep(_seconds: float) -> None:
    return None


@pytest.fixture
def cache_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(time, "sleep", _no_sleep)
    return tmp_path


def _mixed() -> list[BaseGeometry | None]:
    """Every geometry kind a layer can hold: polygons, lines, points, empty, missing, 3D."""
    hole = [(LON + 0.0002, LAT + 0.0002), (LON + 0.0004, LAT + 0.0002), (LON + 0.0004, LAT + 0.0004)]
    return [
        Polygon(box(LON, LAT, LON + 0.001, LAT + 0.001).exterior.coords, [hole]),
        MultiPolygon([box(LON, LAT, LON + 0.001, LAT + 0.001), box(LON + 0.002, LAT, LON + 0.003, LAT + 0.001)]),
        LineString([(LON - 0.002, LAT), (LON + 0.002, LAT + 0.001)]),
        MultiLineString([[(LON, LAT - 0.002), (LON, LAT + 0.002)], [(LON + 0.001, LAT), (LON + 0.003, LAT + 0.001)]]),
        Point(LON, LAT),
        None,
        Polygon(),
        LineString(),
        MultiPolygon(),
        MultiLineString(),
        Point(),
        Polygon([(LON, LAT, 1.0), (LON + 0.001, LAT, 2.0), (LON + 0.001, LAT + 0.001, 3.0)]),
        LineString([(LON, LAT, 5.0), (LON + 0.001, LAT + 0.002, -1.5)]),
        MultiPolygon([Polygon([(LON, LAT, 1.0), (LON + 0.001, LAT, 1.0), (LON, LAT + 0.001, 1.0)])]),
        shapely.from_wkt(f"MULTIPOLYGON ((({LON} {LAT}, {LON + 0.001} {LAT}, {LON} {LAT + 0.001}, {LON} {LAT})), EMPTY)"),
    ]


def _frame(geometries: list[BaseGeometry | None] | None = None) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(geometry=_mixed() if geometries is None else geometries, crs="epsg:4326")


def _same(got: np.ndarray, want: np.ndarray) -> bool:
    """Same geometries bit for bit (WKB, with z), and the same missing ones."""
    if len(got) != len(want):
        return False
    return bool(all((a is None and b is None) or (a is not None and b is not None and a.wkb == b.wkb) for a, b in zip(got, want)))


def _file_bytes(layer: features.FeatureLayer) -> bytes:
    f = io.BytesIO()
    features.write_features(f, layer)
    return f.getvalue()


# --- format ---


def test_round_trip_every_geometry_kind(cache_dir: Path) -> None:
    layer = features.FeatureLayer.from_frame(_frame())
    features.store_features(KEY, layer)

    loaded = features.load_features(KEY)

    assert loaded is not None
    assert loaded.crs == "epsg:4326"
    assert loaded.geometries.dtype == object
    assert _same(loaded.geometries, layer.geometries)
    assert shapely.has_z(loaded.geometries).tolist() == shapely.has_z(layer.geometries).tolist()
    assert [g is None for g in loaded.geometries] == [g is None for g in layer.geometries]
    assert [p.name for p in cache_dir.iterdir()] == [f"{KEY}.features_v1.mtpf"]


def test_round_trip_empty_layer() -> None:
    loaded = features.read_features(_file_bytes(features.FeatureLayer.empty("EPSG:4326")))
    assert loaded.crs == "EPSG:4326"
    assert loaded.geometries.shape == (0,)


def test_missing_file_is_none(cache_dir: Path) -> None:
    assert features.load_features(KEY) is None


def test_written_bytes_do_not_depend_on_platform_byte_order() -> None:
    """Little-endian header, offsets and WKB."""
    data = _file_bytes(features.FeatureLayer(np.array([Point(1.0, 2.0)], dtype=object), "epsg:4326"))
    assert data[:8] == b"MTPFEAT\0"
    assert struct.unpack_from("<I", data, 8) == (features.FORMAT_VERSION,)
    wkb = data[-21:]
    assert wkb == shapely.to_wkb(Point(1.0, 2.0), byte_order=1)
    assert wkb[0] == 1


def _mutations() -> dict[str, Callable[[bytes], bytes]]:
    header = 48

    def at(offset: int, value: bytes) -> Callable[[bytes], bytes]:
        return lambda d: d[:offset] + value + d[offset + len(value):]

    def wkb_garbage(d: bytes) -> bytes:
        n: int = struct.unpack_from("<Q", d, 16)[0]
        crs_length: int = struct.unpack_from("<Q", d, 24)[0]
        start = header + 8 * (n + 1) + crs_length
        return d[:start] + b"\xff" * (len(d) - start)

    return {
        "empty": lambda d: b"",
        "truncated header": lambda d: d[:20],
        "truncated offsets": lambda d: d[:header + 12],
        "truncated wkb": lambda d: d[:-1],
        "extra byte": lambda d: d + b"\0",
        "bad magic": at(0, b"NOTMAGIC"),
        "bad version": at(8, struct.pack("<I", 99)),
        "huge count": at(16, struct.pack("<Q", 2**62)),
        "first offset": at(header, struct.pack("<q", 1)),
        "decreasing offsets": at(header + 8, struct.pack("<q", 10**6)),
        "bad crs": lambda d: at(header + 8 * (struct.unpack_from("<Q", d, 16)[0] + 1), b"\xff")(d),
        "bad wkb": wkb_garbage,
        "pickle": lambda d: pickle.dumps(_frame()),
    }


MUTATIONS = _mutations()


@pytest.mark.parametrize("mutation", MUTATIONS)
def test_invalid_file_raises(mutation: str) -> None:
    data = MUTATIONS[mutation](_file_bytes(features.FeatureLayer.from_frame(_frame())))
    with pytest.raises(features.FeatureCacheError):
        features.read_features(data)


# --- projection and type filter: identical to geopandas ---


@pytest.mark.parametrize("crs", ["EPSG:32633", "EPSG:32632", "epsg:32661", "EPSG:3857"])
def test_to_crs_is_bit_identical_to_geopandas(crs: str) -> None:
    gdf = _frame()
    layer = features.FeatureLayer.from_frame(gdf)

    got = features.to_crs(layer.geometries, layer.crs, crs)

    assert _same(got, gdf.to_crs(crs).geometry.to_numpy())
    assert _same(layer.geometries, gdf.geometry.to_numpy()), "the input is not changed"


def test_to_crs_with_a_pyproj_crs_is_bit_identical_to_geopandas() -> None:
    """The CRS of a StreetNetwork (a pyproj CRS object), as prepare passes it."""
    crs = prepare._street_crs(np.array([LON, LON + 0.01]), np.array([LAT, LAT + 0.01]))
    gdf = _frame()
    got = features.to_crs(features.FeatureLayer.from_frame(gdf).geometries, "epsg:4326", crs)
    assert _same(got, gdf.to_crs(crs).geometry.to_numpy())


def test_to_crs_to_the_same_crs_returns_the_geometries() -> None:
    gdf = _frame()
    layer = features.FeatureLayer.from_frame(gdf)
    assert features.to_crs(layer.geometries, layer.crs, "EPSG:4326") is layer.geometries
    assert _same(gdf.to_crs("EPSG:4326").geometry.to_numpy(), layer.geometries)


@pytest.mark.parametrize(
    ("type_ids", "names"),
    [(features.POLYGON_TYPES, ["Polygon", "MultiPolygon"]), (features.LINE_TYPES, ["LineString", "MultiLineString"])],
)
def test_of_types_matches_geom_type_isin(type_ids: tuple[int, ...], names: list[str]) -> None:
    gdf = _frame()
    got = features.FeatureLayer.from_frame(gdf).of_types(type_ids)
    assert _same(got, gdf[gdf.geometry.type.isin(names)].geometry.to_numpy())


# --- fetch_features: new file, legacy pickle, invalid file ---


class _Fetcher:
    def __init__(self, result: gpd.GeoDataFrame) -> None:
        self.result = result
        self.calls = 0

    def __call__(self, point: tuple[float, float], tags: dict[str, Any], dist: float) -> gpd.GeoDataFrame:
        self.calls += 1
        return self.result


def _refuse_download(*_args: Any, **_kwargs: Any) -> gpd.GeoDataFrame:
    raise AssertionError("no download expected")


def test_legacy_pickle_is_read_and_a_feature_file_written(monkeypatch: pytest.MonkeyPatch, cache_dir: Path) -> None:
    gdf = _frame()
    pickle_cache.cache_set(KEY, gdf)
    pickle_path = Path(pickle_cache._cache_path(KEY))
    pickle_before = pickle_path.read_bytes()
    monkeypatch.setattr(ox, "features_from_point", _refuse_download)

    layer = osm.fetch_features(POINT, DIST, TAGS, NAME)

    assert layer is not None and layer.crs == "epsg:4326"
    assert _same(layer.geometries, gdf.geometry.to_numpy())
    assert pickle_path.read_bytes() == pickle_before, "the pickle stays as it was"
    assert sorted(p.name for p in cache_dir.iterdir()) == sorted([pickle_path.name, f"{KEY}.features_v1.mtpf"])

    def refuse_pickle(_key: str) -> object:
        raise AssertionError("the feature layer file must be read, not the pickle")

    monkeypatch.setattr(osm, "cache_get", refuse_pickle)
    again = osm.fetch_features(POINT, DIST, TAGS, NAME)
    assert again is not None and again.crs == layer.crs
    assert _same(again.geometries, layer.geometries)


@pytest.mark.parametrize("mutation", ["truncated wkb", "bad magic", "bad wkb", "empty"])
def test_invalid_file_falls_back_to_the_legacy_pickle(
    monkeypatch: pytest.MonkeyPatch, cache_dir: Path, capsys: pytest.CaptureFixture[str], mutation: str
) -> None:
    gdf = _frame()
    pickle_cache.cache_set(KEY, gdf)
    path = Path(pickle_cache._features_path(KEY))
    path.write_bytes(MUTATIONS[mutation](_file_bytes(features.FeatureLayer.from_frame(gdf))))
    monkeypatch.setattr(ox, "features_from_point", _refuse_download)

    layer = osm.fetch_features(POINT, DIST, TAGS, NAME)

    assert layer is not None and _same(layer.geometries, gdf.geometry.to_numpy())
    rewritten = features.load_features(KEY)
    assert rewritten is not None and _same(rewritten.geometries, layer.geometries)
    out = capsys.readouterr().out
    assert out.count("Ignoring an unreadable rail cache") == 1
    assert str(POINT[0]) not in out, "no cache key (it has the coordinates) in the log"


def test_invalid_file_without_pickle_is_a_miss(monkeypatch: pytest.MonkeyPatch, cache_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    gdf = _frame()
    Path(pickle_cache._features_path(KEY)).write_bytes(b"MTPFEAT\0 truncated")
    fetcher = _Fetcher(gdf)
    monkeypatch.setattr(ox, "features_from_point", fetcher)

    layer = osm.fetch_features(POINT, DIST, TAGS, NAME)

    assert fetcher.calls == 1
    assert layer is not None and _same(layer.geometries, gdf.geometry.to_numpy())
    rewritten = features.load_features(KEY)
    assert rewritten is not None and _same(rewritten.geometries, layer.geometries)
    assert not Path(pickle_cache._cache_path(KEY)).exists(), "a download writes no pickle"
    assert "Ignoring an unreadable rail cache" in capsys.readouterr().out


def test_failed_feature_file_write_is_a_warning(monkeypatch: pytest.MonkeyPatch, cache_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(ox, "features_from_point", _Fetcher(_frame()))

    def broken_write(_f: object, _layer: features.FeatureLayer) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(features, "write_features", broken_write)

    assert osm.fetch_features(POINT, DIST, TAGS, NAME) is not None
    assert list(cache_dir.iterdir()) == []
    assert "Cache write failed: disk full" in capsys.readouterr().out


# --- fetch_layers: what it imports, and the bundle ---


class _Proxy:
    """Stands in for a lazily imported module in fetch.osm: records each use, then delegates."""

    def __init__(self, module: Any, label: str, events: list[str]) -> None:
        self._module, self._label, self._events = module, label, events

    def __getattr__(self, name: str) -> Any:
        self._events.append(self._label)
        return getattr(self._module, name)


def _record_events(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    from concurrent import futures

    events: list[str] = []

    class RecordingExecutor(futures.ThreadPoolExecutor):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            events.append("pool")
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(osm, "gpd", _Proxy(gpd, "geopandas", events))
    monkeypatch.setattr(osm, "ox", _Proxy(ox, "osmnx", events))
    monkeypatch.setattr(osm, "ThreadPoolExecutor", RecordingExecutor)
    return events


def _layer_keys(layers: layers_lib.LayersConfig) -> list[str]:
    return [pickle_cache._features_key(POINT, DIST, layer["tags"], layer["name"]) for layer in [*layers["polygon_layers"], *layers["line_layers"]]]


@pytest.mark.parametrize("legacy", [0, 1, 6], ids=["all-files", "one-pickle", "all-pickles"])
def test_fetch_layers_uses_geopandas_only_for_pickles(monkeypatch: pytest.MonkeyPatch, cache_dir: Path, legacy: int) -> None:
    """Feature layer files only: no geopandas. A pickle to read: geopandas is imported before the pool starts."""
    layers = layers_lib.load_layers_config()
    install_fake_download(monkeypatch)
    osm.fetch_streets(POINT, DIST)
    keys = _layer_keys(layers)
    assert len(keys) == 6
    for i, key in enumerate(keys):
        if i < legacy:
            pickle_cache.cache_set(key, _frame())
        else:
            features.store_features(key, features.FeatureLayer.from_frame(_frame()))
    monkeypatch.setattr(ox, "features_from_point", _refuse_download)
    events = _record_events(monkeypatch)

    fetched = osm.fetch_layers(POINT, DIST, layers)

    assert events[:2] == (["geopandas", "pool"] if legacy else ["pool"])
    assert "osmnx" not in events
    for layer in [*fetched["polygons"].values(), *fetched["lines"].values()]:
        assert layer is not None and _same(layer.geometries, _frame().geometry.to_numpy())
    assert all(features.load_features(key) is not None for key in keys), "every pickle was also written as a file"


def test_fetch_layers_warns_once_for_an_invalid_file(
    monkeypatch: pytest.MonkeyPatch, cache_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    layers = layers_lib.load_layers_config()
    install_fake_download(monkeypatch)
    osm.fetch_streets(POINT, DIST)
    for key in _layer_keys(layers):
        features.store_features(key, features.FeatureLayer.from_frame(_frame()))
    rail_key = pickle_cache._features_key(POINT, DIST, layers["line_layers"][0]["tags"], "rail")
    Path(pickle_cache._features_path(rail_key)).write_bytes(b"garbage")
    fetcher = _Fetcher(_frame())
    monkeypatch.setattr(ox, "features_from_point", fetcher)
    events = _record_events(monkeypatch)

    fetched = osm.fetch_layers(POINT, DIST, layers)

    assert fetcher.calls == 1
    assert events[:3] == ["geopandas", "osmnx", "pool"], "a download may follow: osmnx before the pool too"
    assert fetched["lines"]["rail"] is not None
    assert capsys.readouterr().out.count("Ignoring an unreadable rail cache") == 1


def _venice_frames() -> dict[str, gpd.GeoDataFrame]:
    frames = {p.stem: gpd.read_file(p) for p in sorted(FIXTURE_DIR.glob("*.gpkg"))}
    frames["rail"] = _frame([g for g in _mixed() if g is None or g.geom_type in ("LineString", "MultiLineString")])
    frames["forest"] = _frame()
    return frames


def test_bundle_from_feature_files_is_byte_identical_to_bundle_from_pickles(monkeypatch: pytest.MonkeyPatch, cache_dir: Path) -> None:
    layers = layers_lib.load_layers_config()
    install_fake_download(monkeypatch)
    osm.fetch_streets(POINT, DIST)
    frames = _venice_frames()
    keys = dict(zip([layer["name"] for layer in [*layers["polygon_layers"], *layers["line_layers"]]], _layer_keys(layers), strict=True))
    for name, key in keys.items():
        pickle_cache.cache_set(key, frames.get(name, gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")))
    monkeypatch.setattr(ox, "features_from_point", _refuse_download)

    from_pickles = prepare.prepare_render_data(POINT, DIST, layers)
    (bundle,) = cache_dir.glob("prepared_v5_*.mtpb")
    expected = bundle.read_bytes()
    bundle.unlink()
    for key in keys.values():
        Path(pickle_cache._cache_path(key)).unlink()
    from_files = prepare.prepare_render_data(POINT, DIST, layers)

    assert bundle.read_bytes() == expected
    assert from_pickles["polygons"]["water"] and from_pickles["lines"]["rail"], "the fixture draws polygons and lines"
    assert from_files["polygons"].keys() == from_pickles["polygons"].keys()
