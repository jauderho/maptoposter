"""
Tests for the pure-Python shapefile reader used by --ocean
(maptoposter.fetch.shapefile) and for _fetch_ocean_gdf on top of it.

Small shapefiles are written with pyogrio (still installed as a geopandas
dependency) and the results compared with what pyogrio reads back. Offline.
"""

import struct
import zipfile
from collections.abc import Iterable
from pathlib import Path

import geopandas as gpd
import pyogrio
import pytest
import shapely
from shapely.geometry import MultiPolygon, Point, Polygon, box

from maptoposter.fetch import ocean
from maptoposter.fetch.ocean import WATER_POLYGONS_INTERNAL_SHP
from maptoposter.fetch.shapefile import ShapefileError, read_polygons_bbox

BBOX = (0.0, 0.0, 10.0, 10.0)

SQUARE_WITH_HOLES = Polygon(
    [(1, 1), (4, 1), (4, 4), (1, 4)],
    [[(1.5, 1.5), (2, 1.5), (2, 2), (1.5, 2)], [(3, 3), (3.5, 3), (3.5, 3.5), (3, 3.5)]],
)
# Two shells, one with a hole, plus an island (with its own lake) inside that hole.
MULTI_SHELL = MultiPolygon([
    Polygon([(5, 5), (9, 5), (9, 9), (5, 9)], [[(6, 6), (8, 6), (8, 8), (6, 8)]]),
    Polygon([(6.5, 6.5), (7.5, 6.5), (7.5, 7.5), (6.5, 7.5)], [[(6.8, 6.8), (7.2, 6.8), (7.2, 7.2), (6.8, 7.2)]]),
    Polygon([(1, 6), (3, 6), (3, 8), (1, 8)]),
])
OUTSIDE = Polygon([(20, 20), (25, 20), (25, 25), (20, 25)])
CROSSING_EDGE = Polygon([(8, -3), (12, -3), (12, 2), (8, 2)], [[(9, -1), (11, -1), (11, 1), (9, 1)]])
# Bbox overlaps BBOX, geometry does not (an L shape around the corner).
BBOX_ONLY = Polygon([(11, -5), (15, -5), (15, 15), (-5, 15), (-5, 11), (11, 11)])

GEOMS: list[shapely.Geometry | None] = [SQUARE_WITH_HOLES, MULTI_SHELL, None, OUTSIDE, CROSSING_EDGE, BBOX_ONLY]


def _write_shapefile_zip(tmp_path: Path, geoms: Iterable[shapely.Geometry | None]) -> Path:
    """Write `geoms` as a shapefile and zip it with the dataset's member layout."""
    shp = tmp_path / WATER_POLYGONS_INTERNAL_SHP
    shp.parent.mkdir(parents=True)
    geom_list = list(geoms)
    gdf = gpd.GeoDataFrame({"x": range(len(geom_list))}, geometry=geom_list, crs="EPSG:4326")
    pyogrio.write_dataframe(gdf, shp)
    zip_path = tmp_path / "water.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(shp.parent.iterdir()):
            zf.write(f, f"{shp.parent.name}/{f.name}")
    return zip_path


def _zip_member_bytes(tmp_path: Path, data: bytes) -> Path:
    zip_path = tmp_path / "raw.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(WATER_POLYGONS_INTERNAL_SHP, data)
    return zip_path


def _canon(geoms: Iterable[shapely.Geometry | None]) -> list[bytes]:
    """Sorted normalized WKB of every non-empty polygon part."""
    parts: list[bytes] = []
    for g in geoms:
        if g is None or g.is_empty:
            continue
        g = shapely.normalize(g)
        for p in getattr(g, "geoms", [g]):
            parts.append(shapely.to_wkb(p))
    return sorted(parts)


def _pyogrio_clipped(zip_path: Path, bbox: tuple[float, float, float, float]) -> list[shapely.Geometry]:
    gdf = pyogrio.read_dataframe(f"zip://{zip_path}!/{WATER_POLYGONS_INTERNAL_SHP}", bbox=bbox)
    return [g.intersection(box(*bbox)) for g in gdf.geometry]


def test_read_matches_pyogrio(tmp_path: Path) -> None:
    zip_path = _write_shapefile_zip(tmp_path, GEOMS)

    ours = read_polygons_bbox(zip_path, WATER_POLYGONS_INTERNAL_SHP, BBOX)

    # OUTSIDE is skipped by its record bbox; the null shape is skipped.
    assert len(ours) == 4
    assert _canon(g.intersection(box(*BBOX)) for g in ours) == _canon(_pyogrio_clipped(zip_path, BBOX))
    assert _canon(ours[:2]) == _canon([SQUARE_WITH_HOLES, MULTI_SHELL])


def test_read_whole_file_matches_pyogrio(tmp_path: Path) -> None:
    zip_path = _write_shapefile_zip(tmp_path, GEOMS)
    world = (-180.0, -90.0, 180.0, 90.0)

    ours = read_polygons_bbox(zip_path, WATER_POLYGONS_INTERNAL_SHP, world)
    theirs = pyogrio.read_dataframe(f"zip://{zip_path}!/{WATER_POLYGONS_INTERNAL_SHP}").geometry

    assert [g.geom_type for g in ours] == [g.geom_type for g in theirs if g is not None]
    assert _canon(ours) == _canon(theirs)


def test_fetch_ocean_gdf_matches_pyogrio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    zip_path = _write_shapefile_zip(tmp_path, GEOMS)
    monkeypatch.setattr(ocean, "_ensure_water_polygons_zip", lambda: zip_path)
    point, dist = (5.0, 5.0), 400_000.0
    bbox = ocean._ocean_bbox(point, dist)

    gdf = ocean._fetch_ocean_gdf(point, dist)

    assert gdf is not None
    assert gdf.crs == "EPSG:4326"
    assert not gdf.geometry.is_empty.any()
    assert _canon(gdf.geometry) == _canon(_pyogrio_clipped(zip_path, bbox))


def test_fetch_ocean_gdf_returns_none_when_nothing_intersects(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    zip_path = _write_shapefile_zip(tmp_path, GEOMS)
    monkeypatch.setattr(ocean, "_ensure_water_polygons_zip", lambda: zip_path)

    assert ocean._fetch_ocean_gdf((-50.0, -50.0), 1000.0) is None


def test_fetch_ocean_gdf_returns_none_when_clip_is_empty(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The record bbox overlaps the query, the geometry does not.
    zip_path = _write_shapefile_zip(tmp_path, [BBOX_ONLY])
    monkeypatch.setattr(ocean, "_ensure_water_polygons_zip", lambda: zip_path)

    assert ocean._fetch_ocean_gdf((5.0, 5.0), 100_000.0) is None


def test_not_a_shapefile(tmp_path: Path) -> None:
    zip_path = _zip_member_bytes(tmp_path, b"PK not a shapefile".ljust(100, b"\0"))

    with pytest.raises(ShapefileError, match="not a shapefile"):
        read_polygons_bbox(zip_path, WATER_POLYGONS_INTERNAL_SHP, BBOX)


def test_short_file_header(tmp_path: Path) -> None:
    zip_path = _zip_member_bytes(tmp_path, b"\0\0\x27\x0a")

    with pytest.raises(ShapefileError, match="truncated shapefile: file header"):
        read_polygons_bbox(zip_path, WATER_POLYGONS_INTERNAL_SHP, BBOX)


def test_unsupported_shape_type(tmp_path: Path) -> None:
    zip_path = _write_shapefile_zip(tmp_path, [Point(1, 1)])

    with pytest.raises(ShapefileError, match="unsupported shape type 1"):
        read_polygons_bbox(zip_path, WATER_POLYGONS_INTERNAL_SHP, BBOX)


def test_unsupported_record_shape_type(tmp_path: Path) -> None:
    # A polygon file whose only record claims to be a point (type 1).
    shp = zipfile.ZipFile(_write_shapefile_zip(tmp_path, [SQUARE_WITH_HOLES])).read(WATER_POLYGONS_INTERNAL_SHP)
    data = shp[:108] + struct.pack("<i", 1) + shp[112:]

    with pytest.raises(ShapefileError, match="record 1: unsupported shape type 1"):
        read_polygons_bbox(_zip_member_bytes(tmp_path, data), WATER_POLYGONS_INTERNAL_SHP, BBOX)


@pytest.mark.parametrize("cut", [1, 50])
def test_truncated_record(tmp_path: Path, cut: int) -> None:
    shp = zipfile.ZipFile(_write_shapefile_zip(tmp_path, GEOMS)).read(WATER_POLYGONS_INTERNAL_SHP)

    with pytest.raises(ShapefileError, match="truncated shapefile"):
        read_polygons_bbox(_zip_member_bytes(tmp_path, shp[:-cut]), WATER_POLYGONS_INTERNAL_SHP, BBOX)


def test_missing_records_at_record_boundary(tmp_path: Path) -> None:
    # Drop the whole last record: every record is intact, but the header length says more.
    shp = zipfile.ZipFile(_write_shapefile_zip(tmp_path, [SQUARE_WITH_HOLES, OUTSIDE])).read(WATER_POLYGONS_INTERNAL_SHP)
    first_len = struct.unpack_from(">i", shp, 104)[0] * 2
    data = shp[:100 + 8 + first_len]

    with pytest.raises(ShapefileError, match="truncated shapefile: record header"):
        read_polygons_bbox(_zip_member_bytes(tmp_path, data), WATER_POLYGONS_INTERNAL_SHP, BBOX)


def test_part_counts_do_not_match_length(tmp_path: Path) -> None:
    shp = zipfile.ZipFile(_write_shapefile_zip(tmp_path, [SQUARE_WITH_HOLES])).read(WATER_POLYGONS_INTERNAL_SHP)
    npoints = struct.unpack_from("<i", shp, 108 + 4 + 32 + 4)[0]
    data = shp[:148] + struct.pack("<i", npoints + 1) + shp[152:]

    with pytest.raises(ShapefileError, match="do not match its length"):
        read_polygons_bbox(_zip_member_bytes(tmp_path, data), WATER_POLYGONS_INTERNAL_SHP, BBOX)
