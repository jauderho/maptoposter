"""
Minimal ESRI shapefile (.shp) polygon reader for --ocean: numpy + shapely
only, no GDAL. Reads a .shp member straight out of a zip and returns the
polygons whose record bounding box intersects a query bbox.

Format reference: ESRI Shapefile Technical Description (July 1998). Only
polygon (5) and null (0) shapes are supported; the .dbf attributes and the
.shx index are not read.

Build path only: a warm run (cached prepared bundle) does not import this
module.
"""

import struct
import zipfile
from itertools import pairwise
from pathlib import Path
from typing import IO

import numpy as np
import numpy.typing as npt
import shapely

FILE_CODE = 9994
SHAPE_NULL = 0
SHAPE_POLYGON = 5

_FILE_HEADER = struct.Struct(">7i")  # file code, 5 unused, file length (16-bit words)
_FILE_HEADER_SIZE = 100
_SHAPE_TYPE = struct.Struct("<i")
_RECORD_HEADER = struct.Struct(">2i")  # record number, content length (16-bit words)
_RECORD_BBOX = struct.Struct("<4d")  # after the shape type: xmin, ymin, xmax, ymax
_POLYGON_MIN_LENGTH = 4 + 32 + 8  # shape type, bbox, part and point counts

type Ring = npt.NDArray[np.float64]
type Bbox = tuple[float, float, float, float]


class ShapefileError(ValueError):
    """The .shp data is not a valid polygon shapefile."""


def _read_exact(f: IO[bytes], size: int, what: str) -> bytes:
    """Read exactly `size` bytes, or raise ShapefileError (truncated file)."""
    data = f.read(size)
    if len(data) != size:
        raise ShapefileError(f"truncated shapefile: {what} needs {size} bytes, got {len(data)}")
    return data


def _is_counter_clockwise(ring: Ring) -> bool:
    """True if the closed ring winds counter-clockwise (positive shoelace area)."""
    x, y = ring[:, 0], ring[:, 1]
    return float(np.dot(x[:-1], y[1:]) - np.dot(x[1:], y[:-1])) > 0


def _rings_to_geometry(rings: list[Ring]) -> shapely.Polygon | shapely.MultiPolygon:
    """
    Build one geometry from a record's rings. Shapefile convention: clockwise
    rings are shells, counter-clockwise rings are holes. Each hole goes to the
    smallest shell that contains its first vertex (correct for an island with a
    lake inside a lake). A hole that no shell contains is kept as a shell
    (a file with the wrong winding). One shell gives a Polygon, more give a
    MultiPolygon, as GDAL does.
    """
    shells: list[Ring] = []
    holes: list[Ring] = []
    for ring in rings:
        (holes if _is_counter_clockwise(ring) else shells).append(ring)
    if len(shells) == 1:
        return shapely.Polygon(shells[0], holes)

    shell_polys = [shapely.Polygon(s) for s in shells]
    owned: list[list[Ring]] = [[] for _ in shells]
    for hole in holes:
        x, y = float(hole[0, 0]), float(hole[0, 1])
        containing = [i for i, sp in enumerate(shell_polys) if shapely.intersects_xy(sp, x, y)]
        if containing:
            owned[min(containing, key=lambda i: shell_polys[i].area)].append(hole)
        else:
            shells.append(hole)
            owned.append([])

    polys = [shapely.Polygon(s, hs) for s, hs in zip(shells, owned, strict=True)]
    return polys[0] if len(polys) == 1 else shapely.MultiPolygon(polys)


def _parse_polygon(body: bytes, record: int) -> shapely.Polygon | shapely.MultiPolygon:
    """Parse a polygon record body (after its bbox) into a geometry."""
    nparts, npoints = struct.unpack_from("<2i", body)
    if nparts < 1 or npoints < 1 or len(body) != 8 + 4 * nparts + 16 * npoints:
        raise ShapefileError(f"record {record}: {nparts} parts / {npoints} points do not match its length")
    starts = np.frombuffer(body, "<i4", nparts, 8)
    points: Ring = np.frombuffer(body, "<f8", 2 * npoints, 8 + 4 * nparts).reshape(npoints, 2)
    bounds: list[int] = [*starts.tolist(), npoints]
    if bounds[0] != 0 or any(b >= e for b, e in pairwise(bounds)):
        raise ShapefileError(f"record {record}: invalid part offsets {bounds[:-1]}")
    return _rings_to_geometry([points[b:e] for b, e in pairwise(bounds)])


def read_polygons_bbox(zip_path: Path, member: str, bbox: Bbox) -> list[shapely.Polygon | shapely.MultiPolygon]:
    """
    Return one geometry per polygon record of `member` (a .shp inside the zip
    at `zip_path`) whose record bbox intersects `bbox` (minx, miny, maxx, maxy).
    Null shapes are skipped. The member is streamed, never extracted.

    Raises ShapefileError for a file that is not a shapefile, an unsupported
    shape type, or a truncated or malformed record.
    """
    minx, miny, maxx, maxy = bbox
    out: list[shapely.Polygon | shapely.MultiPolygon] = []
    with zipfile.ZipFile(zip_path) as zf, zf.open(member) as f:
        header = _read_exact(f, _FILE_HEADER_SIZE, "file header")
        file_code, *_, file_words = _FILE_HEADER.unpack_from(header)
        if file_code != FILE_CODE:
            raise ShapefileError(f"'{member}' is not a shapefile (file code {file_code}, expected {FILE_CODE})")
        (file_shape,) = _SHAPE_TYPE.unpack_from(header, 32)
        if file_shape not in (SHAPE_NULL, SHAPE_POLYGON):
            raise ShapefileError(f"'{member}': unsupported shape type {file_shape} (only polygon shapefiles are read)")

        offset = _FILE_HEADER_SIZE
        end = file_words * 2
        while offset < end:
            record, words = _RECORD_HEADER.unpack(_read_exact(f, 8, "record header"))
            length = words * 2
            if length < _SHAPE_TYPE.size:
                raise ShapefileError(f"record {record}: invalid content length {length}")
            content = _read_exact(f, length, f"record {record}")
            offset += 8 + length
            (shape,) = _SHAPE_TYPE.unpack_from(content)
            if shape == SHAPE_NULL:
                continue
            if shape != SHAPE_POLYGON:
                raise ShapefileError(f"record {record}: unsupported shape type {shape} (only polygon and null are read)")
            if length < _POLYGON_MIN_LENGTH:
                raise ShapefileError(f"record {record}: polygon record too short ({length} bytes)")
            bx0, by0, bx1, by1 = _RECORD_BBOX.unpack_from(content, _SHAPE_TYPE.size)
            if bx0 > maxx or bx1 < minx or by0 > maxy or by1 < miny:
                continue
            out.append(_parse_polygon(content[_SHAPE_TYPE.size + _RECORD_BBOX.size:], record))

        if offset != end:
            raise ShapefileError(f"'{member}': records end at byte {offset}, header says {end}")
        if f.read(1):
            raise ShapefileError(f"'{member}': data after the length given in the header")
    return out
