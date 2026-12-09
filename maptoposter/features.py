"""
Raw feature layers (water, parks, rail, ...) without geopandas: the
geometries of one fetched layer plus its CRS, the cache file that stores
them, and their projection.

The cache file (_features_path, version FEATURES_CACHE_VERSION) is flat and
little-endian. Reading it needs numpy and shapely only, so a cold prepare
from raw caches imports neither geopandas nor pandas. Nothing in the file is
ever unpickled or executed:

    header   magic b"MTPFEAT\\0", format version (u4), reserved (u4),
             geometry count n (u8), CRS length (u8), WKB length (u8),
             file length (u8)
    offsets  (n + 1) i8 into the WKB blob, from 0 to its length, not
             decreasing; an empty range is a missing geometry (None)
    CRS      UTF-8 pyproj srs of the geometries (for example "epsg:4326")
    WKB      the geometries, shapely.to_wkb (as geopandas pickles them)

A file that fails any check, or WKB that shapely cannot read, raises
FeatureCacheError; the caller treats it as a miss.
"""

import struct
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, Final, cast

import numpy as np
import shapely
from numpy.typing import NDArray
lazy from pyproj import CRS, Transformer

from maptoposter.cache import CacheError, _atomic_write, _features_path

if TYPE_CHECKING:
    from geopandas import GeoDataFrame

MAGIC: Final = b"MTPFEAT\0"
FORMAT_VERSION: Final = 1
_HEADER: Final = struct.Struct("<8sIIQQQQ")
# WKB byte order: little-endian, so the file is the same on every platform.
_WKB_LITTLE_ENDIAN: Final = 1

# shapely.get_type_id codes of the geometry types each layer kind draws (-1 is None).
POLYGON_TYPES: Final = (shapely.GeometryType.POLYGON, shapely.GeometryType.MULTIPOLYGON)
LINE_TYPES: Final = (shapely.GeometryType.LINESTRING, shapely.GeometryType.MULTILINESTRING)


class FeatureCacheError(Exception):
    """A feature layer file that is not valid for this reader."""


@dataclass(slots=True, frozen=True)
class FeatureLayer:
    """The geometries of one feature layer, in fetch order, and their CRS."""

    geometries: NDArray[np.object_]  # shapely geometries or None
    crs: str  # pyproj srs, as geopandas passes it to pyproj

    @classmethod
    def from_frame(cls, frame: GeoDataFrame) -> FeatureLayer:
        """The geometry column and CRS of a GeoDataFrame (osmnx, Postpass or a legacy pickle cache)."""
        return cls(np.asarray(frame.geometry.to_numpy(), dtype=object), frame.crs.srs)

    @classmethod
    def empty(cls, crs: str) -> FeatureLayer:
        """A layer with no geometries (an area with no features for the tags)."""
        return cls(np.empty(0, dtype=object), crs)

    def of_types(self, type_ids: tuple[int, ...]) -> NDArray[np.object_]:
        """The geometries of the given shapely types, in order (as GeoDataFrame geom_type.isin filters them)."""
        return self.geometries[np.isin(shapely.get_type_id(self.geometries), type_ids)]


def to_crs(geometries: NDArray[np.object_], src_crs: str, crs: object) -> NDArray[np.object_]:
    """
    The geometries projected from src_crs into crs: the same pyproj calls and
    coordinates as geopandas GeometryArray.to_crs (geopandas 1.x), so the
    result is identical.

    Transformer.from_crs(src, dst, always_xy=True), unless the CRSs are
    exactly the same; 2D and 3D geometries are transformed separately, each
    as one call over all their coordinates (x, y or x, y, z), and set back in
    place of the old coordinates.
    """
    target = CRS.from_user_input(crs)
    source = CRS.from_user_input(src_crs)
    if source.is_exact_same(target):
        return geometries
    transform = Transformer.from_crs(source, target, always_xy=True).transform
    has_z = shapely.has_z(geometries)
    result = np.empty_like(geometries)
    coords = shapely.get_coordinates(geometries[~has_z], include_z=False)
    new_coords = transform(coords[:, 0], coords[:, 1])
    result[~has_z] = shapely.set_coordinates(geometries[~has_z].copy(), np.array(new_coords).T)
    coords_z = shapely.get_coordinates(geometries[has_z], include_z=True)
    new_coords_z = transform(coords_z[:, 0], coords_z[:, 1], coords_z[:, 2])
    result[has_z] = shapely.set_coordinates(geometries[has_z].copy(), np.array(new_coords_z).T)
    return result


def write_features(f: BinaryIO, layer: FeatureLayer) -> None:
    """Write a feature layer to an open binary file (format: module docstring)."""
    wkb = shapely.to_wkb(layer.geometries, byte_order=_WKB_LITTLE_ENDIAN)
    blobs = [b for b in wkb.tolist() if b is not None]
    offsets = np.zeros(len(wkb) + 1, dtype="<i8")
    np.cumsum([0 if b is None else len(b) for b in wkb.tolist()], out=offsets[1:])
    crs = layer.crs.encode()
    wkb_length = int(offsets[-1])
    file_length = _HEADER.size + offsets.nbytes + len(crs) + wkb_length
    f.write(_HEADER.pack(MAGIC, FORMAT_VERSION, 0, len(wkb), len(crs), wkb_length, file_length))
    f.write(offsets.tobytes())
    f.write(crs)
    f.write(b"".join(blobs))


def read_features(data: bytes) -> FeatureLayer:
    """A feature layer from the bytes of a file; raises FeatureCacheError for an invalid one."""
    if len(data) < _HEADER.size:
        raise FeatureCacheError(f"truncated: {len(data)} bytes, header needs {_HEADER.size}")
    magic, version, _reserved, count, crs_length, wkb_length, file_length = _HEADER.unpack_from(data)
    if magic != MAGIC:
        raise FeatureCacheError("bad magic")
    if version != FORMAT_VERSION:
        raise FeatureCacheError(f"format version {version}, expected {FORMAT_VERSION}")
    offsets_end = _HEADER.size + 8 * (count + 1)
    if file_length != len(data) or offsets_end + crs_length + wkb_length != file_length:
        raise FeatureCacheError(f"file is {len(data)} bytes, header says {file_length}")
    bounds = cast(list[int], np.frombuffer(data, dtype="<i8", count=count + 1, offset=_HEADER.size).tolist())
    if bounds[0] != 0 or bounds[-1] != wkb_length or any(b < a for a, b in pairwise(bounds)):
        raise FeatureCacheError("offsets out of range")
    try:
        crs = data[offsets_end:offsets_end + crs_length].decode()
    except UnicodeDecodeError as e:
        raise FeatureCacheError("bad CRS") from e
    blob = memoryview(data)[offsets_end + crs_length:]
    wkb = np.empty(count, dtype=object)
    wkb[:] = [bytes(blob[a:b]) if b > a else None for a, b in pairwise(bounds)]
    try:
        geometries = shapely.from_wkb(wkb)
    except shapely.errors.ShapelyError as e:
        raise FeatureCacheError(f"bad WKB: {e}") from e
    return FeatureLayer(np.asarray(geometries, dtype=object), crs)


def load_features(key: str) -> FeatureLayer | None:
    """
    The feature layer file of a _features_key, or None if there is none.

    Raises:
        FeatureCacheError: the file is invalid or cannot be read.
    """
    path = Path(_features_path(key))
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError as e:
        raise FeatureCacheError(f"cannot read: {type(e).__name__}") from e
    return read_features(data)


def store_features(key: str, layer: FeatureLayer) -> None:
    """Write the feature layer file of a _features_key atomically. Raises CacheError on failure."""
    try:
        _atomic_write(Path(_features_path(key)), lambda f: write_features(f, layer))
    except (OSError, ValueError, TypeError, shapely.errors.ShapelyError) as e:
        raise CacheError(f"Cache write failed: {e}") from e
