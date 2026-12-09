"""
The prepared bundle file format (BUNDLE_FORMAT.md) without matplotlib: the
header, array table and metadata reader.

maptoposter.bundle writes and loads bundles as PreparedData (with matplotlib
Path objects). This module only reads and checks the header, the array
table and the metadata, and maps arrays as numpy views: a run that derives
a capture without matplotlib (render.cross_template) reads a bundle with it.
pyproj is imported only to make a CRS from the metadata (_crs_from_meta).
"""

import json
import math
import mmap
import struct
from dataclasses import dataclass
from typing import Final

import numpy as np
lazy from pyproj import CRS

from maptoposter.road_classes import ROAD_CLASSES

MAGIC: Final = b"MTPBNDL\0"
FORMAT_VERSION: Final = 1
ALIGN: Final = 64
# Header: magic, version, header size, layout fingerprint, array count,
# reserved, table offset, names offset, names length, meta offset, meta
# length, file length.
_HEADER: Final = struct.Struct("<8sIIQIIQQQQQQ")
# Table entry: name offset (in the names blob), name length, dtype code,
# ndim, reserved, dim 0, dim 1, data offset, data length.
_ENTRY: Final = struct.Struct("<QIBBHQQQQ")
HEADER_SIZE: Final = _HEADER.size
ENTRY_SIZE: Final = _ENTRY.size

# dtype code -> little-endian numpy dtype. bool is one byte, 0 or 1.
DTYPES: Final[dict[int, np.dtype[np.generic]]] = {
    1: np.dtype("<f8"),
    2: np.dtype("<i8"),
    3: np.dtype("u1"),
    4: np.dtype("?"),
}

# The fixed schema of the arrays (see BUNDLE_FORMAT.md). Its fingerprint is in
# the header, so a file written for another layout (or another road class
# order) is a miss, even with the same format version.
LAYOUT: Final = (
    "maptoposter.prepared/1;"
    "road_coords:f8[V,2];road_offsets:i8[E+1];road_classes:u1[E];road_twins:b1[E];"
    "polygons/{name}/vertices:f8[N,2];polygons/{name}/codes:u1[N];polygons/{name}/offsets:i8[P+1];"
    "lines/{name}/coords:f8[N,2];lines/{name}/offsets:i8[L+1];"
    "meta:crs,polygons,lines;"
    "road_classes=" + ",".join(ROAD_CLASSES)
)


def fnv1a64(data: bytes) -> int:
    """64-bit FNV-1a hash (the layout fingerprint; simple to match in Rust)."""
    h = 0xCBF29CE484222325
    for byte in data:
        h = ((h ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


LAYOUT_FINGERPRINT: Final = fnv1a64(LAYOUT.encode())


class BundleError(Exception):
    """A bundle file that is not valid for this reader."""


@dataclass(slots=True, frozen=True)
class ArrayEntry:
    """One row of the array table."""

    name: str
    dtype: np.dtype[np.generic]
    shape: tuple[int, ...]
    offset: int
    length: int


def read_table(buf: mmap.mmap | bytes) -> tuple[list[ArrayEntry], object]:
    """
    Validate the header, table and metadata of a bundle buffer.

    Returns (array table, parsed metadata). Raises BundleError for any
    structural problem; no array data is touched.
    """
    size = len(buf)
    if size < HEADER_SIZE:
        raise BundleError(f"truncated: {size} bytes, header needs {HEADER_SIZE}")
    (magic, version, header_size, fingerprint, count, _reserved, table_offset, names_offset, names_length,
     meta_offset, meta_length, file_length) = _HEADER.unpack_from(buf, 0)
    if magic != MAGIC:
        raise BundleError("bad magic")
    if version != FORMAT_VERSION:
        raise BundleError(f"format version {version}, expected {FORMAT_VERSION}")
    if header_size != HEADER_SIZE:
        raise BundleError(f"header size {header_size}, expected {HEADER_SIZE}")
    if fingerprint != LAYOUT_FINGERPRINT:
        raise BundleError("layout fingerprint does not match")
    if file_length != size:
        raise BundleError(f"file is {size} bytes, header says {file_length}")
    if (table_offset != HEADER_SIZE or names_offset != table_offset + ENTRY_SIZE * count
            or meta_offset != names_offset + names_length or meta_offset + meta_length > size):
        raise BundleError("header sections out of bounds")
    data_start = meta_offset + meta_length
    try:
        names_blob = bytes(buf[names_offset:meta_offset])
        meta = json.loads(bytes(buf[meta_offset:data_start]).decode())
    except (ValueError, RecursionError) as e:  # UnicodeDecodeError and JSONDecodeError are ValueErrors
        raise BundleError(f"bad metadata: {e}") from e
    # The metadata is a JSON object (BUNDLE_FORMAT.md). Deep nesting raises
    # RecursionError only where the C stack is small, so check the type too.
    if not isinstance(meta, dict):
        raise BundleError(f"bad metadata: a JSON {type(meta).__name__}, expected an object")
    entries: list[ArrayEntry] = []
    seen: set[str] = set()
    for i in range(count):
        name_off, name_len, code, ndim, _r, dim0, dim1, offset, length = _ENTRY.unpack_from(buf, table_offset + i * ENTRY_SIZE)
        if name_off + name_len > names_length:
            raise BundleError(f"array {i}: name out of bounds")
        try:
            name = names_blob[name_off:name_off + name_len].decode()
        except UnicodeDecodeError as e:
            raise BundleError(f"array {i}: bad name") from e
        if name in seen:
            raise BundleError(f"duplicate array {name!r}")
        seen.add(name)
        dtype = DTYPES.get(code)
        if dtype is None:
            raise BundleError(f"array {name!r}: unknown dtype code {code}")
        if ndim == 1 and dim1 == 0:
            shape: tuple[int, ...] = (dim0,)
        elif ndim == 2:
            shape = (dim0, dim1)
        else:
            raise BundleError(f"array {name!r}: bad shape")
        if offset % ALIGN:
            raise BundleError(f"array {name!r}: offset {offset} not aligned to {ALIGN}")
        if dim0 * max(dim1, 1) * dtype.itemsize != length:
            raise BundleError(f"array {name!r}: length {length} does not match its shape")
        if offset < data_start or offset + length > size:
            raise BundleError(f"array {name!r}: data out of bounds")
        entries.append(ArrayEntry(name, dtype, shape, offset, length))
    return entries, meta


def _array(buf: mmap.mmap | bytes, entry: ArrayEntry) -> np.ndarray:
    count = entry.length // entry.dtype.itemsize
    return np.frombuffer(buf, dtype=entry.dtype, count=count, offset=entry.offset).reshape(entry.shape)


def _layer_names(meta: dict[str, object], kind: str) -> list[tuple[str, bool]]:
    layers = meta.get(kind)
    if not isinstance(layers, list):
        raise BundleError(f"bad {kind} metadata")
    out: list[tuple[str, bool]] = []
    for layer in layers:
        match layer:
            case [str(name), bool(present)]:
                out.append((name, present))
            case _:
                raise BundleError(f"bad {kind} metadata")
    return out


def _center_from_meta(meta: dict[str, object]) -> tuple[float, float] | None:
    """The stored projected map center, or None when the key is absent (a bundle written without it)."""
    match meta.get("center_xy"):
        case None:
            return None
        case [float(x), float(y)] if math.isfinite(x) and math.isfinite(y):
            return x, y
    raise BundleError("bad center_xy metadata")


def _crs_from_meta(meta: object) -> CRS | str:
    if not isinstance(meta, dict):
        raise BundleError("bad crs metadata")
    match meta:
        case {"type": "pyproj", "srs": str(srs)}:
            # As pickle restores a CRS (CRS.__getstate__ keeps only srs): the
            # PROJ object is created on first use, not here.
            crs = CRS.__new__(CRS)
            crs.__setstate__({"srs": srs})
            return crs
        case {"type": "str", "value": str(value)}:
            return value
    raise BundleError("bad crs metadata")
