"""
Prepared render bundle file (prepared_v5): write and read PreparedData as a
flat, little-endian, versioned file of 64-byte aligned arrays (BUNDLE_FORMAT.md).

The reader maps the file once (mmap, read-only) and builds every array with
np.frombuffer, so the arrays are read-only views of the mapping and
--all-themes workers share the pages. Polygon paths and line segments are
stored as flat arrays plus offsets. On load, line segments become Nx2 views
and each polygon layer stays flat (PolygonLayer) until a renderer asks for
its matplotlib Paths, so neither writing nor reading a bundle imports
matplotlib. The CRS and the layer order are small JSON metadata. Nothing in the file is ever unpickled or executed.

A file that fails any check (truncated, wrong magic, version or layout,
bounds, alignment, dtype) is a cache miss: load_prepared logs a warning and
returns None, and the caller rebuilds and overwrites it.
"""

import json
import logging
import math
import mmap
import struct
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, Final, cast

import numpy as np
from pyproj import CRS
lazy import matplotlib as mpl
lazy from matplotlib.path import Path as MplPath

from maptoposter.cache import CacheError, _atomic_write, _cache_kind, _prepared_path
from maptoposter.road_classes import ROAD_CLASSES

if TYPE_CHECKING:
    from maptoposter.prepare import PreparedData

logger = logging.getLogger(__name__)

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
_DTYPE_CODES: Final = {dt: code for code, dt in DTYPES.items()}

# matplotlib.path.Path codes (Path.code_type is uint8), so polygon codes are
# built without importing matplotlib.
MOVETO: Final = 1
LINETO: Final = 2
CLOSEPOLY: Final = 79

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


def _align(n: int) -> int:
    return -(-n // ALIGN) * ALIGN


def _crs_meta(crs: object) -> dict[str, str]:
    if isinstance(crs, CRS):
        return {"type": "pyproj", "srs": crs.srs}
    if isinstance(crs, str):
        return {"type": "str", "value": crs}
    raise BundleError(f"cannot store a CRS of type {type(crs).__name__}")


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


class PolygonLayer:
    """
    One polygon layer as the bundle stores it: path i is
    vertices[offsets[i]:offsets[i + 1]] with the same slice of codes.

    paths() builds the matplotlib Path list on first use and keeps it, so
    only a renderer imports matplotlib.
    """

    __slots__ = ("_built", "codes", "offsets", "vertices")

    def __init__(self, vertices: np.ndarray, codes: np.ndarray, offsets: np.ndarray) -> None:
        self.vertices = vertices  # (N, 2) float64
        self.codes = codes  # (N,) uint8
        self.offsets = offsets  # (P + 1,) int64, starts at 0
        self._built: list[MplPath] | None = None

    @classmethod
    def from_paths(cls, paths: list[MplPath]) -> PolygonLayer:
        """The layer of a Path list (a Path without codes gets MOVETO then LINETOs)."""
        if not paths:
            return cls(np.zeros((0, 2)), np.zeros(0, np.uint8), np.zeros(1, np.int64))
        return cls(*_path_arrays(paths))

    def __len__(self) -> int:
        """The number of paths."""
        return len(self.offsets) - 1

    def paths(self) -> list[MplPath]:
        """The Path objects of the layer (built once, see _paths)."""
        if self._built is None:
            self._built = _paths(self.vertices, self.codes, self.offsets.tolist())
        return self._built


def _path_arrays(paths: list[MplPath]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(vertices (N, 2) f8, codes (N,) u1, offsets (P + 1,) i8) of a Path list."""
    path_vertices = [np.asarray(p.vertices, dtype=np.float64).reshape(-1, 2) for p in paths]
    offsets = np.zeros(len(paths) + 1, dtype=np.int64)
    np.cumsum([len(v) for v in path_vertices], out=offsets[1:])
    vertices = np.concatenate(path_vertices)
    codes = np.concatenate([
        np.asarray(p.codes, dtype=np.uint8) if p.codes is not None else _default_codes(len(v)) for p, v in zip(paths, path_vertices)
    ])
    return vertices, codes, offsets


def _default_codes(n: int) -> np.ndarray:
    """Codes of a Path without codes (MOVETO then LINETOs), as make_compound_path gives them."""
    codes = np.full(n, LINETO, dtype=np.uint8)
    codes[:1] = MOVETO
    return codes


def _line_arrays(segments: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """(coords (N, 2) f8, offsets (L + 1,) i8) of a list of Nx2 arrays."""
    offsets = np.zeros(len(segments) + 1, dtype=np.int64)
    np.cumsum([len(s) for s in segments], out=offsets[1:])
    coords = np.concatenate([np.asarray(s, dtype=np.float64).reshape(-1, 2) for s in segments])
    return coords, offsets


def bundle_arrays(prepared: PreparedData) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """The named arrays (in file order) and the JSON metadata of a bundle."""
    arrays: dict[str, np.ndarray] = {
        "road_coords": prepared["road_coords"],
        "road_offsets": prepared["road_offsets"],
        "road_classes": prepared["road_classes"],
        "road_twins": prepared["road_twins"],
    }
    polygon_layers: list[list[object]] = []
    for name, layer in prepared["polygons"].items():
        polygon_layers.append([name, layer is not None])
        if layer is not None:
            arrays |= {
                f"polygons/{name}/vertices": layer.vertices,
                f"polygons/{name}/codes": layer.codes,
                f"polygons/{name}/offsets": layer.offsets,
            }
    line_layers: list[list[object]] = []
    for name, segments in prepared["lines"].items():
        line_layers.append([name, segments is not None])
        if segments is not None:
            v, o = _line_arrays(segments) if segments else (np.zeros((0, 2)), np.zeros(1, np.int64))
            arrays |= {f"lines/{name}/coords": v, f"lines/{name}/offsets": o}
    meta: dict[str, object] = {"crs": _crs_meta(prepared["crs"]), "polygons": polygon_layers, "lines": line_layers}
    center = prepared.get("center_xy")
    if center is not None:
        meta["center_xy"] = [float(center[0]), float(center[1])]
    return arrays, meta


def write_bundle(f: BinaryIO, arrays: dict[str, np.ndarray], meta: dict[str, object]) -> None:
    """Write named arrays and metadata to an open binary file (BUNDLE_FORMAT.md)."""
    names = [n.encode() for n in arrays]
    names_blob = b"".join(names)
    meta_blob = json.dumps(meta, separators=(",", ":"), ensure_ascii=False).encode()
    table_offset = HEADER_SIZE
    names_offset = table_offset + ENTRY_SIZE * len(arrays)
    meta_offset = names_offset + len(names_blob)
    data: list[tuple[int, np.ndarray]] = []
    entries: list[bytes] = []
    pos = _align(meta_offset + len(meta_blob))
    name_pos = 0
    for raw_name, arr in zip(names, arrays.values()):
        dtype = np.dtype(arr.dtype).newbyteorder("<") if arr.dtype.itemsize > 1 else arr.dtype
        code = _DTYPE_CODES.get(dtype)
        if code is None or arr.ndim not in (1, 2):
            raise BundleError(f"cannot store array {raw_name.decode()!r} ({arr.dtype}, ndim {arr.ndim})")
        out = np.ascontiguousarray(arr, dtype=dtype)
        dims = (*out.shape, 0) if out.ndim == 1 else out.shape
        entries.append(_ENTRY.pack(name_pos, len(raw_name), code, out.ndim, 0, dims[0], dims[1], pos, out.nbytes))
        data.append((pos, out))
        name_pos += len(raw_name)
        pos = _align(pos + out.nbytes)
    file_length = data[-1][0] + data[-1][1].nbytes if data else _align(meta_offset + len(meta_blob))
    f.write(_HEADER.pack(
        MAGIC, FORMAT_VERSION, HEADER_SIZE, LAYOUT_FINGERPRINT, len(arrays), 0, table_offset,
        names_offset, len(names_blob), meta_offset, len(meta_blob), file_length,
    ))
    f.write(b"".join(entries))
    f.write(names_blob)
    f.write(meta_blob)
    written = meta_offset + len(meta_blob)
    for offset, out in data:
        f.write(b"\0" * (offset - written))
        f.write(out.data)
        written = offset + out.nbytes
    f.write(b"\0" * (file_length - written))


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


def _offsets(arr: np.ndarray, n_items: int, what: str) -> np.ndarray:
    """Offsets, checked: (n + 1,) i8, from 0 to n_items, not decreasing."""
    if arr.dtype != np.int64 or arr.ndim != 1 or len(arr) < 1:
        raise BundleError(f"{what}: bad offsets")
    if arr[0] != 0 or arr[-1] != n_items or np.any(arr[1:] < arr[:-1]):
        raise BundleError(f"{what}: offsets out of range")
    return arr


def _need(arrays: dict[str, np.ndarray], name: str, dtype: str, ndim: int) -> np.ndarray:
    arr = arrays.get(name)
    if arr is None:
        raise BundleError(f"missing array {name!r}")
    if arr.dtype != np.dtype(dtype) or arr.ndim != ndim or (ndim == 2 and arr.shape[1] != 2):
        raise BundleError(f"array {name!r}: {arr.dtype} {arr.shape}, expected {dtype} ndim {ndim}")
    return arr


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


def _paths(vertices: np.ndarray, codes: np.ndarray, bounds: list[int]) -> list[MplPath]:
    """
    Path objects over slices of the flat arrays, with the attributes the
    Path constructor sets (Path(vertices, codes)). Built as unpickling builds
    them (no constructor checks): about 4x faster for thousands of paths.
    """
    threshold = mpl.rcParams["path.simplify_threshold"]
    simplify = threshold > 0 and bool(mpl.rcParams["path.simplify"])
    starts, ends = bounds[:-1], bounds[1:]
    # Path._update_values: simplify paths of >= 128 vertices with only MOVETO/LINETO codes.
    curves = np.zeros(len(codes) + 1, dtype=np.int64)
    if simplify:
        np.cumsum(codes > LINETO, out=curves[1:])
    paths: list[MplPath] = []
    new = MplPath.__new__
    for a, b in zip(starts, ends):
        path = new(MplPath)
        path.__dict__.update(
            _vertices=vertices[a:b],
            _codes=codes[a:b],
            _interpolation_steps=1,
            _simplify_threshold=threshold,
            _should_simplify=simplify and b - a >= 128 and curves[b] == curves[a],
            _readonly=False,
        )
        paths.append(path)
    return paths


def bundle_to_prepared(arrays: dict[str, np.ndarray], meta: object) -> PreparedData:
    """Rebuild PreparedData from the arrays and metadata of a bundle; checks the schema."""
    if not isinstance(meta, dict):
        raise BundleError("bad metadata")
    coords = _need(arrays, "road_coords", "<f8", 2)
    offsets = _need(arrays, "road_offsets", "<i8", 1)
    classes = _need(arrays, "road_classes", "u1", 1)
    twins = _need(arrays, "road_twins", "?", 1)
    n_edges = len(offsets) - 1
    if len(classes) != n_edges or len(twins) != n_edges:
        raise BundleError("road arrays differ in length")
    if n_edges < 0 or offsets[0] != 0 or offsets[-1] != len(coords) or np.any(offsets[1:] < offsets[:-1]):
        raise BundleError("road_offsets out of range")
    if len(classes) and int(classes.max()) >= len(ROAD_CLASSES):
        raise BundleError("road class code out of range")
    if len(twins) and int(twins.view(np.uint8).max()) > 1:
        raise BundleError("road_twins not 0 or 1")

    polygons: dict[str, PolygonLayer | None] = {}
    for name, present in _layer_names(meta, "polygons"):
        if not present:
            polygons[name] = None
            continue
        vertices = _need(arrays, f"polygons/{name}/vertices", "<f8", 2)
        codes = _need(arrays, f"polygons/{name}/codes", "u1", 1)
        if len(codes) != len(vertices):
            raise BundleError(f"polygons/{name}: codes and vertices differ in length")
        layer_offsets = _offsets(_need(arrays, f"polygons/{name}/offsets", "<i8", 1), len(vertices), f"polygons/{name}")
        polygons[name] = PolygonLayer(vertices, codes, layer_offsets)
    lines: dict[str, list[np.ndarray] | None] = {}
    for name, present in _layer_names(meta, "lines"):
        if not present:
            lines[name] = None
            continue
        line_coords = _need(arrays, f"lines/{name}/coords", "<f8", 2)
        bounds = cast(list[int], _offsets(_need(arrays, f"lines/{name}/offsets", "<i8", 1), len(line_coords), f"lines/{name}").tolist())
        lines[name] = [line_coords[a:b] for a, b in pairwise(bounds)]

    return {
        "road_coords": coords,
        "road_offsets": offsets,
        "road_classes": classes,
        "road_twins": twins,
        "polygons": polygons,
        "lines": lines,
        "crs": _crs_from_meta(meta.get("crs")),
        "center_xy": _center_from_meta(meta),
    }


def read_bundle(path: Path) -> PreparedData:
    """Map a bundle file and rebuild PreparedData; arrays are read-only views of the mapping."""
    with path.open("rb") as f:
        size = path.stat().st_size
        if size < HEADER_SIZE:
            raise BundleError(f"truncated: {size} bytes, header needs {HEADER_SIZE}")
        buf = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    arrays: dict[str, np.ndarray] = {}
    try:
        entries, meta = read_table(buf)
        arrays = {e.name: _array(buf, e) for e in entries}
        prepared = bundle_to_prepared(arrays, meta)
    except BaseException as error:
        # Unmap now: Windows cannot replace a mapped file when the caller
        # rebuilds it. The traceback's frames hold views of buf; drop them.
        error.__traceback__ = None
        arrays = {}
        buf.close()
        raise
    return prepared


def load_prepared(key: str) -> PreparedData | None:
    """
    The prepared bundle of a cache key, or None on a miss.

    A missing file is a miss. An invalid file is a miss with a warning (the
    caller rebuilds and overwrites it); it is never unpickled or executed.
    """
    path = Path(_prepared_path(key))
    if not path.exists():
        logger.debug("cache miss: %s", _cache_kind(key))
        return None
    try:
        prepared = read_bundle(path)
    except (BundleError, OSError, ValueError, struct.error) as e:
        logger.warning("⚠ Prepared bundle cache unreadable (%s); rebuilding it.", e)
        return None
    logger.debug("cache hit: %s", _cache_kind(key))
    return prepared


def store_prepared(key: str, prepared: PreparedData) -> None:
    """Write the prepared bundle of a cache key atomically. Raises CacheError on failure."""
    try:
        arrays, meta = bundle_arrays(prepared)
        _atomic_write(Path(_prepared_path(key)), lambda f: write_bundle(f, arrays, meta))
    except (BundleError, OSError, ValueError, TypeError) as e:
        raise CacheError(f"Cache write failed: {e}") from e
