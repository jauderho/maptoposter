"""
The poster display list (scene) format: records, writer and reader.

The format is described in FORMAT.md (same directory). This module is the
reference writer and reader; export_scene.py writes scenes, replay_check.py
and the tests read them back.

All coordinates are pixels of the final (cropped) canvas: origin at the top
left, y down. Colors are straight (not premultiplied) RGBA.
"""

import struct
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Literal

import numpy as np
from numpy.typing import NDArray

MAGIC = b"MTPSCENE"
VERSION = 1

# Record type tags.
TAG_PATH = 1
TAG_IMAGE = 2
TAG_FADE = 3
TAG_TEXT = 4
TAG_NAMES = {TAG_PATH: "path", TAG_IMAGE: "image", TAG_FADE: "fade", TAG_TEXT: "text"}

# PATH sources: the renderer call the path came from.
SOURCE_DRAW_PATH = 0
SOURCE_PATH_COLLECTION = 1
SOURCE_MARKERS = 2
SOURCE_NAMES = {SOURCE_DRAW_PATH: "draw_path", SOURCE_PATH_COLLECTION: "draw_path_collection", SOURCE_MARKERS: "draw_markers"}

# PATH flags.
PATH_FILL = 1 << 0
PATH_STROKE = 1 << 1
PATH_ANTIALIASED = 1 << 2
PATH_CLIP_RECT = 1 << 3
PATH_CLIP_PATH = 1 << 4
PATH_SIMPLIFIED = 1 << 5

# Cap and join styles (matplotlib names, in enum order).
type CapStyle = Literal["butt", "round", "projecting"]
type JoinStyle = Literal["miter", "round", "bevel"]
CAPS: tuple[CapStyle, ...] = ("butt", "round", "projecting")
JOINS: tuple[JoinStyle, ...] = ("miter", "round", "bevel")

# Path codes: the matplotlib values.
MOVETO = 1
LINETO = 2
CURVE3 = 3
CURVE4 = 4
CLOSEPOLY = 79

type Rect = tuple[float, float, float, float]

_HEADER = struct.Struct("<8sHHIIfII")
_RECORD = struct.Struct("<BBHI")


@dataclass(slots=True)
class PathRecord:
    """One filled and/or stroked path, as Agg rasterizes it (after transform, NaN removal, clip, snap, simplify)."""

    vertices: NDArray[np.float64]  # (N, 2)
    codes: NDArray[np.uint8]  # (N,)
    fill: tuple[float, float, float, float] | None
    stroke: tuple[float, float, float, float] | None
    stroke_width: float  # Pixels.
    cap: int
    join: int
    antialiased: bool
    dash_offset: float = 0.0  # Pixels.
    dashes: tuple[float, ...] = ()  # Pixels, on/off lengths.
    clip_rect: Rect | None = None  # (x0, y0, x1, y1), y down.
    clip_path: tuple[NDArray[np.float64], NDArray[np.uint8]] | None = None
    simplified: bool = False
    source: int = SOURCE_DRAW_PATH
    source_vertices: int = 0  # Vertex count before the cleanup.
    layer: int = 0


@dataclass(slots=True)
class ImageRecord:
    """An RGBA image blended with Agg's draw_image at an integer position (top-left, y down)."""

    x: int
    y: int
    rgba: NDArray[np.uint8]  # (H, W, 4), top row first, straight alpha.
    alpha: float
    clip_rect: Rect | None = None
    layer: int = 0


@dataclass(slots=True)
class FadeRecord:
    """
    A gradient fade blended directly into the buffer (maptoposter's _FadeImage fast path).

    Region [x0, x1) x [y0, y1). Each pixel row of the region has one source
    color (rows[i] for pixel row y0 + i), except the edge columns, which take
    their own source pixels (left/right blocks). Blend: see FORMAT.md.
    """

    x0: int
    y0: int
    x1: int
    y1: int
    rows: NDArray[np.uint8]  # (y1 - y0, 4)
    left_x: int
    left: NDArray[np.uint8]  # (y1 - y0, left width, 4)
    right_x: int
    right: NDArray[np.uint8]  # (y1 - y0, right width, 4)
    clip_rect: Rect | None = None
    layer: int = 0


@dataclass(slots=True)
class Glyph:
    """One glyph bitmap (FreeType coverage, 0-255) at an integer top-left position, y down."""

    x: int
    y: int
    mask: NDArray[np.uint8]  # (H, W)


@dataclass(slots=True)
class TextRecord:
    """One draw_text call: the string and font, and the glyph bitmaps Agg blended for it."""

    text: str
    font_path: str
    size_pt: float
    size_px: float
    x: float  # draw_text anchor (left of the text, baseline), y down.
    y: float
    angle: float
    color: tuple[float, float, float, float]
    antialiased: bool
    glyphs: list[Glyph] = field(default_factory=list)
    clip_rect: Rect | None = None
    layer: int = 0


type Record = PathRecord | ImageRecord | FadeRecord | TextRecord


@dataclass(slots=True)
class Scene:
    """A canvas and its records in draw order."""

    width: int
    height: int
    dpi: float
    layers: list[str]
    records: list[Record]


def _coord_dtype(coord_bytes: int) -> np.dtype[np.float32] | np.dtype[np.float64]:
    if coord_bytes == 4:
        return np.dtype("<f4")
    if coord_bytes == 8:
        return np.dtype("<f8")
    raise ValueError(f"coordinate size must be 4 or 8 bytes, not {coord_bytes}")


class _Writer:
    """Little-endian payload builder."""

    def __init__(self, coord_bytes: int) -> None:
        self.parts: list[bytes] = []
        self.coord = _coord_dtype(coord_bytes)
        self.coord_fmt = "<d" if coord_bytes == 8 else "<f"

    def pack(self, fmt: str, *values: object) -> None:
        self.parts.append(struct.pack("<" + fmt, *values))

    def coords(self, *values: float) -> None:
        self.parts.append(np.asarray(values, dtype=self.coord).tobytes())

    def rect(self, rect: Rect | None) -> None:
        self.coords(*(rect or (0.0, 0.0, 0.0, 0.0)))

    def string(self, text: str) -> None:
        data = text.encode("utf-8")
        self.pack("I", len(data))
        self.parts.append(data)

    def path(self, vertices: NDArray[np.float64], codes: NDArray[np.uint8]) -> None:
        self.pack("I", len(codes))
        self.parts.append(np.ascontiguousarray(vertices, dtype=self.coord).tobytes())
        self.parts.append(np.ascontiguousarray(codes, dtype=np.uint8).tobytes())

    def raw(self, array: NDArray[np.uint8]) -> None:
        self.parts.append(np.ascontiguousarray(array, dtype=np.uint8).tobytes())

    def payload(self) -> bytes:
        return b"".join(self.parts)


def _encode(record: Record, coord_bytes: int) -> tuple[int, int, bytes]:
    """(tag, sub byte, payload) of a record."""
    w = _Writer(coord_bytes)
    match record:
        case PathRecord():
            flags = (
                (PATH_FILL if record.fill is not None else 0)
                | (PATH_STROKE if record.stroke is not None else 0)
                | (PATH_ANTIALIASED if record.antialiased else 0)
                | (PATH_CLIP_RECT if record.clip_rect is not None else 0)
                | (PATH_CLIP_PATH if record.clip_path is not None else 0)
                | (PATH_SIMPLIFIED if record.simplified else 0)
            )
            w.pack("BBBB", flags, record.cap, record.join, 0)
            w.pack("I", record.source_vertices)
            w.pack("4d", *(record.fill or (0.0, 0.0, 0.0, 0.0)))
            w.pack("4d", *(record.stroke or (0.0, 0.0, 0.0, 0.0)))
            w.pack("d", record.stroke_width)
            w.rect(record.clip_rect)
            w.pack("dI", record.dash_offset, len(record.dashes))
            w.pack(f"{len(record.dashes)}d", *record.dashes)
            w.path(record.vertices, record.codes)
            if record.clip_path is not None:
                w.path(*record.clip_path)
            return TAG_PATH, record.source, w.payload()
        case ImageRecord():
            height, width = record.rgba.shape[:2]
            w.pack("BBBB", 1 if record.clip_rect is not None else 0, 0, 0, 0)
            w.pack("iiIId", record.x, record.y, width, height, record.alpha)
            w.rect(record.clip_rect)
            w.raw(record.rgba)
            return TAG_IMAGE, 0, w.payload()
        case FadeRecord():
            w.pack("BBBB", 1 if record.clip_rect is not None else 0, 0, 0, 0)
            w.pack("iiii", record.x0, record.y0, record.x1, record.y1)
            w.rect(record.clip_rect)
            w.raw(record.rows)
            for edge_x, edge in ((record.left_x, record.left), (record.right_x, record.right)):
                w.pack("iI", edge_x, edge.shape[1])
                w.raw(edge)
            return TAG_FADE, 0, w.payload()
        case TextRecord():
            w.pack("BBBB", (1 if record.clip_rect is not None else 0) | (2 if record.antialiased else 0), 0, 0, 0)
            w.pack("ddd", record.size_pt, record.size_px, record.angle)
            w.coords(record.x, record.y)
            w.pack("4d", *record.color)
            w.rect(record.clip_rect)
            w.string(record.text)
            w.string(record.font_path)
            w.pack("I", len(record.glyphs))
            for glyph in record.glyphs:
                gh, gw = glyph.mask.shape
                w.pack("iiII", glyph.x, glyph.y, gw, gh)
                w.raw(glyph.mask)
            return TAG_TEXT, 0, w.payload()


def write_scene(scene: Scene, out: BinaryIO, coord_bytes: int = 4) -> None:
    """Write the scene (FORMAT.md). coord_bytes: 4 (float32, the default) or 8 (float64) coordinates."""
    _coord_dtype(coord_bytes)
    out.write(_HEADER.pack(MAGIC, VERSION, coord_bytes, scene.width, scene.height, scene.dpi, len(scene.layers), len(scene.records)))
    for name in scene.layers:
        data = name.encode("utf-8")
        out.write(struct.pack("<I", len(data)) + data)
    for record in scene.records:
        tag, sub, payload = _encode(record, coord_bytes)
        out.write(_RECORD.pack(tag, sub, record.layer, len(payload)))
        out.write(payload)


class _Reader:
    """Little-endian payload reader."""

    def __init__(self, data: bytes | memoryview, coord_bytes: int) -> None:
        self.data = memoryview(data)
        self.pos = 0
        self.coord = _coord_dtype(coord_bytes)

    def unpack(self, fmt: str) -> tuple[int | float, ...]:
        s = struct.Struct("<" + fmt)
        values: tuple[int | float, ...] = s.unpack_from(self.data, self.pos)
        self.pos += s.size
        return values

    def ints(self, fmt: str) -> list[int]:
        return [int(v) for v in self.unpack(fmt)]

    def floats(self, fmt: str) -> list[float]:
        return [float(v) for v in self.unpack(fmt)]

    def coords(self, count: int) -> NDArray[np.float64]:
        size = count * self.coord.itemsize
        values = np.frombuffer(self.data[self.pos:self.pos + size], dtype=self.coord).astype(np.float64)
        self.pos += size
        return values

    def rect(self, present: bool) -> Rect | None:
        x0, y0, x1, y1 = self.coords(4).tolist()
        return (x0, y0, x1, y1) if present else None

    def raw(self, shape: tuple[int, ...]) -> NDArray[np.uint8]:
        size = int(np.prod(shape))
        values = np.frombuffer(self.data[self.pos:self.pos + size], dtype=np.uint8).reshape(shape).copy()
        self.pos += size
        return values

    def string(self) -> str:
        (size,) = self.ints("I")
        text = bytes(self.data[self.pos:self.pos + size]).decode("utf-8")
        self.pos += size
        return text

    def path(self) -> tuple[NDArray[np.float64], NDArray[np.uint8]]:
        (count,) = self.ints("I")
        vertices = self.coords(2 * count).reshape(count, 2)
        codes = self.raw((count,))
        return vertices, codes


def _rgba(values: list[float]) -> tuple[float, float, float, float]:
    r, g, b, a = values
    return (r, g, b, a)


def _decode(tag: int, sub: int, layer: int, payload: memoryview, coord_bytes: int) -> Record:
    r = _Reader(payload, coord_bytes)
    match tag:
        case 1:  # TAG_PATH
            flags, cap, join, _ = r.ints("BBBB")
            (source_vertices,) = r.ints("I")
            fill = _rgba(r.floats("4d"))
            stroke = _rgba(r.floats("4d"))
            stroke_width = r.floats("d")[0]
            clip_rect = r.rect(bool(flags & PATH_CLIP_RECT))
            dash_offset = r.floats("d")[0]
            (n_dashes,) = r.ints("I")
            dashes = tuple(r.floats(f"{n_dashes}d"))
            vertices, codes = r.path()
            clip_path = r.path() if flags & PATH_CLIP_PATH else None
            return PathRecord(
                vertices, codes, fill if flags & PATH_FILL else None, stroke if flags & PATH_STROKE else None,
                stroke_width, cap, join, bool(flags & PATH_ANTIALIASED), dash_offset, dashes, clip_rect, clip_path,
                bool(flags & PATH_SIMPLIFIED), sub, source_vertices, layer,
            )
        case 2:  # TAG_IMAGE
            flags, _, _, _ = r.ints("BBBB")
            x, y, width, height = r.ints("iiII")
            alpha = r.floats("d")[0]
            clip_rect = r.rect(bool(flags & 1))
            return ImageRecord(x, y, r.raw((height, width, 4)), alpha, clip_rect, layer)
        case 3:  # TAG_FADE
            flags, _, _, _ = r.ints("BBBB")
            x0, y0, x1, y1 = r.ints("iiii")
            clip_rect = r.rect(bool(flags & 1))
            rows = r.raw((y1 - y0, 4))
            left_x, left_w = r.ints("iI")
            left = r.raw((y1 - y0, left_w, 4))
            right_x, right_w = r.ints("iI")
            right = r.raw((y1 - y0, right_w, 4))
            return FadeRecord(x0, y0, x1, y1, rows, left_x, left, right_x, right, clip_rect, layer)
        case 4:  # TAG_TEXT
            flags, _, _, _ = r.ints("BBBB")
            size_pt, size_px, angle = r.floats("ddd")
            x, y = r.coords(2).tolist()
            color = _rgba(r.floats("4d"))
            clip_rect = r.rect(bool(flags & 1))
            text = r.string()
            font_path = r.string()
            (n_glyphs,) = r.ints("I")
            glyphs: list[Glyph] = []
            for _ in range(n_glyphs):
                gx, gy, gw, gh = r.ints("iiII")
                glyphs.append(Glyph(gx, gy, r.raw((gh, gw))))
            return TextRecord(text, font_path, size_pt, size_px, x, y, angle, color, bool(flags & 2), glyphs, clip_rect, layer)
    raise ValueError(f"unknown record tag {tag}")


def iter_records(data: bytes) -> Iterator[tuple[int, int, int, memoryview]]:
    """(tag, sub, layer, payload) of each record, without decoding (for statistics)."""
    _, _, _, _, _, _, n_layers, n_records = _HEADER.unpack_from(data, 0)
    pos = _HEADER.size
    for _ in range(n_layers):
        (size,) = struct.unpack_from("<I", data, pos)
        pos += 4 + size
    view = memoryview(data)
    for _ in range(n_records):
        tag, sub, layer, size = _RECORD.unpack_from(data, pos)
        pos += _RECORD.size
        yield tag, sub, layer, view[pos:pos + size]
        pos += size


def read_scene(path: str | Path) -> Scene:
    """Read a scene file (FORMAT.md)."""
    return parse_scene(Path(path).read_bytes())


def parse_scene(data: bytes) -> Scene:
    """Parse the bytes of a scene file (FORMAT.md)."""
    magic, version, coord_bytes, width, height, dpi, n_layers, _ = _HEADER.unpack_from(data, 0)
    if magic != MAGIC:
        raise ValueError("not a scene file")
    if version != VERSION:
        raise ValueError(f"scene version {version}, expected {VERSION}")
    pos = _HEADER.size
    layers: list[str] = []
    for _ in range(n_layers):
        (size,) = struct.unpack_from("<I", data, pos)
        layers.append(data[pos + 4:pos + 4 + size].decode("utf-8"))
        pos += 4 + size
    records = [_decode(tag, sub, layer, payload, coord_bytes) for tag, sub, layer, payload in iter_records(data)]
    return Scene(width, height, dpi, layers, records)
