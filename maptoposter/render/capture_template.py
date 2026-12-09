"""
Capture templates: the capture of any theme, derived without matplotlib from one capture of the same map.

The captures of one map, size and text (render.capture_cache) differ by
theme in colors only: the fill and stroke of the map layers, the color of
the texts and the divider, and the pixels of the fades. A template is a
capture of one theme plus the place and the theme key of each of these
colors (the slots). derive writes the colors of another theme in the slots:
the bytes of that theme's capture, with no figure and no matplotlib import.
So the posters of a theme that was never captured on this map render as from
the capture cache (cli._render_from_captures, render.poster.render_poster).

The slots come from the captures, not from the drawing code: after a
capture, save captures the poster again with a probe theme (the
same keys; each "#RRGGBB" color another unique color, each other text
another text). Every byte that differs between the two captures must be a
color of one theme key, else no template is written. The template is then
written only if derive gives the bytes of both captures.

The template key (template_key) is that of the capture cache without the
theme's colors: its other values, and which keys hold a "#RRGGBB" color and
which hold other text. A theme with other keys has its own template.

A fade pixel is a function of its alpha and the theme's gradient color:
matplotlib resamples the fade image (one color, one alpha per row) with the
nearest pixel, in premultiplied float32 (fade_table reproduces it).

Not derived (the poster is captured): a theme color that is not "#RRGGBB",
--topo and --gpx (their pixels or paths are not checked here).

File: CACHE_DIR/capture_templates/<key>.mtpt (CAPTURE_FORMAT.md). No pickle;
a file that fails any check is a miss.

Environment:
  MAPTOPOSTER_CAPTURE_CACHE   "0": no templates either (no reads, no writes).
"""

import functools
import hashlib
import json
import logging
import struct
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, Final, cast

from maptoposter import config
from maptoposter.cache import _atomic_write
from maptoposter.render import capture_cache
from maptoposter.render.capture_cache import CapturedPoster

# load_or_derive only, after a miss (it imports this module: a lazy import).
lazy from maptoposter.render import cross_template

if TYPE_CHECKING:
    # Only used for type hints.
    from maptoposter.options import RenderOptions
    from maptoposter.themes import Theme

logger = logging.getLogger(__name__)

TEMPLATES_DIR: Final = "capture_templates"
MAGIC: Final = b"MTPTMPL\0"
# Bump when the file format changes. A code change needs no bump: the key has
# the package source (capture_cache._code_digest).
FORMAT_VERSION: Final = 1
# Header: magic, format version, header size, key (SHA-256), SHA-256 of the
# payload, canvas width and height, slots, layout, software and extras lengths.
_HEADER: Final = struct.Struct("<8sII32s32sIIQQQQ")
HEADER_SIZE: Final = _HEADER.size

# The scene of the extra records (maptoposter-rs/FORMAT.md), as
# render.native_poster writes it.
SCENE_MAGIC: Final = b"MTPSCENE"
SCENE_VERSION: Final = 1
SCENE_HEADER: Final = struct.Struct("<8sHHIIfII")
RECORD_HEADER: Final = struct.Struct("<BBHI")
TAG_PATH: Final = 1
TAG_FADE: Final = 3
TAG_TEXT: Final = 4
TAG_HILLSHADE: Final = 5
# PATH record: head, then style (fill RGBA, stroke RGBA, width, clip, ...).
PATH_HEAD: Final = struct.Struct("<BBBBI")
PATH_STYLE: Final = struct.Struct("<4d4dd4ddI")
# TEXT record: flags, size, pixel size, 0, anchor x, y, color RGBA, clip.
TEXT_HEAD: Final = struct.Struct("<B3x3d2d4d4d")
TEXT_CLIP_RECT: Final = 1
TEXT_ANTIALIASED: Final = 2
# FADE record: flags, x0, y0, x1, y1, 4 unused doubles; then the rows, and the
# left and right edge blocks, each after its (x, columns).
FADE_HEAD: Final = struct.Struct("<B3x4i4d")
FADE_EDGE: Final = struct.Struct("<iI")
_RGBA: Final = struct.Struct("<4d")
_PATH_FILL_AT: Final = PATH_HEAD.size
_PATH_STROKE_AT: Final = PATH_HEAD.size + _RGBA.size
_TEXT_COLOR_AT: Final = struct.calcsize("<B3x3d2d")
_STRING_LENGTH: Final = struct.Struct("<I")

# The key value of a "#RRGGBB" color and of any other text in theme_shape.
_HEX_COLOR: Final = "#RRGGBB"
_OTHER_TEXT: Final = "text"

type Json = dict[str, object]
type RGB = tuple[int, int, int]
# (path in the layout JSON, theme key, alpha) of a layout RGBA.
type LayoutSlot = tuple[tuple[str | int, ...], str, float]
# (offset in the extras, theme key, alpha) of 4 little-endian doubles RGBA.
type ColorSlot = tuple[int, str, float]
# (offset, length, theme key) of RGBA fade pixels in the extras.
type FadeSlot = tuple[int, int, str]


def pack_string(text: str) -> bytes:
    """A scene string (FORMAT.md): its UTF-8 length (u32), then the UTF-8 bytes."""
    data = text.encode()
    return _STRING_LENGTH.pack(len(data)) + data


class TemplateError(Exception):
    """A template that cannot be made or read: the poster is captured."""


def hex_rgb(value: object) -> RGB | None:
    """The 8-bit RGB of a "#RRGGBB" string (any case), else None."""
    if not isinstance(value, str) or len(value) != 7 or value[0] != "#":
        return None
    digits = value[1:]
    if not all(c in "0123456789abcdefABCDEF" for c in digits):
        return None
    return (int(digits[0:2], 16), int(digits[2:4], 16), int(digits[4:6], 16))


def _rgb_float(rgb: RGB) -> tuple[float, float, float]:
    """matplotlib's to_rgba of a "#RRGGBB" color, without the alpha."""
    return (rgb[0] / 255, rgb[1] / 255, rgb[2] / 255)


def _f32(value: float) -> float:
    """value rounded to float32 (round to nearest even)."""
    rounded: float = struct.unpack("<f", struct.pack("<f", value))[0]
    return rounded


@functools.cache
def fade_table(channel: int) -> bytes:
    """
    The 8-bit value of a fade pixel channel for each alpha (0-255), when the fade's color channel is channel.

    matplotlib's AxesImage._make_image of an RGBA uint8 image, float32 all
    along: x = v / 255 and a = alpha / 255, premultiplied p = x * a; the
    nearest-pixel resampling of Agg blends the pixel with full cover:
    (p * 255) / 255, except a fully opaque pixel, which it copies; then p / a
    (p if a is 0) and the byte int(p * 255), truncated. Each float32 operation
    is a double operation rounded to float32, which is exact here (a double
    holds the exact result of a float32 product or quotient well enough).
    test_capture_template checks every channel and alpha against matplotlib.
    """
    x = _f32(channel / 255)
    out = bytearray(256)
    for alpha in range(256):
        a = _f32(alpha / 255)
        p = _f32(x * a)
        if alpha != 255:
            p = _f32(_f32(p * 255) / 255)
        if alpha != 0:
            p = _f32(p / a)
        out[alpha] = int(_f32(p * 255))
    return bytes(out)


def theme_shape(theme: Theme) -> Json:
    """The theme in the template key: each "#RRGGBB" color and each other text as a marker, any other value as is."""
    shape: Json = {}
    for key, value in cast("dict[str, object]", theme).items():
        if hex_rgb(value) is not None:
            shape[key] = _HEX_COLOR
        elif isinstance(value, str):
            shape[key] = _OTHER_TEXT
        else:
            shape[key] = value
    return shape


def template_key(bundle_path: str, theme: Theme, options: RenderOptions) -> str | None:
    """
    The template key of a poster (64 hex digits), or None for no template.

    None as capture_cache.capture_key gives None, and for --topo and --gpx
    (options.terrain_grid, options.routes), which templates do not derive.
    """
    if options.terrain_grid is not None or options.routes:
        return None
    return capture_cache.cache_key(bundle_path, theme_shape(theme), options, ("template", FORMAT_VERSION))


def probe_theme(theme: Theme) -> Theme:
    """
    The probe of theme: the same keys; each "#RRGGBB" color another color, each other text another text.

    Each probe color differs from the theme's by at least 2 in every channel
    (a fade pixel can be one less than its color) and from every other
    probe color, so that each color of a capture names its theme key.
    """
    probe: dict[str, object] = {}
    used: set[RGB] = set()
    seed = 0
    for index, (key, value) in enumerate(cast("dict[str, object]", theme).items()):
        rgb = hex_rgb(value)
        if rgb is None:
            probe[key] = f"probe text {index}" if isinstance(value, str) else value
            continue
        while True:
            seed += 1
            candidate = cast("RGB", tuple((seed * step + offset) % 256 for step, offset in ((97, 13), (59, 101), (31, 197))))
            if candidate not in used and all(abs(c - v) >= 2 for c, v in zip(candidate, rgb, strict=True)):
                break
        used.add(candidate)
        probe[key] = "#{:02x}{:02x}{:02x}".format(*candidate)
    return cast("Theme", probe)


def _theme_colors(theme: Theme) -> dict[str, RGB]:
    colors: dict[str, RGB] = {}
    for key, value in cast("dict[str, object]", theme).items():
        rgb = hex_rgb(value)
        if rgb is not None:
            colors[key] = rgb
    return colors


# --- Scene records --------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Record:
    tag: int
    start: int  # offset of the payload in the extras
    end: int


def _records(extras: bytes) -> tuple[int, list[_Record]]:
    """The end of the scene header and the records of a scene; raises TemplateError if it is not one."""
    try:
        magic, version, _, _, _, _, _, count = SCENE_HEADER.unpack_from(extras)
        if magic != SCENE_MAGIC or version != SCENE_VERSION:
            raise TemplateError("not a scene")
        (name_length,) = _STRING_LENGTH.unpack_from(extras, SCENE_HEADER.size)
        offset = SCENE_HEADER.size + _STRING_LENGTH.size + name_length
        header_end = offset
        records: list[_Record] = []
        for _ in range(count):
            tag, _, _, length = RECORD_HEADER.unpack_from(extras, offset)
            start = offset + RECORD_HEADER.size
            records.append(_Record(tag, start, start + length))
            offset = start + length
    except struct.error as e:
        raise TemplateError(f"truncated scene ({e})") from e
    if offset != len(extras):
        raise TemplateError("scene length")
    return header_end, records


def _fade_blocks(extras: bytes, record: _Record) -> list[tuple[int, int]]:
    """(offset, length) of the RGBA pixel blocks of a FADE record: rows, left edge, right edge."""
    try:
        _, _, y0, _, y1, *_ = FADE_HEAD.unpack_from(extras, record.start)
        rows = y1 - y0
        offset = record.start + FADE_HEAD.size
        blocks = [(offset, rows * 4)]
        offset += rows * 4
        for _ in range(2):
            _, columns = FADE_EDGE.unpack_from(extras, offset)
            offset += FADE_EDGE.size
            blocks.append((offset, rows * columns * 4))
            offset += rows * columns * 4
    except struct.error as e:
        raise TemplateError(f"truncated fade ({e})") from e
    if rows < 0 or offset != record.end:
        raise TemplateError("fade record length")
    return blocks


def _fade_pixels(pixels: bytes | bytearray | memoryview, rgb: RGB) -> bytes:
    """RGBA fade pixels with the alphas of pixels and the color rgb (fade_table)."""
    alphas = bytes(pixels[3::4])
    out = bytearray(len(pixels))
    out[3::4] = alphas
    for channel in range(3):
        out[channel::4] = alphas.translate(fade_table(rgb[channel]))
    return bytes(out)


# --- Template -----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Template:
    """A capture and its color slots (see the module docstring)."""

    key: str
    base: CapturedPoster
    layout_slots: tuple[LayoutSlot, ...]
    color_slots: tuple[ColorSlot, ...]
    fade_slots: tuple[FadeSlot, ...]
    # The probe theme's colors and the SHA-256 of its capture (checked when read).
    probe: dict[str, str]
    probe_digest: str

    def keys(self) -> set[str]:
        return {s[1] for s in self.layout_slots} | {s[1] for s in self.color_slots} | {s[2] for s in self.fade_slots}

    def derive(self, theme: Theme) -> CapturedPoster | None:
        """The capture of theme (the same template key), or None if a slot's key is not a "#RRGGBB" color of theme."""
        colors = _theme_colors(theme)
        if not self.keys() <= colors.keys():
            return None
        layout = json.loads(self.base.layout_json)
        for path, key, alpha in self.layout_slots:
            parent = layout
            for step in path[:-1]:
                parent = parent[step]
            parent[path[-1]] = [*_rgb_float(colors[key]), alpha]
        extras = bytearray(self.base.extras)
        for offset, key, alpha in self.color_slots:
            _RGBA.pack_into(extras, offset, *_rgb_float(colors[key]), alpha)
        for offset, length, key in self.fade_slots:
            extras[offset:offset + length] = _fade_pixels(memoryview(extras)[offset:offset + length], colors[key])
        base = self.base
        return CapturedPoster(base.width, base.height, json.dumps(layout), bytes(extras), base.software)


def capture_digest(poster: CapturedPoster) -> str:
    """SHA-256 of all of a capture (canvas, layout, extras, software)."""
    h = hashlib.sha256(struct.pack("<II", poster.width, poster.height))
    for part in (poster.layout_json.encode(), poster.extras, poster.software):
        h.update(struct.pack("<Q", len(part)))
        h.update(part)
    return h.hexdigest()


def _slot_key(base: tuple[float, ...], probe: tuple[float, ...], colors: dict[str, RGB], probe_colors: dict[str, RGB],
              where: str) -> tuple[str, float]:
    """The theme key and alpha of an RGBA that differs between the base and probe captures; raises TemplateError."""
    if base[3] != probe[3]:
        raise TemplateError(f"{where}: the alpha differs between themes")
    keys = [k for k, rgb in probe_colors.items() if _rgb_float(rgb) == probe[:3] and _rgb_float(colors[k]) == base[:3]]
    if len(keys) != 1:
        raise TemplateError(f"{where}: a color that is not one theme color")
    return keys[0], base[3]


def _is_rgba(value: object) -> bool:
    return isinstance(value, list) and len(value) == 4 and all(type(v) is float for v in value)


def _layout_slots(base: object, probe: object, path: tuple[str | int, ...], colors: dict[str, RGB],
                  probe_colors: dict[str, RGB], out: list[LayoutSlot]) -> None:
    """The slots of the layout JSON (base and probe captures in parallel); raises TemplateError for another difference."""
    if base == probe:
        return
    if _is_rgba(base) and _is_rgba(probe):
        key, alpha = _slot_key(tuple(cast("list[float]", base)), tuple(cast("list[float]", probe)), colors, probe_colors,
                               f"layout {path}")
        out.append((path, key, alpha))
        return
    if isinstance(base, dict) and isinstance(probe, dict):
        if list(base) != list(probe):
            raise TemplateError(f"layout {path}: other keys")
        for k in base:
            _layout_slots(base[k], probe[k], (*path, k), colors, probe_colors, out)
        return
    if isinstance(base, list) and isinstance(probe, list) and len(base) == len(probe):
        for i, (b, p) in enumerate(zip(base, probe, strict=True)):
            _layout_slots(b, p, (*path, i), colors, probe_colors, out)
        return
    raise TemplateError(f"layout {path}: a value other than a color differs")


def _differs_only_in(base: bytes, probe: bytes, start: int, end: int, allowed: tuple[tuple[int, int], ...]) -> bool:
    """True if base and probe differ in [start, end) only inside the allowed (offset, length) ranges (offsets from start)."""
    position = start
    for offset, length in sorted(allowed):
        if base[position:start + offset] != probe[position:start + offset]:
            return False
        position = start + offset + length
    return base[position:end] == probe[position:end]


def discover(theme: Theme, base: CapturedPoster, probe_theme_: Theme, probe: CapturedPoster, key: str) -> Template:
    """The Template of the captures of theme (base) and of its probe theme (probe); raises TemplateError."""
    if (base.width, base.height, base.software) != (probe.width, probe.height, probe.software):
        raise TemplateError("canvas or software differs between themes")
    colors = _theme_colors(theme)
    probe_colors = _theme_colors(probe_theme_)
    if colors.keys() != probe_colors.keys():
        raise TemplateError("the probe theme has other color keys")
    layout_slots: list[LayoutSlot] = []
    _layout_slots(json.loads(base.layout_json), json.loads(probe.layout_json), (), colors, probe_colors, layout_slots)

    header_end, records = _records(base.extras)
    probe_header_end, probe_records = _records(probe.extras)
    if header_end != probe_header_end or base.extras[:header_end] != probe.extras[:header_end]:
        raise TemplateError("scene header differs between themes")
    if [(r.tag, r.start, r.end) for r in records] != [(r.tag, r.start, r.end) for r in probe_records]:
        raise TemplateError("scene records differ between themes")
    color_slots: list[ColorSlot] = []
    fade_slots: list[FadeSlot] = []
    for record in records:
        a, b = base.extras, probe.extras
        if a[record.start:record.end] == b[record.start:record.end]:
            continue
        where = f"extras record at {record.start}"
        if record.tag in (TAG_TEXT, TAG_PATH):
            places = (_TEXT_COLOR_AT,) if record.tag == TAG_TEXT else (_PATH_FILL_AT, _PATH_STROKE_AT)
            if not _differs_only_in(a, b, record.start, record.end, tuple((p, _RGBA.size) for p in places)):
                raise TemplateError(f"{where}: bytes other than a color differ")
            for place in places:
                offset = record.start + place
                base_rgba, probe_rgba = _RGBA.unpack_from(a, offset), _RGBA.unpack_from(b, offset)
                if base_rgba != probe_rgba:
                    k, alpha = _slot_key(base_rgba, probe_rgba, colors, probe_colors, where)
                    color_slots.append((offset, k, alpha))
            continue
        if record.tag == TAG_FADE:
            blocks = _fade_blocks(a, record)
            if not _differs_only_in(a, b, record.start, record.end, tuple((o - record.start, n) for o, n in blocks)):
                raise TemplateError(f"{where}: fade bytes other than the pixels differ")
            for offset, length in blocks:
                base_px, probe_px = a[offset:offset + length], b[offset:offset + length]
                if base_px == probe_px:
                    continue
                keys = [k for k in colors
                        if _fade_pixels(base_px, colors[k]) == base_px and _fade_pixels(probe_px, probe_colors[k]) == probe_px]
                if len(keys) != 1:
                    raise TemplateError(f"{where}: fade pixels that are not those of one theme color")
                fade_slots.append((offset, length, keys[0]))
            continue
        raise TemplateError(f"{where}: record tag {record.tag} differs between themes")
    if not (layout_slots or color_slots or fade_slots):
        raise TemplateError("no color differs between the themes")

    template = Template(key, base, tuple(layout_slots), tuple(color_slots), tuple(fade_slots),
                        {k: "#{:02x}{:02x}{:02x}".format(*rgb) for k, rgb in probe_colors.items()}, capture_digest(probe))
    for checked, expected in ((theme, base), (probe_theme_, probe)):
        derived = template.derive(checked)
        if derived is None or capture_digest(derived) != capture_digest(expected):
            raise TemplateError("the derived capture is not the captured one")
    return template


# --- Files ----------------------------------------------------------------------------


def template_path(key: str) -> Path:
    """The file of a template key."""
    return Path(config.CACHE_DIR) / TEMPLATES_DIR / f"{key}.mtpt"


def _slots_json(template: Template) -> bytes:
    return json.dumps({
        "layout": [{"path": list(path), "key": k, "alpha": alpha} for path, k, alpha in template.layout_slots],
        "colors": [{"offset": offset, "key": k, "alpha": alpha} for offset, k, alpha in template.color_slots],
        "fades": [{"offset": offset, "length": length, "key": k} for offset, length, k in template.fade_slots],
        "probe": template.probe,
        "probe_sha256": template.probe_digest,
    }).encode()


def write_template(f: BinaryIO, template: Template) -> None:
    """Write a template file (CAPTURE_FORMAT.md) to an open binary file."""
    base = template.base
    payload = (_slots_json(template), base.layout_json.encode(), base.software, base.extras)
    digest = hashlib.sha256()
    for part in payload:
        digest.update(part)
    f.write(_HEADER.pack(MAGIC, FORMAT_VERSION, HEADER_SIZE, bytes.fromhex(template.key), digest.digest(), base.width,
                         base.height, *(len(part) for part in payload)))
    f.writelines(payload)


def _field[T](item: object, name: str, kind: type[T]) -> T:
    if not isinstance(item, dict) or name not in item or type(item[name]) is not kind:
        raise TemplateError(f"slot field {name!r}")
    value: T = item[name]
    return value


def _items(slots: object, name: str) -> list[object]:
    if not isinstance(slots, dict) or not isinstance(slots.get(name), list):
        raise TemplateError(f"slots {name!r}")
    items: list[object] = slots[name]
    return items


def read_template(data: bytes, key: str) -> Template:
    """The Template of the bytes of a template file of key; raises TemplateError for any problem, the probe check included."""
    if len(data) < HEADER_SIZE:
        raise TemplateError(f"truncated: {len(data)} bytes, header needs {HEADER_SIZE}")
    (magic, version, header_size, file_key, digest, width, height, *lengths) = _HEADER.unpack_from(data)
    if magic != MAGIC:
        raise TemplateError("bad magic")
    if version != FORMAT_VERSION:
        raise TemplateError(f"format version {version}, expected {FORMAT_VERSION}")
    if header_size != HEADER_SIZE:
        raise TemplateError(f"header size {header_size}, expected {HEADER_SIZE}")
    if file_key != bytes.fromhex(key):
        raise TemplateError("the file is for another key")
    if HEADER_SIZE + sum(lengths) != len(data):
        raise TemplateError(f"file is {len(data)} bytes, the header says otherwise")
    if hashlib.sha256(memoryview(data)[HEADER_SIZE:]).digest() != digest:
        raise TemplateError("payload checksum does not match")
    if width == 0 or height == 0:
        raise TemplateError("empty canvas")
    parts: list[bytes] = []
    offset = HEADER_SIZE
    for length in lengths:
        parts.append(data[offset:offset + length])
        offset += length
    slots_bytes, layout_bytes, software, extras = parts
    try:
        slots: object = json.loads(slots_bytes)
        layout_json = layout_bytes.decode()
    except (UnicodeDecodeError, ValueError) as e:
        raise TemplateError(f"bad slots or layout text ({e})") from e
    layout_slots: list[LayoutSlot] = []
    for item in _items(slots, "layout"):
        path = _field(item, "path", list)
        if not path or not all(type(step) in (str, int) for step in path):
            raise TemplateError("slot path")
        layout_slots.append((tuple(path), _field(item, "key", str), _field(item, "alpha", float)))
    color_slots: list[ColorSlot] = []
    for item in _items(slots, "colors"):
        at = _field(item, "offset", int)
        if not 0 <= at <= len(extras) - _RGBA.size:
            raise TemplateError("color slot offset")
        color_slots.append((at, _field(item, "key", str), _field(item, "alpha", float)))
    fade_slots: list[FadeSlot] = []
    for item in _items(slots, "fades"):
        at, length = _field(item, "offset", int), _field(item, "length", int)
        if at < 0 or length <= 0 or length % 4 or at + length > len(extras):
            raise TemplateError("fade slot range")
        fade_slots.append((at, length, _field(item, "key", str)))
    probe = _field(slots, "probe", dict)
    if not all(hex_rgb(v) is not None for v in probe.values()):
        raise TemplateError("probe colors")
    template = Template(key, CapturedPoster(width, height, layout_json, extras, software), tuple(layout_slots),
                        tuple(color_slots), tuple(fade_slots), probe, _field(slots, "probe_sha256", str))
    try:
        derived = template.derive(cast("Theme", probe))
    except (KeyError, IndexError, TypeError, ValueError, struct.error) as e:
        raise TemplateError(f"slots do not fit the capture ({type(e).__name__})") from e
    if derived is None or capture_digest(derived) != template.probe_digest:
        raise TemplateError("the probe theme's derived capture does not match its check")
    return template


# Templates by key, read (or written) once per process; None: no valid file.
_TEMPLATES: dict[str, Template | None] = {}
# Template keys whose template this process tried to make (save).
_ATTEMPTED: set[str] = set()


def load(key: str) -> Template | None:
    """The template of key, or None on a miss (a file that fails any check: debug log)."""
    if key in _TEMPLATES:
        return _TEMPLATES[key]
    template = None
    try:
        template = read_template(template_path(key).read_bytes(), key)
    except FileNotFoundError:
        logger.debug("cache miss: capture template")
    except (OSError, TemplateError) as e:
        logger.debug("Capture template unreadable (%s)", e)
    else:
        logger.debug("cache hit: capture template")
    _TEMPLATES[key] = template
    return template


def store(template: Template) -> None:
    """Write a template file atomically and keep the template for this process. A failed write is a warning."""
    try:
        _atomic_write(template_path(template.key), lambda f: write_template(f, template))
    except OSError as e:
        logger.warning("⚠ Capture template write failed (%s)", e)
    _TEMPLATES[template.key] = template


def derive(bundle_path: str, theme: Theme, options: RenderOptions) -> CapturedPoster | None:
    """The capture of a poster derived from its template, or None (no template, or a theme it does not derive)."""
    key = template_key(bundle_path, theme, options)
    if key is None:
        return None
    template = load(key)
    if template is None:
        return None
    derived = template.derive(theme)
    if derived is not None:
        logger.debug("Capture derived from its template")
    return derived


def load_or_derive(capture_key: str, bundle_path: str, theme: Theme, options: RenderOptions,
                   report: bool = True) -> CapturedPoster | None:
    """
    The capture of capture_key from the capture cache, else derived and written to the cache; None if none of these.

    Derived from the template of its map, else from the x-template of its
    key (render.cross_template: another map at the same size, theme shape
    and options). report: as capture_cache.load.
    """
    poster = capture_cache.load(capture_key, report)
    if poster is None:
        poster = derive(bundle_path, theme, options)
        if poster is None:
            poster = cross_template.derive(bundle_path, theme, options)
        if poster is not None:
            capture_cache.store(capture_key, poster)
    return poster


def save(bundle_path: str, theme: Theme, options: RenderOptions, poster: CapturedPoster,
         capture: Callable[[Theme], CapturedPoster | None]) -> None:
    """
    After the capture of a poster (poster): write its template, if it has a key and no valid file yet.

    capture(probe) captures the probe theme (probe_theme). Once per key per
    process. Nothing is written if the captures do not make a template
    (debug log); a failed write is a warning. Never raises for these.
    """
    key = template_key(bundle_path, theme, options)
    if key is None or key in _ATTEMPTED or load(key) is not None:
        return
    _ATTEMPTED.add(key)
    probe = probe_theme(theme)
    probe_capture = capture(probe)
    if probe_capture is None:
        logger.debug("Capture template: the probe theme was not captured")
        return
    try:
        template = discover(theme, poster, probe, probe_capture, key)
    except TemplateError as e:
        logger.debug("Capture template: not made (%s)", e)
        return
    store(template)
