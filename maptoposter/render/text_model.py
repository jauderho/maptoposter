"""
TEXT records of the poster without matplotlib: matplotlib's own FreeType extension, driven as Agg drives it.

A TEXT record (maptoposter-rs/FORMAT.md) holds the glyph bitmaps that
RendererAgg.draw_text blends for one text. text_record makes the same bytes
without the matplotlib package: it loads matplotlib's ft2font C extension on
its own (ExtensionFileLoader, about 2 ms; the loaded module if matplotlib is
already imported) and reproduces, for a single unrotated line of plain text:

- font_manager.get_font: the FT2Font of the text's font files, with the
  other files and the Last Resort font as its fallback list;
- Text._get_layout and Text.draw: the position of the line from its anchor
  and alignment (the font's OS/2 or hhea extent, the measured text);
- RendererAgg.draw_text: the glyphs of FT2Font._layout, each rendered at its
  position by FT2Font._render_glyph.

Nothing is hardcoded from matplotlib: the rcParams, the anchor of each text
and its font files come from a capture made by matplotlib (TextContext,
recorded by render.native_poster). The model covers what it can check:
text_record returns None (the caller draws with matplotlib) for anything
else (mathtext, rotation, several lines, an rcParams value it does not use as
matplotlib does, a missing extension or API, any error). It has no version
checks: self_check makes every TEXT record of a real capture again and
compares the bytes; a caller trusts the model only if they are all equal.

Private matplotlib API used (checked by self_check, not by version):
FT2Font(_fallback_list, _kerning_factor), FT2Font._layout,
FT2Font._set_transform, FT2Font._render_glyph and the steps of the
functions named above.

No CLI switches: a library.
"""

import importlib.machinery
import importlib.util
import logging
import math
import os
import struct
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import cache, lru_cache
from pathlib import Path
from types import ModuleType
from typing import Final, Protocol

import numpy as np
from numpy.typing import NDArray

from maptoposter.render import capture_template

logger = logging.getLogger(__name__)

type RGBA = tuple[float, float, float, float]
type Rect = tuple[float, float, float, float]
type Json = dict[str, object]

# The alignments of Text._get_layout that the model lays out.
_HALIGNS: Final = ("left", "center", "right")
_VALIGNS: Final = ("baseline", "bottom", "top", "center", "center_baseline")
_GLYPH: Final = struct.Struct("<iiII")


# --- Context ------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TextSlot:
    """One text of a capture (one TEXT record), as Text.draw and RendererAgg.draw_text read it."""

    # render.text_content.ROLE_* of a poster text, or None for another text.
    role: str | None
    # The string drawn (the record's string).
    text: str
    # Text.draw's anchor in display pixels (y up), before the alignment.
    anchor: tuple[float, float]
    ha: str
    va: str
    rotation: float
    rotation_mode: str
    linespacing: float | str
    usetex: bool
    wrap: bool
    path_effects: bool
    bbox_patch: bool
    # Font features or a language set on the text.
    shaping: bool
    # The (realpath, face index) font files of get_font, first the text's font.
    fonts: tuple[tuple[str, int], ...]
    # The font path as the record writes it (FontProperties.get_file).
    font_file: str
    size_pt: float
    color: RGBA
    clip_rect: Rect | None
    antialiased: bool


@dataclass(frozen=True, slots=True)
class TextContext:
    """What the model needs from matplotlib to make the TEXT records of one capture; JSON with to_json and from_json."""

    # Renderer dpi (glyph size), figure dpi (Text._get_layout's font extent).
    dpi: float
    figure_dpi: float
    # Canvas height in pixels and RendererAgg.flipy().
    height: int
    flipy: bool
    # rcParams text.hinting, and the FreeType load flags it maps to (backend_agg.get_hinting_flag); None: unknown.
    hinting: str | bool | None
    load_flags: int | None
    # rcParams text.hinting_factor and its default: get_font does not pass it, so the model needs the default.
    hinting_factor: int | None
    hinting_factor_default: int | None
    # rcParams text.kerning_factor (passed to each FT2Font) and font.enable_last_resort.
    kerning_factor: int | None
    enable_last_resort: bool
    last_resort_path: str
    # The renderer has _get_font_height_metrics (Text._get_layout then uses it): not modelled.
    font_height_metrics: bool
    # One per TEXT record of the capture, in order; None: not read.
    slots: tuple[TextSlot | None, ...]

    def to_json(self) -> Json:
        return asdict(self)

    @classmethod
    def from_json(cls, data: object) -> TextContext:
        """The context of to_json's value; raises ValueError for anything else."""
        try:
            return _context_from_json(data)
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f"not a text context: {e}") from e


def _typed[T](value: object, kind: type[T]) -> T:
    """value if it is a kind (a bool is not an int here); raises TypeError otherwise."""
    if not isinstance(value, kind) or (kind is not bool and isinstance(value, bool)):
        raise TypeError(f"{value!r} is not {kind.__name__}")
    return value


def _items(value: object) -> list[object]:
    """The items of a JSON array (a list, or a tuple before JSON); raises TypeError otherwise."""
    if not isinstance(value, list | tuple):
        raise TypeError(f"{value!r} is not an array")
    return list(value)


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{value!r} is not a number")
    return float(value)


def _optional_int(value: object) -> int | None:
    return None if value is None else _typed(value, int)


def _numbers(value: object, count: int) -> tuple[float, ...]:
    items = _items(value)
    if len(items) != count:
        raise ValueError(f"{items!r} has not {count} numbers")
    return tuple(_number(v) for v in items)


def _slot_from_json(data: object) -> TextSlot:
    d = _typed(data, dict)
    role = d["role"]
    linespacing = d["linespacing"]
    clip = d["clip_rect"]
    r, g, b, a = _numbers(d["color"], 4)
    ax, ay = _numbers(d["anchor"], 2)
    clip_rect: Rect | None = None
    if clip is not None:
        x0, y0, x1, y1 = _numbers(clip, 4)
        clip_rect = (x0, y0, x1, y1)
    fonts = tuple(_items(f) for f in _items(d["fonts"]))
    return TextSlot(
        role=None if role is None else _typed(role, str),
        text=_typed(d["text"], str),
        anchor=(ax, ay),
        ha=_typed(d["ha"], str),
        va=_typed(d["va"], str),
        rotation=_number(d["rotation"]),
        rotation_mode=_typed(d["rotation_mode"], str),
        linespacing=linespacing if isinstance(linespacing, str) else _number(linespacing),
        usetex=_typed(d["usetex"], bool),
        wrap=_typed(d["wrap"], bool),
        path_effects=_typed(d["path_effects"], bool),
        bbox_patch=_typed(d["bbox_patch"], bool),
        shaping=_typed(d["shaping"], bool),
        fonts=tuple((_typed(path, str), _typed(index, int)) for path, index in fonts),
        font_file=_typed(d["font_file"], str),
        size_pt=_number(d["size_pt"]),
        color=(r, g, b, a),
        clip_rect=clip_rect,
        antialiased=_typed(d["antialiased"], bool),
    )


def _context_from_json(data: object) -> TextContext:
    d = _typed(data, dict)
    hinting = d["hinting"]
    return TextContext(
        dpi=_number(d["dpi"]),
        figure_dpi=_number(d["figure_dpi"]),
        height=_typed(d["height"], int),
        flipy=_typed(d["flipy"], bool),
        hinting=hinting if hinting is None or isinstance(hinting, str | bool) else _typed(hinting, str),
        load_flags=_optional_int(d["load_flags"]),
        hinting_factor=_optional_int(d["hinting_factor"]),
        hinting_factor_default=_optional_int(d["hinting_factor_default"]),
        kerning_factor=_optional_int(d["kerning_factor"]),
        enable_last_resort=_typed(d["enable_last_resort"], bool),
        last_resort_path=_typed(d["last_resort_path"], str),
        font_height_metrics=_typed(d["font_height_metrics"], bool),
        slots=tuple(None if s is None else _slot_from_json(s) for s in _items(d["slots"])),
    )


# --- matplotlib's ft2font, without matplotlib -----------------------------------------


class _Bitmap(Protocol):
    @property
    def left(self) -> int: ...
    @property
    def top(self) -> int: ...
    @property
    def buffer(self) -> NDArray[np.uint8]: ...


class _LayoutItem(Protocol):
    @property
    def ft_object(self) -> _Font: ...
    @property
    def glyph_index(self) -> int: ...
    @property
    def x(self) -> float: ...
    @property
    def y(self) -> float: ...


class _Font(Protocol):
    """The FT2Font methods the model calls."""

    def clear(self) -> None: ...
    def set_size(self, ptsize: float, dpi: float) -> None: ...
    def set_text(self, string: str, angle: float, *, flags: object) -> object: ...
    def get_width_height(self) -> tuple[int, int]: ...
    def get_descent(self) -> int: ...
    def get_sfnt_table(self, name: str) -> Mapping[str, object] | None: ...
    def set_charmap(self, i: int) -> None: ...
    def get_char_index(self, codepoint: int) -> int: ...
    def _layout(self, string: str, *, flags: object, features: None, language: None) -> Sequence[_LayoutItem]: ...
    def _set_transform(self, matrix: Sequence[Sequence[int]], delta: Sequence[int]) -> None: ...
    def _render_glyph(self, index: int, flags: object, mode: object) -> _Bitmap: ...


@dataclass(frozen=True, slots=True)
class _FreeType:
    """The parts of the ft2font module that the model uses."""

    font: Callable[..., _Font]
    load_flags: Callable[[int], object]
    normal: object
    mono: object


# FT2Font methods the model calls: an extension without one of them is not used.
_FONT_METHODS: Final = (
    "clear", "set_size", "set_text", "get_width_height", "get_descent", "get_sfnt_table", "set_charmap",
    "_layout", "_set_transform", "_render_glyph",
)


def matplotlib_extension(name: str) -> ModuleType | None:
    """
    matplotlib.<name>, a C extension of matplotlib, loaded from its file without importing the matplotlib package.

    The loaded module if matplotlib already imported it. None if not found.
    The module is not added to sys.modules. render.cross_template loads
    _path and _image this way.
    """
    full_name = f"matplotlib.{name}"
    if (loaded := sys.modules.get(full_name)) is not None:
        return loaded
    spec = importlib.util.find_spec("matplotlib")  # Finds the package without importing it.
    if spec is None or not spec.submodule_search_locations:
        return None
    for directory in spec.submodule_search_locations:
        for suffix in importlib.machinery.EXTENSION_SUFFIXES:
            path = Path(directory) / f"{name}{suffix}"
            if not path.is_file():
                continue
            loader = importlib.machinery.ExtensionFileLoader(full_name, str(path))
            module = importlib.util.module_from_spec(importlib.machinery.ModuleSpec(full_name, loader, origin=str(path)))
            loader.exec_module(module)
            return module
    return None


def _load_ft2font() -> ModuleType | None:
    """matplotlib.ft2font, loaded from its file without importing the matplotlib package; None if not found."""
    return matplotlib_extension("ft2font")


@cache
def _freetype() -> _FreeType | None:
    """The ft2font parts the model uses, or None (no extension, or one without these parts; debug log)."""
    try:
        module = _load_ft2font()
        if module is None:
            logger.debug("Text model: matplotlib's ft2font extension not found")
            return None
        names = ("FT2Font", "LoadFlags", "RenderMode")
        if not all(hasattr(module, name) for name in names):
            logger.debug("Text model: ft2font without %s", ", ".join(n for n in names if not hasattr(module, n)))
            return None
        # The module has no type hints: its parts are bound to typed names.
        font: Callable[..., _Font] = module.FT2Font
        flags: Callable[[int], object] = module.LoadFlags
        normal: object = getattr(module.RenderMode, "NORMAL", None)
        mono: object = getattr(module.RenderMode, "MONO", None)
        missing = [name for name in _FONT_METHODS if not hasattr(font, name)]
        if missing or normal is None or mono is None:
            logger.debug("Text model: ft2font without the API used (%s)", missing or "RenderMode.NORMAL/MONO")
            return None
        return _FreeType(font, flags, normal, mono)
    except Exception as e:  # noqa: BLE001 - no model: the caller draws with matplotlib.
        logger.debug("Text model: ft2font not loaded: %s", e)
        return None


@lru_cache(64)
def _cached_font(
    fonts: tuple[tuple[str, int], ...], kerning_factor: int | None, enable_last_resort: bool, last_resort_path: str,
    thread_id: int,
) -> _Font:
    """font_manager._get_font: the FT2Font of the first file, the others and the Last Resort font as its fallbacks."""
    del thread_id  # Part of the key only: an FT2Font is not shared between threads (as matplotlib).
    freetype = _freetype()
    if freetype is None:
        raise RuntimeError("no ft2font")
    (first_path, first_index), *rest = fonts
    fallback_list = [freetype.font(path, face_index=index, _kerning_factor=kerning_factor) for path, index in rest]
    try:
        last_resort_index = fonts.index((last_resort_path, 0))
    except ValueError:
        last_resort_index = -1
        if enable_last_resort:
            # Not _warn_if_used=True as _get_font: its "Glyph ... missing" warning imports the
            # matplotlib package (matplotlib._api); the warning changes no glyph.
            fallback_list.append(freetype.font(last_resort_path, _kerning_factor=kerning_factor))
            last_resort_index = len(fallback_list)
    font = freetype.font(first_path, face_index=first_index, _fallback_list=fallback_list, _kerning_factor=kerning_factor)
    # As _get_font: the Last Resort font's own charmap (FreeType's Unicode one is empty).
    if last_resort_index == 0:
        font.set_charmap(0)
    elif last_resort_index > 0:
        fallback_list[last_resort_index - 1].set_charmap(0)
    return font


# As font_manager: FT2Font objects are not used across fork().
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_cached_font.cache_clear)


def _get_font(context: TextContext, slot: TextSlot) -> _Font:
    """font_manager.get_font: the cached FT2Font, its transform reset."""
    font = _cached_font(slot.fonts, context.kerning_factor, context.enable_last_resort, context.last_resort_path,
                        threading.get_ident())
    font._set_transform([[0x10000, 0], [0, 0x10000]], [0, 0])
    return font


# --- Records -------------------------------------------------------------------------


def unsupported(context: TextContext, slot: TextSlot, text: str) -> str | None:
    """Why text_record does not make the record of text in slot, or None if it does."""
    if not text:
        return "empty text (Text.draw draws nothing: there is no record)"
    if "\n" in text:
        return "several lines"
    if "$" in text:
        return "mathtext or an escaped dollar sign"
    if slot.usetex:
        return "usetex"
    if slot.rotation != 0 or slot.rotation_mode != "default":
        return f"rotation {slot.rotation} (mode {slot.rotation_mode})"
    if slot.linespacing != "normal":
        return f"line spacing {slot.linespacing!r}"
    if slot.wrap or slot.path_effects or slot.bbox_patch or slot.shaping:
        return "wrap, path effects, a bbox patch, font features or a language"
    if slot.ha not in _HALIGNS or slot.va not in _VALIGNS:
        return f"alignment {slot.ha}/{slot.va}"
    if not slot.fonts:
        return "no font file"
    if not all(math.isfinite(v) for v in slot.anchor):
        return "anchor not finite"
    if context.load_flags is None:
        return f"text.hinting {context.hinting!r} without known load flags"
    if context.hinting_factor != context.hinting_factor_default:
        return f"text.hinting_factor {context.hinting_factor!r} (not its default)"
    if context.font_height_metrics:
        return "the renderer has _get_font_height_metrics"
    return None


def text_record(context: TextContext, slot: TextSlot, text: str, size_pt: float) -> bytes | None:
    """
    The payload of the TEXT record (after its record header) that a capture writes for text in slot at size_pt.

    The slot gives the anchor, alignment, fonts, color and clip of the text
    (render.native_poster._CaptureRenderer.draw_text writes the same bytes).
    None if the model does not cover it (unsupported, no ft2font, any error;
    debug log): the caller draws with matplotlib. An empty text has no
    record (Text.draw draws nothing): None too, the caller leaves it out.
    """
    reason = unsupported(context, slot, text)
    if reason is not None:
        logger.debug("Text model: %r not covered: %s", text, reason)
        return None
    freetype = _freetype()
    if freetype is None:
        return None
    try:
        return _text_record(freetype, context, slot, text, float(size_pt))
    except Exception as e:  # noqa: BLE001 - no model: the caller draws with matplotlib.
        logger.debug("Text model: %r failed: %s", text, e)
        return None


def _font_extent(font: _Font, size_pt: float, dpi: float) -> tuple[float, float]:
    """Text._get_layout's (min_ascent, min_descent) of the font: OS/2, else hhea, scaled to the size at the figure dpi."""
    for table_name, ascent_key, descent_key in (("OS/2", "sTypoAscender", "sTypoDescender"), ("hhea", "ascent", "descent")):
        table = font.get_sfnt_table(table_name)
        if table is None:
            continue
        head = font.get_sfnt_table("head")
        if head is None:
            raise ValueError("font without a head table")
        units_per_em = _typed(head["unitsPerEm"], int)
        scale = 1 / units_per_em * size_pt * dpi / 72
        return _typed(table[ascent_key], int) * scale, -_typed(table[descent_key], int) * scale
    # matplotlib then measures "lp": not modelled.
    raise ValueError("font without OS/2 and hhea tables")


def _draw_position(
    context: TextContext, slot: TextSlot, flags: object, text: str, size_pt: float
) -> tuple[tuple[float, float], Rect]:
    """
    Text._get_layout and Text.draw for one unrotated line: the (x, y) that Text.draw passes to draw_text, and the window.

    The window is Text.get_window_extent: (x0, y0, x1, y1) in display pixels, y up.
    """
    # The extent of the first font of get_font.
    min_ascent, min_descent = _font_extent(_get_font(context, slot), size_pt, context.figure_dpi)
    # RendererAgg.get_text_width_height_descent (through _prepare_font).
    font = _get_font(context, slot)
    font.clear()
    font.set_size(size_pt, context.dpi)
    font.set_text(text, 0.0, flags=flags)
    width_64, height_64 = font.get_width_height()
    w = width_64 / 64.0
    h = height_64 / 64.0
    d = font.get_descent() / 64.0
    # One line: no line gap; linespacing "normal".
    line_gap = 0
    a = h - d
    a = max(a, min_ascent) + line_gap / 2
    d = max(d, min_descent) + line_gap / 2
    thisy = 0.0
    baseline = a - thisy
    thisy -= a
    line_y = thisy
    descent = d
    width = w
    xmin: float = 0
    xmax: float = width
    ymax: float = 0
    ymin = line_y - descent
    # One line: its multialignment offset is 0 whatever the alignment (width == w).
    line_x = 0.0
    # Angle 0: the corners are not rotated; their bounds.
    xs = (xmin, xmin, xmax, xmax)
    ys = (ymin, ymax, ymax, ymin)
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    height_rot = ymax - ymin
    halign, valign = slot.ha, slot.va
    offsetx = xmin if halign == "left" else xmax if halign == "right" else (xmin + xmax) / 2
    offsety = (
        ymin if valign == "bottom" else
        ymax if valign == "top" else
        (ymin + ymax) / 2 if valign == "center" else
        ymin + descent if valign == "baseline" else
        ymin + height_rot - baseline / 2  # center_baseline
    )
    posx, posy = slot.anchor
    # Text._get_layout's bbox (from the bounds at the aligned position), translated to the anchor.
    window_x0 = xmin - offsetx + posx
    window_y0 = ymin - offsety + posy
    window = (window_x0, window_y0, window_x0 + (xmax - xmin), window_y0 + height_rot)
    x = (line_x - offsetx) + posx
    y = (line_y - offsety) + posy
    if context.flipy:
        y = context.height - y
    return (x, y), window


def text_window(context: TextContext, slot: TextSlot, text: str, size_pt: float) -> Rect | None:
    """
    The window extent (x0, y0, x1, y1, display pixels, y up) of text in slot at size_pt, as Text.get_window_extent.

    None if text_record does not cover the text (debug log).
    """
    if (reason := unsupported(context, slot, text)) is not None:
        logger.debug("Text model: %r not covered: %s", text, reason)
        return None
    freetype = _freetype()
    if freetype is None:
        return None
    try:
        _, window = _draw_position(context, slot, freetype.load_flags(_typed(context.load_flags, int)), text, float(size_pt))
    except Exception as e:  # noqa: BLE001 - no model: the caller draws with matplotlib.
        logger.debug("Text model: window of %r failed: %s", text, e)
        return None
    return window


@lru_cache(64)
def _face(path: str, index: int, thread_id: int) -> _Font:
    """One font file as an FT2Font of its own (no fallbacks), to look up its glyphs."""
    del thread_id  # Part of the key only: an FT2Font is not shared between threads.
    freetype = _freetype()
    if freetype is None:
        raise RuntimeError("no ft2font")
    return freetype.font(path, face_index=index)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_face.cache_clear)


def has_glyphs(context: TextContext, slot: TextSlot, text: str) -> bool:
    """
    True if each character of text has a glyph in a font of the slot other than the Last Resort font.

    matplotlib warns about a character that only the Last Resort font (or no
    font) has; text_record gives no warning, so a caller that must log as
    matplotlib does checks this first. False if it cannot be checked.
    """
    fonts = [(path, index) for path, index in slot.fonts if (path, index) != (context.last_resort_path, 0)]
    try:
        faces = [_face(path, index, threading.get_ident()) for path, index in fonts]
        lookup: list[Callable[[int], int]] = [face.get_char_index for face in faces]
        return all(any(get(ord(char)) != 0 for get in lookup) for char in text)
    except Exception as e:  # noqa: BLE001 - not checked: the caller draws with matplotlib.
        logger.debug("Text model: glyphs of %r not checked: %s", text, e)
        return False


def _text_record(freetype: _FreeType, context: TextContext, slot: TextSlot, text: str, size_pt: float) -> bytes:
    flags = freetype.load_flags(_typed(context.load_flags, int))
    (x, y), _ = _draw_position(context, slot, flags, text, size_pt)
    # RendererAgg.draw_text: _prepare_font, then _layout (no font features, no language).
    font = _get_font(context, slot)
    font.clear()
    font.set_size(size_pt, context.dpi)
    items = font._layout(text, flags=flags, features=None, language=None)
    # RendererAgg._draw_text_glyphs_and_boxes at angle 0 (y down; dy up).
    cos = math.cos(math.radians(0))
    sin = math.sin(math.radians(0))
    mode = freetype.normal if slot.antialiased else freetype.mono
    height = context.height
    glyphs: list[bytes] = []
    for item in items:
        glyph_font, dx, dy = item.ft_object, item.x, item.y
        glyph_font.set_size(size_pt, context.dpi)
        glyph_font._set_transform(
            [[0x10000, 0], [0, 0x10000]],
            [round(0x40 * (x + dx * cos - dy * sin)), round(0x40 * (height - y + dx * sin + dy * cos))],
        )
        bitmap = glyph_font._render_glyph(item.glyph_index, flags, mode)
        buffer = bitmap.buffer
        if not slot.antialiased:
            buffer *= 0xff
        mask = np.ascontiguousarray(buffer, dtype=np.uint8)
        if mask.size:  # Spaces have no bitmap.
            rows, columns = mask.shape
            # The capture keeps the top-left pixel: draw_text_image's bottom row minus the rows.
            glyphs.append(_GLYPH.pack(int(bitmap.left), int(height) - bitmap.top, columns, rows) + mask.tobytes())
    flag_bits = ((capture_template.TEXT_CLIP_RECT if slot.clip_rect is not None else 0)
                 | (capture_template.TEXT_ANTIALIASED if slot.antialiased else 0))
    anchor_y = float(y) if context.flipy else float(height) - float(y)
    return b"".join((
        capture_template.TEXT_HEAD.pack(flag_bits, size_pt, size_pt * context.dpi / 72.0, 0.0, float(x), anchor_y,
                                        *slot.color, *(slot.clip_rect or (0.0,) * 4)),
        capture_template.pack_string(text), capture_template.pack_string(slot.font_file),
        struct.pack("<I", len(glyphs)), *glyphs,
    ))


# --- Self-check -----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SelfCheck:
    """The model against a capture: for each TEXT record (with the slot of the same index), whether its bytes are equal."""

    identical: tuple[bool, ...]
    # Why the records could not be compared (identical is then empty).
    reason: str | None = None

    @property
    def ok(self) -> bool:
        """The capture has TEXT records and the model makes each of them byte for byte."""
        return self.reason is None and bool(self.identical) and all(self.identical)


def self_check(extras: bytes, context: TextContext) -> SelfCheck:
    """Make every TEXT record of a capture's extras again with the model (its own text and size) and compare the bytes."""
    try:
        _, records = capture_template._records(extras)
    except capture_template.TemplateError as e:
        return SelfCheck((), f"extras: {e}")
    texts = [extras[r.start:r.end] for r in records if r.tag == capture_template.TAG_TEXT]
    if len(texts) != len(context.slots):
        return SelfCheck((), f"{len(texts)} TEXT records, {len(context.slots)} text slots")
    return SelfCheck(tuple(
        slot is not None and text_record(context, slot, slot.text, slot.size_pt) == captured
        for slot, captured in zip(context.slots, texts, strict=True)
    ))
