"""
The native PNG renderer: the poster drawn by the optional extension (Rust, Agg port).

render_poster builds the figure as always. For an eligible PNG poster
(ineligible_reason), _save_poster calls save_png instead of matplotlib's Agg
draw. save_png saves the figure in the capture format of PosterCanvas
(savefig, so the dpi, facecolor and bbox_inches crop are matplotlib's own):
the figure draws itself on a _CaptureRenderer, an Agg renderer without a
pixel buffer, which keeps every drawing call in order:

- the map layers (the polygon, road and line collections of NativeMap, and
  the background patches before them) become the layout (maptoposter-rs/LAYOUT.md):
  each layer names its bundle arrays and has its data-to-pixel affine and Agg
  style; Rust rebuilds the paths from the bundle file (memory-mapped);
- everything else becomes the extra records, a scene in the
  maptoposter-rs/FORMAT.md layout: the --topo hillshade (HillshadeBlend),
  the --topo contours (one PATH record per contour path), the --gpx
  routes (one PATH record per route), the fades (map_geometry.FadeBlend), the
  glyph bitmaps of each text (matplotlib's own FreeType rendering in
  RendererAgg.draw_text) and the other paths (the divider), cleaned by matplotlib's Path.cleaned (the C++ code of Agg's
  draw_path). The layout's extras_at keeps the order: for each extra
  record, the map layers drawn before it (the hillshade is drawn after the
  backgrounds, the contours after the polygon layers).

With the TEXT records the capture keeps what render.text_model needs to make
them again without matplotlib (Capture.text_context): the rcParams that the
text drawing reads, and the anchor, alignment, fonts, size and color of each
text.

maptoposter_native.render_poster_png then renders the map and the extra
records in that order with its Agg port and writes the PNG with the chunks of
png._save_png_rgb. The file is byte-identical to the matplotlib drawing
with the native PNG encoder (MAPTOPOSTER_NATIVE_RENDER=0).

A drawing call the capture cannot describe (UnsupportedDrawError) or any
other failure makes save_png return False: the poster is then drawn by
matplotlib as without the extension.

Private matplotlib API: the capture renderer replaces RendererAgg's C++
renderer (_renderer, then _update_methods) to receive the glyph bitmaps of
draw_text and the draw_path calls; see _CaptureRenderer. The text context
reads FontManager._find_fonts_by_props (the font files of a text, as Agg
gets them) and checks for RendererAgg._get_font_height_metrics; a text
whose context cannot be read has none. Nothing else is private here (the
fade resampling in render.fades uses AxesImage._make_image).
"""

import io
import json
import logging
import os
import struct
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import Enum
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Literal, override

import matplotlib as mpl
import matplotlib.colors as mcolors
import numpy as np
from matplotlib.artist import Artist
from matplotlib.backend_bases import GraphicsContextBase
from matplotlib.backends import backend_agg
from matplotlib.backends.backend_agg import FigureCanvasAgg, RendererAgg
from matplotlib.collections import Collection
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.path import Path as MplPath
from matplotlib.text import Text
from matplotlib.transforms import Affine2D, Bbox, Transform
from numpy.typing import ArrayLike, NDArray

from maptoposter.render import capture_cache, capture_template, png
from maptoposter.render.capture_cache import (
    CapturedPoster,
    NativeRender,
    RenderPosterPng,
    log_render_failure,
)
from maptoposter.render.cross_template import FadeImage, MapContext, Matrix
from maptoposter.render.fades import FadeRecorder, _FadeImage
from maptoposter.render.map_geometry import FadeBlend, fade_payload
from maptoposter.render.native import NATIVE_RENDER_ENV, native_module, render_threads
from maptoposter.render.roads import SEPARATE_ROADS
from maptoposter.render.text_model import TextContext, TextSlot
from maptoposter.road_classes import ROAD_CLASSES

if TYPE_CHECKING:
    # Only used for type hints.
    from matplotlib.figure import Figure

    from maptoposter.options import RenderOptions
    from maptoposter.prepare import PreparedData
    from maptoposter.themes import Theme

logger = logging.getLogger(__name__)

# The savefig format of PosterCanvas that runs the capture.
CAPTURE_FORMAT = "mtpcapture"
LAYOUT_FORMAT = "maptoposter-layout"
# Version 2: extras_at (map layers drawn after extra records, LAYOUT.md).
# Version 3: the roads_separate geometry (--road-render separate).
LAYOUT_VERSION = 3

# Scene file (maptoposter-rs/FORMAT.md): header, record header, record tags
# and the fixed parts of the records, shared with render.capture_template.
_SCENE_MAGIC = capture_template.SCENE_MAGIC
_SCENE_VERSION = capture_template.SCENE_VERSION
_SCENE_HEADER = capture_template.SCENE_HEADER
_RECORD_HEADER = capture_template.RECORD_HEADER
_TAG_PATH, _TAG_FADE, _TAG_TEXT, _TAG_HILLSHADE = (
    capture_template.TAG_PATH, capture_template.TAG_FADE, capture_template.TAG_TEXT, capture_template.TAG_HILLSHADE
)
_PATH_FILL, _PATH_STROKE, _PATH_ANTIALIASED, _PATH_CLIP_RECT = 1, 2, 4, 8
_TEXT_CLIP_RECT, _TEXT_ANTIALIASED = capture_template.TEXT_CLIP_RECT, capture_template.TEXT_ANTIALIASED
# Path codes the renderer draws (no curves).
_DRAWN_CODES = (MplPath.MOVETO, MplPath.LINETO, MplPath.CLOSEPOLY)

CAPS: tuple[str, ...] = ("butt", "round", "projecting")
JOINS: tuple[str, ...] = ("miter", "round", "bevel")

type Json = dict[str, object]
type RGBA = tuple[float, float, float, float]
type Rect = tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class HillshadeBlend:
    """
    What a _HillshadeImage blends on an Agg canvas (the fast path), in pixels, y down.

    The region [x0, x1) x [y0, y1); u and v are the fractional grid column of
    each region column and grid row of each region row (top row first), as
    the native renderer's hillshade blend takes them.
    """

    x0: int
    y0: int
    x1: int
    y1: int
    alpha: NDArray[np.float32]
    u: NDArray[np.float64]
    v: NDArray[np.float64]
    rgb: tuple[int, int, int]


class HillshadeRecorder:
    """
    An Agg renderer that records the hillshade instead of blending it (_CaptureRenderer).

    A _HillshadeImage drawn on it hands its HillshadeBlend to record_hillshade; it never touches the pixel buffer.
    """

    def record_hillshade(self, shade: HillshadeBlend) -> None:
        raise NotImplementedError


class UnsupportedDrawError(Exception):
    """A drawing call that the native renderer does not draw: the poster is drawn by matplotlib."""


@cache
def _native_render_poster_png() -> RenderPosterPng | None:
    """maptoposter_native.render_poster_png, or None (no extension, MAPTOPOSTER_NATIVE=0, or an older build)."""
    native = native_module()
    if native is None:
        return None
    render: RenderPosterPng | None = getattr(native, "render_poster_png", None)
    return render


@dataclass(frozen=True, slots=True)
class MapLayer:
    """A map collection the renderer rebuilds from the bundle: its label and LAYOUT.md geometry."""

    label: str
    geometry: Json
    # Paths the collection must have, or None to not check.
    paths: int | None = None


def _nothing_to_fill() -> None:
    pass


@dataclass(slots=True)
class NativeMap:
    """
    The bundle file and the map collections of one poster, by the identity of their path lists.

    The road and line collections may have stand-in paths (defer_paths of
    render.roads and render.areas): fill_paths gives them their real paths,
    for a poster drawn by matplotlib after all.
    """

    bundle_path: str
    fill_paths: Callable[[], None] = _nothing_to_fill
    layers: dict[int, MapLayer] = field(default_factory=dict)
    # Other collections (the --topo contours, the --gpx routes), drawn as PATH extra records, one per path.
    path_records: set[int] = field(default_factory=set)
    # The role (render.text_content.ROLE_*) of each poster text, by its identity (for the text context).
    text_roles: dict[int, str] = field(default_factory=dict)
    # The capture_cache key of the poster: capture_png writes its capture to the cache. None: not cached.
    capture_key: str | None = None
    # The last Capture of this map (captured_poster), with its contexts: for the x-template (render.poster).
    capture: Capture | None = None
    # Called with the capture once the poster is captured, while it renders (save_png, or
    # NativeJob.after_capture of render.poster): the capture template. Must not raise.
    on_capture: Callable[[CapturedPoster], None] | None = None
    # The collections and texts, kept alive so that their ids stay unique.
    _artists: list[Artist] = field(default_factory=list)

    def add(self, collection: Collection, layer: MapLayer) -> None:
        self.layers[id(collection.get_paths())] = layer
        self._artists.append(collection)

    def add_path_records(self, collection: Collection) -> None:
        self.path_records.add(id(collection.get_paths()))
        self._artists.append(collection)

    def add_text(self, text: Text, role: str) -> None:
        self.text_roles[id(text)] = role
        self._artists.append(text)


def ineligible_reason(prepared: PreparedData, theme: Theme, options: RenderOptions) -> str | None:
    """Why the poster is drawn by matplotlib rather than the native renderer, or None if it is eligible."""
    if os.environ.get(NATIVE_RENDER_ENV) == "0":
        return f"{NATIVE_RENDER_ENV}=0"
    if _native_render_poster_png() is None:
        if native_module() is None:
            return "native extension not installed (or MAPTOPOSTER_NATIVE=0)"
        return "native extension without render_poster_png (rebuild it)"
    if options.output_format.lower() != "png":
        return f"format {options.output_format}"
    if mcolors.to_rgba(theme["bg"])[3] != 1.0:
        return "theme background is not opaque"
    bundle_path = prepared.get("bundle_path")
    if bundle_path is None:
        return "the prepared data is not in a bundle file (not cached)"
    if not Path(bundle_path).is_file():
        return f"bundle file {bundle_path} is missing"
    return None


def native_map(
    prepared: PreparedData,
    road_twins: str,
    polygons: Sequence[tuple[str, Collection]],
    roads: Sequence[tuple[str, Collection]],
    lines: Sequence[tuple[str, Collection]],
    fill_paths: Callable[[], None] = _nothing_to_fill,
    others: Sequence[Collection] = (),
) -> NativeMap:
    """
    The NativeMap of the collections that render_poster added (render.areas, render.roads, render.terrain).

    fill_paths gives stand-in road and line paths their real paths (NativeMap).
    roads are (road class, collection) of --road-render combined, or
    (SEPARATE_ROADS, collection) of --road-render separate.
    others (the --topo contours) are drawn from their own paths (PATH extra records).
    """
    bundle_path = prepared.get("bundle_path")
    if bundle_path is None:
        raise ValueError("the prepared data has no bundle file")
    native = NativeMap(bundle_path, fill_paths)
    for name, collection in polygons:
        native.add(collection, MapLayer(name, {"kind": "polygons", "layer": name}))
    for road_class, collection in roads:
        if road_class == SEPARATE_ROADS:
            # --road-render separate: one path per edge, with the style of its class.
            native.add(collection, MapLayer("roads separate", {"kind": "roads_separate", "twins": road_twins}, paths=1))
            continue
        native.add(collection, MapLayer(
            f"roads {road_class}",
            {"kind": "roads", "road_class": ROAD_CLASSES.index(road_class), "twins": road_twins},
            paths=1,
        ))
    for name, collection in lines:
        native.add(collection, MapLayer(name, {"kind": "lines", "layer": name}))
    for collection in others:
        native.add_path_records(collection)
    return native


@dataclass(frozen=True, slots=True)
class Capture:
    """What the poster draws, for render_poster_png: the layout JSON and the extra records (scene bytes)."""

    width: int
    height: int
    layout: Json
    extras: bytes
    # What render.text_model needs to make the TEXT records of extras again; None if it could not be read.
    text_context: TextContext | None = None
    # What render.cross_template needs to make the capture of another map; None if it could not be read.
    map_context: MapContext | None = None


# --- Capture ----------------------------------------------------------------


def _rgba(values: ArrayLike) -> RGBA:
    r, g, b, a = (float(v) for v in np.asarray(values, dtype=np.float64).ravel()[:4])
    return (r, g, b, a)


def _rc_int(value: object) -> int | None:
    """An integer or None rcParams value (text.kerning_factor, text.hinting_factor); raises ValueError for any other."""
    if value is None or (isinstance(value, int) and not isinstance(value, bool)):
        return value
    raise ValueError(f"rcParams value {value!r} is not an integer")


def _face(rgb_face: ArrayLike | None, gc: GraphicsContextBase) -> RGBA | None:
    """Fill color as Agg uses it: a 3-tuple or a forced alpha takes the gc alpha."""
    if rgb_face is None:
        return None
    values = np.asarray(rgb_face, dtype=np.float64).ravel()
    if len(values) == 3 or gc.get_forced_alpha():
        return (float(values[0]), float(values[1]), float(values[2]), float(gc.get_alpha()))
    return _rgba(values)


def _matrix(transform: Transform) -> list[float]:
    """matplotlib affine [a, b, c, d, e, f] of a transform's matrix [[a, c, e], [b, d, f], [0, 0, 1]]."""
    m = np.asarray(transform.get_matrix(), dtype=np.float64)
    return [float(m[0, 0]), float(m[1, 0]), float(m[0, 1]), float(m[1, 1]), float(m[0, 2]), float(m[1, 2])]


def _uniform(name: str, rows: NDArray[np.generic]) -> None:
    """Raise unless every row of a per-path property is the same (one style per layer)."""
    if len(rows) > 1 and not (rows == rows[:1]).all():
        raise UnsupportedDrawError(f"per-path {name} differ inside one collection")


def _solid(dashes: tuple[float | None, ArrayLike | None]) -> None:
    if dashes[1] is not None:
        raise UnsupportedDrawError("dashed strokes are not supported")


_string = capture_template.pack_string


@dataclass(slots=True)
class _Text:
    """The TEXT record of the draw_text in progress: its header and its glyphs."""

    header: bytes
    color: RGBA
    glyphs: list[bytes] = field(default_factory=list)


class _CaptureAgg:
    """Stands in for RendererAgg's C++ renderer (_renderer): hands the calls to the capture; nothing is drawn."""

    def __init__(self, capture: _CaptureRenderer) -> None:
        self._capture = capture

    def __getattr__(self, name: str) -> Callable[..., None]:
        # RendererAgg binds the C++ methods at init (_update_methods): fail when called.
        def unsupported(*_args: object, **_kwargs: object) -> None:
            raise UnsupportedDrawError(f"renderer call {name!r} is not supported")
        return unsupported

    def draw_path(self, gc: GraphicsContextBase, path: MplPath, transform: Transform, rgbFace: ArrayLike | None = None) -> None:
        self._capture.path(gc, path, transform, rgbFace)

    def draw_path_collection(
        self, gc: GraphicsContextBase, master_transform: Transform, paths: Sequence[MplPath], all_transforms: ArrayLike,
        offsets: ArrayLike, offset_trans: Transform, facecolors: ArrayLike, edgecolors: ArrayLike, linewidths: ArrayLike,
        linestyles: Sequence[tuple[float | None, ArrayLike | None]], antialiaseds: ArrayLike, urls: object,
        offset_position: object, *, hatchcolors: object = None,
    ) -> None:
        self._capture.path_collection(
            gc, master_transform, paths, all_transforms, offsets, offset_trans, facecolors, edgecolors, linewidths,
            linestyles, antialiaseds,
        )

    def draw_text_image(self, image: ArrayLike, x: int, y: int, angle: float, gc: GraphicsContextBase) -> None:
        self._capture.glyph(image, x, y, angle, gc)


class _CaptureRenderer(RendererAgg, FadeRecorder, HillshadeRecorder):
    """
    An Agg renderer that draws nothing and keeps every drawing call (see the module docstring).

    Its Python methods are RendererAgg's, so text layout and glyph bitmaps are
    matplotlib's own; its C++ renderer is a _CaptureAgg. Private matplotlib
    API, isolated here: RendererAgg._renderer (the C++ renderer, whose
    draw_path and draw_text_image RendererAgg's draw_path and draw_text call)
    and RendererAgg._update_methods (binds draw_path_collection, draw_markers,
    draw_image, ... of _renderer). test_native_poster.py checks both.
    """

    def __init__(self, width: int, height: int, dpi: float, native: NativeMap) -> None:
        # A 1x1 C++ canvas (not the full size), replaced below: RendererAgg's
        # other attributes are set as matplotlib sets them.
        # RendererAgg's methods have no type hints: bound to typed names before the calls.
        init: Callable[[int, int, float], None] = super().__init__
        init(1, 1, dpi)
        self.width, self.height = width, height
        self.bbox.set_points(np.array([[0.0, 0.0], [float(width), float(height)]]))
        self._renderer = _CaptureAgg(self)
        update_methods: Callable[[], None] = getattr(self, "_update_methods")  # noqa: B009 - private matplotlib method, not in the stubs
        update_methods()
        self._native = native
        self._canvas = (width, height)
        self.layers: list[Json] = []
        self._extras: list[bytes] = []
        # For each extra record: the map layers drawn before it (LAYOUT.md extras_at).
        self.extras_at: list[int] = []
        self._text: _Text | None = None
        # The text context of each TEXT record, in order (None: not read, see _text_slot).
        self.text_slots: list[TextSlot | None] = []

    # --- RendererAgg methods that touch the pixel buffer: not supported -----

    @override
    def buffer_rgba(self) -> memoryview:
        raise UnsupportedDrawError("direct pixel buffer access")

    @override
    def draw_mathtext(self, gc: GraphicsContextBase, x: float, y: float, s: str, prop: FontProperties, angle: float) -> None:
        raise UnsupportedDrawError(f"mathtext {s!r}")

    @override
    def draw_tex(self, gc: GraphicsContextBase, x: float, y: float, s: str, prop: FontProperties, angle: float, *,
                 mtext: Text | None = None) -> None:
        raise UnsupportedDrawError(f"TeX text {s!r}")

    @override
    def start_filter(self) -> None:
        raise UnsupportedDrawError("agg filters")

    @override
    def restore_region(self, region: object, bbox: object = None, xy: object = None) -> None:
        raise UnsupportedDrawError("restore_region")

    # --- Drawing calls --------------------------------------------------------

    def _flip(self) -> Affine2D:
        """Agg's y flip of paths: display coordinates (y up) to pixel rows (y down), by the integer height."""
        return Affine2D().scale(1.0, -1.0).translate(0.0, self._canvas[1])

    def _px(self, points: float) -> float:
        return points * float(self.dpi) / 72.0

    def _clip_rect(self, gc: GraphicsContextBase) -> Rect | None:
        bbox = gc.get_clip_rectangle()
        if bbox is None:
            return None
        x0, y0, x1, y1 = (float(v) for v in bbox.extents)
        height = self._canvas[1]
        return (x0, height - y1, x1, height - y0)

    def _check_gc(self, gc: GraphicsContextBase) -> None:
        if gc.get_hatch() is not None:
            raise UnsupportedDrawError("hatches are not supported")
        if gc.get_sketch_params() is not None:
            raise UnsupportedDrawError("sketch params are not supported")
        if gc.get_clip_path()[0] is not None:
            raise UnsupportedDrawError("clip paths are not supported")
        if self._text is not None:
            raise UnsupportedDrawError("path drawn inside draw_text (text boxes)")

    def _extra(self, tag: int, payload: bytes) -> None:
        self._extras.append(_RECORD_HEADER.pack(tag, 0, 0, len(payload)) + payload)
        self.extras_at.append(len(self.layers))

    def _style(self, gc: GraphicsContextBase, transform: Transform, fill: RGBA | None, stroke: RGBA,
               linewidth_pt: float, antialiased: bool, source: str) -> Json:
        """The LAYOUT.md style keys of a map layer."""
        return {
            "source": source,
            "affine": _matrix(transform + self._flip()),
            "fill": list(fill) if fill is not None else None,
            "stroke": list(stroke) if linewidth_pt != 0 else None,
            "stroke_width": self._px(linewidth_pt),
            "cap": gc.get_capstyle(),
            "join": gc.get_joinstyle(),
            "antialiased": antialiased,
            "clip_rect": None if (clip := self._clip_rect(gc)) is None else list(clip),
            "snap": gc.get_snap(),
            "simplify": False,
        }

    def path(self, gc: GraphicsContextBase, path: MplPath, transform: Transform, rgb_face: ArrayLike | None) -> None:
        """A draw_path call: a layout layer before the extra records start, else a PATH record."""
        self._check_gc(gc)
        dashes = gc.get_dashes()
        _solid(dashes)
        fill = _face(rgb_face, gc)
        stroke = _rgba(gc.get_rgb())
        linewidth = float(gc.get_linewidth())
        antialiased = bool(gc.get_antialiased())
        # As Agg's draw_path: stroke-only paths are clipped to the canvas and may be simplified.
        clip = fill is None
        simplify = bool(path.should_simplify and clip)
        if not self._extras:
            if simplify:
                raise UnsupportedDrawError("a simplified map path is not supported")
            codes = None if path.codes is None else [int(c) for c in np.asarray(path.codes, dtype=np.uint8)]
            vertices = [[float(x), float(y)] for x, y in np.asarray(path.vertices, dtype=np.float64)]
            self.layers.append({
                "label": f"path {len(self.layers)}",
                "geometry": {"kind": "path", "vertices": vertices, "codes": codes},
                **self._style(gc, transform, fill, stroke, linewidth, antialiased, "draw_path"),
            })
            return
        self._path_record(path, transform, fill, stroke, linewidth, antialiased, gc, simplify)

    def _path_record(self, path: MplPath, transform: Transform, fill: RGBA | None, stroke: RGBA, linewidth_pt: float,
                     antialiased: bool, gc: GraphicsContextBase, simplify: bool) -> None:
        """A PATH record: the path cleaned as Agg cleans it (matplotlib's Path.cleaned), with its style."""
        width, height = self._canvas
        stroke_width = self._px(linewidth_pt)
        # As Agg: stroke-only paths are clipped to the canvas.
        clip = fill is None
        cleaned = path.cleaned(
            transform + self._flip(), remove_nans=True, clip=(0.0, 0.0, float(width), float(height)) if clip else None,
            simplify=simplify, curves=True, stroke_width=stroke_width, snap=gc.get_snap(),
        )
        codes_all = np.asarray(cleaned.codes, dtype=np.uint8)
        keep = codes_all != MplPath.STOP
        codes = codes_all[keep]
        if not np.isin(codes, _DRAWN_CODES).all():
            raise UnsupportedDrawError("curves are not supported")
        xy = np.ascontiguousarray(np.asarray(cleaned.vertices, dtype="<f8")[keep])
        clip_rect = self._clip_rect(gc)
        flags = ((_PATH_FILL if fill is not None else 0) | (_PATH_STROKE if linewidth_pt != 0 else 0)
                 | (_PATH_ANTIALIASED if antialiased else 0) | (_PATH_CLIP_RECT if clip_rect is not None else 0))
        payload = b"".join((
            capture_template.PATH_HEAD.pack(flags, CAPS.index(gc.get_capstyle()), JOINS.index(gc.get_joinstyle()), 0,
                                            len(np.asarray(path.vertices))),
            capture_template.PATH_STYLE.pack(*(fill or (0.0,) * 4), *stroke, stroke_width, *(clip_rect or (0.0,) * 4), 0.0, 0),
            struct.pack("<I", len(codes)), xy.tobytes(), codes.tobytes(),
        ))
        self._extra(_TAG_PATH, payload)

    def path_collection(
        self, gc: GraphicsContextBase, master_transform: Transform, paths: Sequence[MplPath], all_transforms: ArrayLike,
        offsets: ArrayLike, offset_trans: Transform, facecolors: ArrayLike, edgecolors: ArrayLike, linewidths: ArrayLike,
        linestyles: Sequence[tuple[float | None, ArrayLike | None]], antialiaseds: ArrayLike,
    ) -> None:
        """A draw_path_collection call: a map layer of the NativeMap, drawn with one style."""
        faces = np.asarray(facecolors, dtype=np.float64).reshape(-1, 4)
        edges = np.asarray(edgecolors, dtype=np.float64).reshape(-1, 4)
        if not paths or not (len(faces) or len(edges)):
            return  # Agg draws nothing.
        self._check_gc(gc)
        if id(paths) in self._native.path_records:
            self._path_records(
                gc, master_transform, paths, all_transforms, offsets, offset_trans, faces, edges, linewidths, linestyles,
                antialiaseds,
            )
            return
        layer = self._native.layers.get(id(paths))
        if layer is None:
            raise UnsupportedDrawError("a path collection that is not a map layer")
        if layer.paths is not None and len(paths) != layer.paths:
            raise UnsupportedDrawError(f"map layer {layer.label}: {len(paths)} paths, the bundle has {layer.paths}")
        if gc.get_forced_alpha():
            raise UnsupportedDrawError("path collection with a forced alpha")
        transforms = np.asarray(all_transforms, dtype=np.float64).reshape(-1, 3, 3)
        offset_xy = np.asarray(offsets, dtype=np.float64).reshape(-1, 2)
        widths = np.asarray(linewidths, dtype=np.float64).ravel()
        aas = np.asarray(antialiaseds).ravel()
        if len(transforms):
            raise UnsupportedDrawError("per-path transforms are not supported")
        geometry = layer.geometry
        uniform: list[tuple[str, NDArray[np.generic]]] = [("offsets", offset_xy), ("face colors", faces), ("antialiasing", aas)]
        if geometry["kind"] == "roads_separate":
            geometry = {**geometry, **self._road_class_strokes(faces, edges, widths)}
        else:
            uniform += [("edge colors", edges), ("line widths", widths)]
        for name, rows in uniform:
            _uniform(name, rows)
        for dash in linestyles:
            _solid(dash)
        # Path 0 of Agg's expansion (_draw_path_collection_generic): every path has this style.
        transform: Transform = master_transform
        if len(offset_xy):
            xo, yo = offset_trans.transform(offset_xy[0])
            transform = transform + Affine2D().translate(float(xo), float(yo))
        fill = _rgba(faces[0]) if len(faces) else None
        if len(edges):
            stroke = _rgba(edges[0])
            linewidth = float(widths[0]) if len(widths) else float(gc.get_linewidth())
            if not linestyles:
                _solid(gc.get_dashes())
        else:
            # No edge colors: Agg draws no stroke.
            stroke, linewidth = _rgba(gc.get_rgb()), 0.0
        antialiased = bool(aas[0]) if len(aas) else bool(gc.get_antialiased())
        self.layers.append({
            "label": layer.label,
            "geometry": geometry,
            **self._style(gc, transform, fill, stroke, linewidth, antialiased, "draw_path_collection"),
        })

    def _road_class_strokes(self, faces: NDArray[np.float64], edges: NDArray[np.float64], widths: NDArray[np.float64]) -> Json:
        """
        The LAYOUT.md roads_separate keys of the stand-in collection (render.roads, defer_paths).

        It has one edge color and line width per road class (ROAD_CLASSES
        order): edge i of the poster gets those of its class, as Agg's
        _draw_path_collection_generic gives path i those of row i of the
        real collection.
        """
        if len(faces):
            raise UnsupportedDrawError("separate roads with a fill")
        if len(edges) != len(ROAD_CLASSES) or len(widths) != len(ROAD_CLASSES):
            raise UnsupportedDrawError("separate roads without one edge color and line width per road class")
        return {
            "strokes": [list(_rgba(edge)) if float(width) != 0 else None for edge, width in zip(edges, widths, strict=True)],
            "stroke_widths": [self._px(float(width)) for width in widths],
        }

    def _path_records(
        self, gc: GraphicsContextBase, master_transform: Transform, paths: Sequence[MplPath], all_transforms: ArrayLike,
        offsets: ArrayLike, offset_trans: Transform, faces: NDArray[np.float64], edges: NDArray[np.float64],
        linewidths: ArrayLike, linestyles: Sequence[tuple[float | None, ArrayLike | None]], antialiaseds: ArrayLike,
    ) -> None:
        """
        A draw_path_collection call of NativeMap.path_records: one PATH record per path.

        Path i has the style of Agg's _draw_path_collection_generic: face,
        edge, line width, dashes and antialiasing i modulo their counts; no
        simplification (as Agg for a collection).
        """
        widths = np.asarray(linewidths, dtype=np.float64).ravel()
        aas = np.asarray(antialiaseds).ravel()
        if len(np.asarray(all_transforms).reshape(-1)):
            raise UnsupportedDrawError("per-path transforms are not supported")
        offset_xy = np.asarray(offsets, dtype=np.float64).reshape(-1, 2)
        if len(offset_xy) > len(paths):
            raise UnsupportedDrawError("more offsets than paths in a path collection")
        _uniform("offsets", offset_xy)
        transform: Transform = master_transform
        if len(offset_xy):
            xo, yo = offset_trans.transform(offset_xy[0])
            transform = transform + Affine2D().translate(float(xo), float(yo))
        if gc.get_forced_alpha():
            raise UnsupportedDrawError("path collection with a forced alpha")
        if len(edges) and not len(widths):
            raise UnsupportedDrawError("path collection with edge colors and no line widths")
        if not len(aas):
            raise UnsupportedDrawError("path collection without antialiasing flags")
        if not linestyles:
            _solid(gc.get_dashes())
        for i, path in enumerate(paths):
            if not len(np.asarray(path.vertices)):
                continue  # Agg draws nothing.
            fill = _rgba(faces[i % len(faces)]) if len(faces) else None
            if len(edges):
                stroke, linewidth = _rgba(edges[i % len(edges)]), float(widths[i % len(widths)])
                if linestyles:
                    _solid(linestyles[i % len(linestyles)])
            else:
                # No edge colors: Agg draws no stroke.
                stroke, linewidth = _rgba(gc.get_rgb()), 0.0
            self._path_record(path, transform, fill, stroke, linewidth, bool(aas[i % len(aas)]), gc, simplify=False)

    @override
    def draw_text(self, gc: GraphicsContextBase, x: float, y: float, s: str, prop: FontProperties, angle: float,
                  ismath: bool | Literal["TeX"] = False, mtext: Text | None = None) -> None:
        """RendererAgg.draw_text, its glyph bitmaps kept as one TEXT record."""
        if ismath:
            raise UnsupportedDrawError(f"mathtext/TeX text {s!r}")
        if angle != 0:
            raise UnsupportedDrawError("rotated text")
        if self._text is not None:
            raise UnsupportedDrawError("nested draw_text")
        self._check_gc(gc)
        size_pt = float(prop.get_size_in_points())
        color = _rgba(gc.get_rgb())
        clip_rect = self._clip_rect(gc)
        flags = (_TEXT_CLIP_RECT if clip_rect is not None else 0) | (_TEXT_ANTIALIASED if gc.get_antialiased() else 0)
        anchor_y = float(y) if self.flipy() else float(self.height) - float(y)
        header = b"".join((
            capture_template.TEXT_HEAD.pack(flags, size_pt, size_pt * self.dpi / 72.0, 0.0, float(x), anchor_y, *color,
                                            *(clip_rect or (0.0,) * 4)),
            _string(s), _string(str(prop.get_file() or "")),
        ))
        self._text = _Text(header, color)
        try:
            draw_text: Callable[..., None] = super().draw_text
            draw_text(gc, x, y, s, prop, angle, ismath, mtext)
            text = self._text
        finally:
            self._text = None
        self._extra(_TAG_TEXT, text.header + struct.pack("<I", len(text.glyphs)) + b"".join(text.glyphs))
        self.text_slots.append(self._text_slot(gc, s, prop, mtext))

    def _text_slot(self, gc: GraphicsContextBase, s: str, prop: FontProperties, mtext: Text | None) -> TextSlot | None:
        """
        The text context of the draw_text call just recorded, as Text.draw and RendererAgg.draw_text read it.

        None if the call has no Text (a line of a multi-line text) or if
        anything cannot be read (debug log): render.text_model then does not
        make that record.
        """
        if mtext is None:
            return None
        try:
            # Text.draw: the anchor in display coordinates.
            anchor_x, anchor_y = (float(v) for v in mtext.get_transform().transform(mtext.get_unitless_position()))
            # RendererAgg._prepare_font: get_font of these files, which it resolves with os.path.realpath.
            find_fonts: Callable[[FontProperties], Sequence[str]] = getattr(fontManager, "_find_fonts_by_props")  # noqa: B009 - private matplotlib method, not in the stubs
            fonts = tuple(
                (os.path.realpath(font), int(getattr(font, "face_index", 0))) for font in find_fonts(prop)
            )
            linespacing = mtext.get_linespacing()
            features: object = getattr(mtext, "get_fontfeatures", lambda: None)()
            language: object = getattr(mtext, "get_language", lambda: None)()
            return TextSlot(
                role=self._native.text_roles.get(id(mtext)),
                text=s,
                anchor=(anchor_x, anchor_y),
                ha=str(mtext.get_horizontalalignment()),
                va=str(mtext.get_verticalalignment()),
                rotation=float(mtext.get_rotation()),
                rotation_mode=str(mtext.get_rotation_mode()),
                linespacing=linespacing if isinstance(linespacing, str) else float(linespacing),
                usetex=bool(mtext.get_usetex()),
                wrap=bool(mtext.get_wrap()),
                path_effects=bool(mtext.get_path_effects()),
                bbox_patch=mtext.get_bbox_patch() is not None,
                shaping=features is not None or language is not None,
                fonts=fonts,
                font_file=str(prop.get_file() or ""),
                size_pt=float(prop.get_size_in_points()),
                color=_rgba(gc.get_rgb()),
                clip_rect=self._clip_rect(gc),
                antialiased=bool(gc.get_antialiased()),
            )
        except Exception as e:  # noqa: BLE001 - the context is optional: the record stays, without its context.
            logger.debug("Text context of %r not read: %s", s, e)
            return None

    def text_context(self, figure_dpi: float) -> TextContext | None:
        """The text context of the TEXT records (Capture.text_context), or None if it cannot be read (debug log)."""
        try:
            rc = mpl.rcParams
            # The FreeType load flags of text.hinting (an ft2font.LoadFlags enum, or an int).
            load_flags: int | None = None
            try:
                hinting_flag: Callable[[], object] = backend_agg.get_hinting_flag
                flag = hinting_flag()
                value = flag.value if isinstance(flag, Enum) else flag
                if isinstance(value, int) and not isinstance(value, bool):
                    load_flags = value
            except (AttributeError, KeyError, TypeError, ValueError):
                pass  # A text.hinting value (or a backend) the model does not know: load_flags stays None.
            hinting: object = rc.get("text.hinting")
            hinting_factor: object = rc.get("text.hinting_factor")
            hinting_factor_default: object = mpl.rcParamsDefault.get("text.hinting_factor")
            kerning_factor: object = rc.get("text.kerning_factor")
            return TextContext(
                dpi=float(self.dpi),
                figure_dpi=figure_dpi,
                height=int(self.height),
                flipy=bool(self.flipy()),
                hinting=hinting if isinstance(hinting, str | bool) else None,
                load_flags=load_flags,
                hinting_factor=_rc_int(hinting_factor),
                hinting_factor_default=_rc_int(hinting_factor_default),
                kerning_factor=_rc_int(kerning_factor),
                enable_last_resort=bool(rc.get("font.enable_last_resort", False)),
                # The Last Resort fallback font of font_manager._get_font.
                last_resort_path=os.path.realpath(os.path.join(mpl.get_data_path(), "fonts", "ttf", "LastResortHE-Regular.ttf")),
                font_height_metrics=hasattr(self, "_get_font_height_metrics"),
                slots=tuple(self.text_slots),
            )
        except Exception as e:  # noqa: BLE001 - the context is optional: the capture stays, without it.
            logger.debug("Text context not read: %s", e)
            return None

    def glyph(self, image: ArrayLike, x: int, y: int, angle: float, gc: GraphicsContextBase) -> None:
        """A draw_text_image call (one glyph bitmap) of the draw_text in progress."""
        text = self._text
        if text is None:
            raise UnsupportedDrawError("glyph image drawn outside draw_text")
        if angle != 0:
            raise UnsupportedDrawError("rotated glyph")
        if _rgba(gc.get_rgb()) != text.color:
            raise UnsupportedDrawError("glyph color differs from its text color")
        mask = np.ascontiguousarray(image, dtype=np.uint8)
        if mask.size:  # Spaces come as empty bitmaps.
            height, width = mask.shape
            # Agg blends the bitmap rows [y - h, y) (y down) from column x.
            text.glyphs.append(struct.pack("<iiII", int(x), int(y) - height, width, height) + mask.tobytes())

    @override
    def record_hillshade(self, shade: HillshadeBlend) -> None:
        """A _HillshadeImage: one HILLSHADE record."""
        ny, nx = shade.alpha.shape
        payload = b"".join((
            struct.pack("<B3x4i3BxII", 0, shade.x0, shade.y0, shade.x1, shade.y1, *shade.rgb, nx, ny),
            np.ascontiguousarray(shade.alpha, dtype="<f4").tobytes(),
            np.ascontiguousarray(shade.u, dtype="<f8").tobytes(),
            np.ascontiguousarray(shade.v, dtype="<f8").tobytes(),
        ))
        self._extra(_TAG_HILLSHADE, payload)

    @override
    def record_fade(self, fade: FadeBlend) -> None:
        """A _FadeImage: one FADE record."""
        self._extra(_TAG_FADE, fade_payload(fade))

    def scene(self) -> bytes:
        """The extra records as a scene file (FORMAT.md, float64 coordinates)."""
        width, height = self._canvas
        header = _SCENE_HEADER.pack(_SCENE_MAGIC, _SCENE_VERSION, 8, width, height, self.dpi, 1, len(self._extras))
        return b"".join((header, _string("extras"), *self._extras))


class PosterCanvas(FigureCanvasAgg):
    """
    The poster canvas: FigureCanvasAgg, plus the capture format of the native renderer.

    fig.savefig(sink, format=CAPTURE_FORMAT, native=..., facecolor=..., bbox_inches=..., dpi=...)
    draws the figure on a _CaptureRenderer of the saved (cropped) canvas
    and stores the Capture in sink (a _CaptureSink). The other formats are
    FigureCanvasAgg's.
    """

    def print_mtpcapture(
        self, filename_or_obj: object, *, native: NativeMap, bbox_inches_restore: tuple[Bbox, object] | None = None,
        **_kwargs: object,
    ) -> None:
        if not isinstance(filename_or_obj, _CaptureSink):
            raise TypeError("the capture format writes to a _CaptureSink")
        figure = self.figure
        width, height = self.get_width_height(physical=True)  # As FigureCanvasAgg.get_renderer.
        renderer = _CaptureRenderer(width, height, float(figure.dpi), native)
        figure.draw(renderer)
        layout: Json = {
            "format": LAYOUT_FORMAT,
            "version": LAYOUT_VERSION,
            "width": width,
            "height": height,
            "dpi": float(figure.dpi),
            "layers": renderer.layers,
            "extras_at": renderer.extras_at,
            "bundle": native.bundle_path,
        }
        if bbox_inches_restore is not None:
            layout["crop_inches"] = [float(v) for v in bbox_inches_restore[0].extents]
        filename_or_obj.capture = Capture(
            width, height, layout, renderer.scene(), renderer.text_context(float(figure.dpi)), _map_context(figure, renderer)
        )


def _matrix3(transform: Transform) -> Matrix:
    m = [[float(v) for v in row] for row in np.asarray(transform.get_matrix(), dtype=np.float64)]
    if len(m) != 3 or any(len(row) != 3 for row in m):
        raise ValueError("not a 3x3 matrix")
    return ((m[0][0], m[0][1], m[0][2]), (m[1][0], m[1][1], m[1][2]), (m[2][0], m[2][1], m[2][2]))


def _extents(bbox: Bbox) -> Rect:
    x0, y0, x1, y1 = (float(v) for v in bbox.extents)
    return (x0, y0, x1, y1)


def _map_context(figure: Figure, renderer: _CaptureRenderer) -> MapContext | None:
    """
    What render.cross_template needs from this capture (MapContext), read from matplotlib after the draw.

    None if the figure is not one map axes or anything cannot be read (debug log).
    """
    try:
        (ax,) = figure.axes
        corners = figure.transFigure.transform([[0.0, 0.0], [1.0, 1.0]])
        fades: list[FadeImage] = []
        for image in ax.images:
            clip_box = image.get_clip_box()
            array = np.asarray(image.get_array())
            left, right, bottom, top = (float(v) for v in image.get_extent())
            resample = image.get_resample()
            alpha = image.get_alpha()
            fades.append(FadeImage(
                extent=(left, right, bottom, top),
                interpolation=str(image.get_interpolation()),
                resample=None if resample is None else bool(resample),
                filternorm=bool(image.get_filternorm()),
                filterrad=float(image.get_filterrad()),
                origin=str(image.origin),
                alpha=None if alpha is None else float(alpha),
                clip_box=None if clip_box is None else _extents(clip_box),
                clip_on=bool(image.get_clip_on()),
                clip_path=image.get_clip_path() is not None,
                fast=isinstance(image, _FadeImage),
                shape=tuple(int(n) for n in array.shape),
                dtype=str(array.dtype),
            ))
        x0, x1 = (float(v) for v in ax.get_xlim())
        y0, y1 = (float(v) for v in ax.get_ylim())
        return MapContext(
            xlim=(x0, x1),
            ylim=(y0, y1),
            trans_axes=_matrix3(ax.transAxes),
            trans_data=_matrix3(ax.transData),
            flip=_matrix3(renderer._flip()),
            figure_box=(float(corners[0, 0]), float(corners[0, 1]), float(corners[1, 0]), float(corners[1, 1])),
            fades=tuple(fades),
        )
    except Exception as e:  # noqa: BLE001 - the context is optional: the capture stays, without it.
        logger.debug("Map context not read: %s", e)
        return None


class _CaptureSink(io.BytesIO):
    """The 'file' of a capture save: receives the Capture (nothing is written to it)."""

    capture: Capture | None = None


def capture(fig: Figure, facecolor: str, dpi: int, native: NativeMap) -> Capture:
    """
    The Capture of the PNG that png._save_png_rgb would write for fig at dpi.

    The crop is that of _save_poster: the tight bbox padded by 0.05 in,
    measured with a capture renderer (no full-size Agg canvas is made).
    Raises UnsupportedDrawError for a drawing the native renderer does not draw.
    """
    if not isinstance(fig.canvas, PosterCanvas):
        raise UnsupportedDrawError("the figure canvas is not a PosterCanvas")
    fig.set_dpi(dpi)
    # The renderer of fig.get_tightbbox() without one (FigureCanvasAgg.get_renderer), without its pixel buffer.
    width, height = fig.canvas.get_width_height(physical=True)
    bbox = fig.get_tightbbox(_CaptureRenderer(width, height, float(fig.dpi), native)).padded(0.05)
    sink = _CaptureSink()
    fig.savefig(sink, format=CAPTURE_FORMAT, native=native, facecolor=facecolor, bbox_inches=bbox, dpi=dpi)
    if sink.capture is None:
        raise RuntimeError("the capture save stored nothing")
    # The canvas png._save_png_rgb would check against (its rounding of the crop).
    expected = (int(bbox.width * dpi + 1e-8), int(bbox.height * dpi + 1e-8))
    if (sink.capture.width, sink.capture.height) != expected:
        raise RuntimeError(f"captured canvas {sink.capture.width}x{sink.capture.height}, expected {expected}")
    return sink.capture


def captured_poster(fig: Figure, facecolor: str, dpi: int, native: NativeMap) -> CapturedPoster:
    """The CapturedPoster of fig (capture, as JSON and with the PNG Software text); raises as capture."""
    result = capture(fig, facecolor, dpi, native)
    native.capture = result
    return CapturedPoster(result.width, result.height, json.dumps(result.layout), result.extras, png.png_software())


def capture_png(fig: Figure, facecolor: str, dpi: int, native: NativeMap) -> NativeRender | None:
    """
    The NativeRender of the poster PNG (see the module docstring), or None for matplotlib to draw it.

    None if the extension is not available or the poster has a drawing that
    the native renderer does not draw (debug log), or if the capture fails (warning).
    With native.capture_key, the capture is written to the capture cache.
    native.on_capture is left to the caller.
    """
    render = _native_render_poster_png()
    if render is None:
        logger.debug("Native render: extension not available; drawing with matplotlib")
        return None
    try:
        poster = captured_poster(fig, facecolor, dpi, native)
        if native.capture_key is not None:
            capture_cache.store(native.capture_key, poster)
        return NativeRender(render, native.bundle_path, poster)
    except UnsupportedDrawError as e:
        logger.debug("Native render: not supported (%s); drawing with matplotlib", e)
    except Exception as e:  # noqa: BLE001 - never lose a poster: matplotlib draws it instead.
        log_render_failure(e)
    return None


def save_png(fig: Figure, facecolor: str, output_file: str, dpi: int, native: NativeMap) -> bool:
    """
    Save the poster PNG with the native renderer (see the module docstring).

    Returns False if the poster has a drawing that the native renderer does
    not draw (debug log) or if the native render fails (warning): the caller
    then saves it with matplotlib (over a partly written file, if any).
    native.on_capture runs on this thread while the poster renders on another.
    """
    captured = capture_png(fig, facecolor, dpi, native)
    if captured is None:
        return False
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="maptoposter-render") as executor:
        rendered = executor.submit(captured.render, output_file, render_threads(), png.png_threads())
        if native.on_capture is not None:
            native.on_capture(captured.poster)
        error = rendered.exception()
    if error is not None:
        if not isinstance(error, Exception):
            raise error
        log_render_failure(error)
        return False
    captured.log_rendered()
    return True
