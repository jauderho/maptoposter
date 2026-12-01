"""
Record every drawing call of matplotlib's Agg renderer as a display list (scene_format).

SceneRecorder is a context manager. While it is active, each Agg renderer
that a FigureCanvasAgg makes gets a recording proxy in place of its C++
renderer (RendererAgg._renderer): each call is recorded, then executed, so
the same savefig also writes the normal image. Calls that the recorder does
not know raise UnrecordedDrawError (nothing is dropped silently):

- draw_path: one PathRecord.
- draw_path_collection, draw_markers: one PathRecord per path drawn, in order.
- draw_image: one ImageRecord.
- draw_text (Python level) with its glyph blits (draw_text_image): one TextRecord.
- maptoposter's _FadeImage fast path, which blends into the pixel buffer
  directly: one FadeRecord, checked against the pixels it wrote.
- Any other direct access to the pixel buffer during the draw (for example
  the --topo hillshade fast path), mathtext, TeX, agg filters, Gouraud
  triangles, quad meshes, hatches, sketch params and region copies: error.

Paths are recorded as Agg rasterizes them: transformed to pixels, y flipped
(origin top left), NaNs removed, clipped to the canvas (stroke-only paths),
snapped and simplified with Agg's own rules (Path.cleaned runs the same C++
code as Agg's draw_path).
"""

import math
from collections.abc import Buffer, Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from types import TracebackType
from typing import Self

import matplotlib.image as mimage
import numpy as np
from matplotlib.artist import Artist
from matplotlib.backend_bases import GraphicsContextBase
from matplotlib.backends.backend_agg import FigureCanvasAgg, RendererAgg
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.path import Path
from matplotlib.text import Text
from matplotlib.transforms import Affine2D, Bbox, Transform, TransformedBbox
from numpy.typing import ArrayLike, NDArray

from maptoposter.render import fades
from scene_format import (
    CAPS,
    JOINS,
    SOURCE_DRAW_PATH,
    SOURCE_MARKERS,
    SOURCE_PATH_COLLECTION,
    FadeRecord,
    Glyph,
    ImageRecord,
    PathRecord,
    Record,
    Rect,
    Scene,
    TextRecord,
)

type RGBA = tuple[float, float, float, float]
type LabelFn = Callable[[Artist], str]


class UnrecordedDrawError(RuntimeError):
    """A drawing call (or direct pixel write) the recorder does not record."""


def default_label(artist: Artist) -> str:
    """Layer label of an artist: its class and zorder, its gid if set, and the text of a Text."""
    label = f"{type(artist).__name__} z={artist.get_zorder():g}"
    if artist.get_gid():
        label += f" #{artist.get_gid()}"
    if isinstance(artist, Text):
        label += f" '{artist.get_text()[:24]}'"
    return label


def _rgba(values: ArrayLike) -> RGBA:
    r, g, b, a = (float(v) for v in np.asarray(values, dtype=np.float64).ravel()[:4])
    return (r, g, b, a)


def _face(rgb_face: ArrayLike | None, gc: GraphicsContextBase) -> RGBA | None:
    """Fill color as Agg uses it: a 3-tuple or a forced alpha takes the gc alpha."""
    if rgb_face is None:
        return None
    values = np.asarray(rgb_face, dtype=np.float64).ravel()
    if len(values) == 3 or gc.get_forced_alpha():
        return (float(values[0]), float(values[1]), float(values[2]), float(gc.get_alpha()))
    return _rgba(values)


def _update_methods(renderer: RendererAgg) -> None:
    """Rebind RendererAgg's methods taken from its C++ renderer (no type hints: bound to a typed name)."""
    update: Callable[[], None] = getattr(renderer, "_update_methods")
    update()


def agg_buffer(renderer: RendererAgg) -> NDArray[np.uint8]:
    """The RGBA pixel buffer of an Agg renderer, top row first (writable view)."""
    buffer_rgba: Callable[[], memoryview] = renderer.buffer_rgba
    return np.asarray(buffer_rgba())


def _agg_should_snap(path: Path, snap: bool | None) -> bool:
    """
    Agg's PathSnapper decision (path_converters.h): snap True/False as given;
    auto (None) snaps paths of at most 1024 vertices with only horizontal
    and vertical straight segments.
    """
    if snap is not None:
        return snap
    vertices = np.asarray(path.vertices, dtype=np.float64)
    if len(vertices) > 1024:
        return False
    codes = path.codes
    if codes is not None and np.isin(codes, (Path.CURVE3, Path.CURVE4)).any():
        return False
    steps = np.abs(np.diff(vertices, axis=0))
    return bool(((steps[:, 0] < 1e-4) | (steps[:, 1] < 1e-4)).all())


@dataclass(slots=True)
class _TextContext:
    record: TextRecord
    color: RGBA


@dataclass(slots=True)
class _Canvas:
    """The records of one Agg renderer."""

    renderer: RendererAgg
    records: list[Record] = field(default_factory=list)


class _RecordingAgg:
    """Stands in for RendererAgg._renderer (the C++ renderer): records each call, then runs it."""

    def __init__(self, inner: Buffer, canvas: _Canvas, recorder: SceneRecorder) -> None:
        self._inner = inner
        self._canvas = canvas
        self._recorder = recorder
        self._width = int(canvas.renderer.width)
        self._height = int(canvas.renderer.height)
        self._dpi = float(canvas.renderer.dpi)

    # --- Pixel buffer -------------------------------------------------------

    def __buffer__(self, flags: int, /) -> memoryview:
        if self._recorder.drawing and not self._recorder.direct_write_ok:
            raise UnrecordedDrawError(f"direct pixel buffer access during the draw (layer {self._recorder.current_layer_name!r})")
        return memoryview(self._inner)

    def __getattr__(self, name: str) -> Callable[..., None]:
        # RendererAgg binds the C++ methods at init (_update_methods): fail when called.
        def fail(*_args: object, **_kwargs: object) -> None:
            raise UnrecordedDrawError(f"renderer call {name!r} is not recorded")
        return fail

    def clear(self) -> None:
        self._canvas.records.clear()
        getattr(self._inner, "clear")()

    # --- Helpers ------------------------------------------------------------

    def _px(self, points: float) -> float:
        return points * self._dpi / 72.0

    def _flip(self) -> Affine2D:
        """Agg's y flip: display coordinates (y up) to pixel rows (y down)."""
        return Affine2D().scale(1.0, -1.0).translate(0.0, self._height)

    def _clip_rect(self, gc: GraphicsContextBase) -> Rect | None:
        bbox = gc.get_clip_rectangle()
        if bbox is None:
            return None
        x0, y0, x1, y1 = (float(v) for v in bbox.extents)
        return (x0, self._height - y1, x1, self._height - y0)

    def _clip_path(self, gc: GraphicsContextBase) -> tuple[NDArray[np.float64], NDArray[np.uint8]] | None:
        # (path, affine) of the clip path, (None, None) without one. The stubs say TransformedPath; it is a Path.
        clip_path: tuple[object, object] = gc.get_clip_path()
        tpath, affine = clip_path
        if tpath is None or affine is None:
            return None
        if not isinstance(tpath, Path) or not isinstance(affine, Transform):
            raise UnrecordedDrawError(f"clip path of type {type(tpath).__name__} is not recorded")
        cleaned = tpath.cleaned(affine + self._flip(), remove_nans=True, curves=True)
        return self._vertices_codes(cleaned)

    @staticmethod
    def _vertices_codes(path: Path) -> tuple[NDArray[np.float64], NDArray[np.uint8]]:
        codes = np.asarray(path.codes, dtype=np.uint8)
        keep = codes != Path.STOP
        return np.asarray(path.vertices, dtype=np.float64)[keep], codes[keep]

    def _check_gc(self, gc: GraphicsContextBase) -> None:
        if gc.get_hatch() is not None:
            raise UnrecordedDrawError("hatched paths are not recorded")
        if gc.get_sketch_params() is not None:
            raise UnrecordedDrawError("sketch params are not recorded")
        if self._recorder.text is not None:
            raise UnrecordedDrawError("path drawn inside draw_text (text boxes) is not recorded")

    def _path_record(
        self,
        gc: GraphicsContextBase,
        path: Path,
        transform: Transform,
        fill: RGBA | None,
        stroke_color: RGBA,
        linewidth_pt: float,
        dashes: tuple[float | None, ArrayLike | None],
        antialiased: bool,
        source: int,
        clip: bool,
        simplify: bool,
    ) -> PathRecord:
        stroke_width = self._px(linewidth_pt)
        cleaned = path.cleaned(
            transform, remove_nans=True, clip=(0.0, 0.0, float(self._width), float(self._height)) if clip else None,
            simplify=simplify, curves=True, stroke_width=stroke_width, snap=gc.get_snap(),
        )
        vertices, codes = self._vertices_codes(cleaned)
        dash_offset, dash_seq = dashes
        return PathRecord(
            vertices=vertices,
            codes=codes,
            fill=fill,
            stroke=stroke_color if linewidth_pt != 0 else None,
            stroke_width=stroke_width,
            cap=CAPS.index(gc.get_capstyle()),
            join=JOINS.index(gc.get_joinstyle()),
            antialiased=antialiased,
            dash_offset=self._px(float(dash_offset or 0.0)) if dash_seq is not None else 0.0,
            dashes=tuple(self._px(float(d)) for d in np.asarray(dash_seq, dtype=np.float64)) if dash_seq is not None else (),
            clip_rect=self._clip_rect(gc),
            clip_path=self._clip_path(gc),
            simplified=simplify,
            source=source,
            source_vertices=len(np.asarray(path.vertices)),
            layer=self._recorder.current_layer,
        )

    # --- Drawing calls ------------------------------------------------------

    def draw_path(self, gc: GraphicsContextBase, path: Path, transform: Transform, rgbFace: ArrayLike | None = None) -> None:
        self._check_gc(gc)
        fill = _face(rgbFace, gc)
        clip = fill is None
        self._canvas.records.append(self._path_record(
            gc, path, transform + self._flip(), fill, _rgba(gc.get_rgb()), gc.get_linewidth(), gc.get_dashes(),
            bool(gc.get_antialiased()), SOURCE_DRAW_PATH, clip, bool(path.should_simplify and clip),
        ))
        getattr(self._inner, "draw_path")(gc, path, transform, rgbFace)

    def draw_path_collection(
        self,
        gc: GraphicsContextBase,
        master_transform: Transform,
        paths: list[Path],
        all_transforms: ArrayLike,
        offsets: ArrayLike,
        offset_trans: Transform,
        facecolors: ArrayLike,
        edgecolors: ArrayLike,
        linewidths: ArrayLike,
        dashes: list[tuple[float | None, ArrayLike | None]],
        antialiaseds: ArrayLike,
        urls: object,
        offset_position: object,
        *,
        hatchcolors: ArrayLike | None = None,
    ) -> None:
        self._check_gc(gc)
        if gc.get_forced_alpha():
            raise UnrecordedDrawError("path collection with a forced alpha is not recorded")
        transforms = np.asarray(all_transforms, dtype=np.float64).reshape(-1, 3, 3)
        offset_xy = np.asarray(offsets, dtype=np.float64).reshape(-1, 2)
        faces = np.asarray(facecolors, dtype=np.float64).reshape(-1, 4)
        edges = np.asarray(edgecolors, dtype=np.float64).reshape(-1, 4)
        widths = np.asarray(linewidths, dtype=np.float64).ravel()
        aas = np.asarray(antialiaseds).ravel()
        n_paths, n_offsets = len(paths), len(offset_xy)
        # Same expansion as Agg's _draw_path_collection_generic.
        if n_paths and (len(faces) or len(edges)):
            flip = self._flip()
            for i in range(max(n_paths, n_offsets)):
                transform: Transform = master_transform
                if len(transforms):
                    transform = Affine2D(transforms[i % len(transforms)]) + master_transform
                if n_offsets:
                    xo, yo = offset_trans.transform(offset_xy[i % n_offsets])
                    transform = transform + Affine2D().translate(float(xo), float(yo))
                fill = _rgba(faces[i % len(faces)]) if len(faces) else None
                if len(edges):
                    stroke = _rgba(edges[i % len(edges)])
                    linewidth = float(widths[i % len(widths)]) if len(widths) else gc.get_linewidth()
                    dash = dashes[i % len(dashes)] if dashes else gc.get_dashes()
                else:
                    # No edge colors: Agg draws no stroke.
                    stroke, linewidth, dash = _rgba(gc.get_rgb()), 0.0, gc.get_dashes()
                aa = bool(aas[i % len(aas)]) if len(aas) else bool(gc.get_antialiased())
                self._canvas.records.append(self._path_record(
                    gc, paths[i % n_paths], transform + flip, fill, stroke, linewidth, dash, aa,
                    SOURCE_PATH_COLLECTION, fill is None, False,
                ))
        kwargs = {} if hatchcolors is None else {"hatchcolors": hatchcolors}
        getattr(self._inner, "draw_path_collection")(
            gc, master_transform, paths, all_transforms, offsets, offset_trans, facecolors, edgecolors,
            linewidths, dashes, antialiaseds, urls, offset_position, **kwargs,
        )

    def draw_markers(
        self,
        gc: GraphicsContextBase,
        marker_path: Path,
        marker_trans: Transform,
        path: Path,
        trans: Transform,
        rgbFace: ArrayLike | None = None,
    ) -> None:
        self._check_gc(gc)
        fill = _face(rgbFace, gc)
        # Agg rasterizes the marker once (y flipped, snapped at the origin, not
        # clipped) and stamps it at each vertex, at the integer pixel
        # (int)(x + 0.5), (int)(height - y + 0.5); a marker that is not snapped
        # lands half a pixel further (measured: test_markers_replay_identically).
        marker_px = marker_trans + Affine2D().scale(1.0, -1.0)
        marker = self._path_record(
            gc, marker_path, marker_px, fill, _rgba(gc.get_rgb()), gc.get_linewidth(),
            gc.get_dashes(), bool(gc.get_antialiased()), SOURCE_MARKERS, False, False,
        )
        half = 0.0 if _agg_should_snap(marker_path.transformed(marker_px), gc.get_snap()) else 0.5
        for x, y in trans.transform(path.vertices):
            if not (math.isfinite(x) and math.isfinite(y)):
                continue
            offset = (math.trunc(x + 0.5) + half, math.trunc(self._height - y + 0.5) + half)
            self._canvas.records.append(replace(marker, vertices=marker.vertices + offset))
        getattr(self._inner, "draw_markers")(gc, marker_path, marker_trans, path, trans, rgbFace)

    def draw_image(self, gc: GraphicsContextBase, x: float, y: float, image: ArrayLike) -> None:
        if gc.get_clip_path()[0] is not None:
            raise UnrecordedDrawError("image with a clip path is not recorded")
        pixels = np.asarray(image, dtype=np.uint8)
        height = pixels.shape[0]
        # Agg: image row 0 is the bottom row; position truncated (C casts).
        self._canvas.records.append(ImageRecord(
            x=math.trunc(x), y=math.trunc(self._height - (y + height)), rgba=pixels[::-1].copy(),
            alpha=float(gc.get_alpha()), clip_rect=self._clip_rect(gc), layer=self._recorder.current_layer,
        ))
        getattr(self._inner, "draw_image")(gc, x, y, image)

    def draw_text_image(self, image: ArrayLike, x: int, y: int, angle: float, gc: GraphicsContextBase) -> None:
        context = self._recorder.text
        if context is None:
            raise UnrecordedDrawError("glyph image drawn outside draw_text (mathtext?) is not recorded")
        if angle != 0:
            raise UnrecordedDrawError("rotated text is not recorded")
        if _rgba(gc.get_rgb()) != context.color:
            raise UnrecordedDrawError("glyph color differs from its text color")
        mask = np.asarray(image, dtype=np.uint8)
        if mask.size:  # Spaces come as empty bitmaps.
            # Agg blends the bitmap rows [y - h, y) (y down) from column x.
            context.record.glyphs.append(Glyph(x=int(x), y=int(y) - mask.shape[0], mask=mask.copy()))
        getattr(self._inner, "draw_text_image")(image, x, y, angle, gc)


class SceneRecorder:
    """Context manager: records the Agg drawing of every figure saved while active (see the module docstring)."""

    def __init__(self, label: LabelFn = default_label) -> None:
        self._label = label
        self.layers: list[str] = []
        self._layer_index: dict[str, int] = {}
        self._layer_stack: list[int] = []
        self._canvases: list[_Canvas] = []
        self.text: _TextContext | None = None
        self.drawing = False
        self.direct_write_ok = False
        self._undo: list[Callable[[], None]] = []

    @property
    def current_layer(self) -> int:
        return self._layer_stack[-1] if self._layer_stack else self._layer_id("figure")

    @property
    def current_layer_name(self) -> str:
        return self.layers[self.current_layer]

    def _layer_id(self, name: str) -> int:
        if name not in self._layer_index:
            self._layer_index[name] = len(self.layers)
            self.layers.append(name)
        return self._layer_index[name]

    @contextmanager
    def _in_layer(self, artist: Artist) -> Generator[None]:
        self._layer_stack.append(self._layer_id(self._label(artist)))
        drawing, self.drawing = self.drawing, True
        try:
            yield
        finally:
            self._layer_stack.pop()
            self.drawing = drawing

    def _patch(self, owner: object, name: str, value: object) -> None:
        old = getattr(owner, name)
        setattr(owner, name, value)
        self._undo.append(lambda: setattr(owner, name, old))

    def __enter__(self) -> Self:
        recorder = self
        # matplotlib internals without type hints: bound to typed names.
        get_renderer: Callable[[FigureCanvasAgg], RendererAgg] = FigureCanvasAgg.get_renderer
        draw_list: Callable[[RendererAgg, Artist, list[Artist], bool | None], None] = getattr(mimage, "_draw_list_compositing_images")
        fade_draw_agg = fades._FadeImage._draw_agg

        def recording_get_renderer(canvas: FigureCanvasAgg) -> RendererAgg:
            renderer = get_renderer(canvas)
            if not isinstance(renderer._renderer, _RecordingAgg):
                recorder._wrap(renderer)
            return renderer

        def recording_draw_list(renderer: RendererAgg, parent: Artist, artists: list[Artist], suppress_composite: bool | None = None) -> None:
            # Agg draws each image on its own (option_image_nocomposite), so drawing
            # the artists one at a time is the same drawing.
            for artist in artists:
                with recorder._in_layer(artist):
                    draw_list(renderer, parent, [artist], suppress_composite)

        def recording_fade(image: fades._FadeImage, renderer: RendererAgg) -> bool:
            return recorder._record_fade(fade_draw_agg, image, renderer)

        self._patch(FigureCanvasAgg, "get_renderer", recording_get_renderer)
        self._patch(mimage, "_draw_list_compositing_images", recording_draw_list)
        self._patch(fades._FadeImage, "_draw_agg", recording_fade)
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None) -> None:
        while self._undo:
            self._undo.pop()()
        for canvas in self._canvases:
            proxy = canvas.renderer._renderer
            if isinstance(proxy, _RecordingAgg):
                canvas.renderer._renderer = proxy._inner
                _update_methods(canvas.renderer)

    def _wrap(self, renderer: RendererAgg) -> None:
        canvas = _Canvas(renderer)
        self._canvases.append(canvas)
        proxy = _RecordingAgg(renderer._renderer, canvas, self)
        renderer._renderer = proxy
        _update_methods(renderer)
        draw_text: Callable[[GraphicsContextBase, float, float, str, FontProperties, float, bool | str, Text | None], None]
        draw_text = getattr(renderer, "draw_text")  # No type hints.

        def recording_draw_text(
            gc: GraphicsContextBase, x: float, y: float, s: str, prop: FontProperties, angle: float,
            ismath: bool | str = False, mtext: Text | None = None,
        ) -> None:
            if ismath:
                raise UnrecordedDrawError(f"mathtext/TeX text {s!r} is not recorded")
            if self.text is not None:
                raise UnrecordedDrawError("nested draw_text")
            size_pt = float(prop.get_size_in_points())
            color = _rgba(gc.get_rgb())
            record = TextRecord(
                text=s, font_path=str(prop.get_file() or findfont(prop)), size_pt=size_pt,
                # Text.draw already flips y for a renderer with flipy() (Agg does).
                size_px=size_pt * float(renderer.dpi) / 72.0, x=float(x),
                y=float(y) if renderer.flipy() else float(renderer.height) - float(y),
                angle=float(angle), color=color, antialiased=bool(gc.get_antialiased()),
                clip_rect=proxy._clip_rect(gc),
                layer=self.current_layer,
            )
            self.text = _TextContext(record, color)
            try:
                draw_text(gc, x, y, s, prop, angle, ismath, mtext)
            finally:
                self.text = None
            canvas.records.append(record)

        def unsupported(name: str) -> Callable[..., None]:
            def fail(*_args: object, **_kwargs: object) -> None:
                raise UnrecordedDrawError(f"renderer call {name!r} is not recorded")
            return fail

        setattr(renderer, "draw_text", recording_draw_text)
        for name in ("draw_mathtext", "draw_tex", "start_filter", "stop_filter", "restore_region"):
            setattr(renderer, name, unsupported(name))

    def _record_fade(self, draw_agg: Callable[[fades._FadeImage, RendererAgg], bool], image: fades._FadeImage, renderer: RendererAgg) -> bool:
        """Run the fade's fast path; record what it blended (FadeRecord) and check it against the pixels."""
        proxy = renderer._renderer
        if not isinstance(proxy, _RecordingAgg):
            raise UnrecordedDrawError("fade drawn on a renderer that is not recorded")
        self.direct_write_ok = True
        try:
            buffer = agg_buffer(renderer)
            before = buffer.copy()
            drawn = draw_agg(image, renderer)
        finally:
            self.direct_write_ok = False
        if not drawn:
            # Plain drawing follows (draw_image, recorded there); the fast path wrote nothing.
            if not np.array_equal(before, buffer):
                raise UnrecordedDrawError("fade fast path wrote pixels, then fell back")
            return False
        record = fade_record(image, renderer, self.current_layer)
        if record is not None:
            apply_fade(before, record)
            proxy._canvas.records.append(record)
        if not np.array_equal(before, buffer):
            raise UnrecordedDrawError("fade record does not reproduce the fade fast path pixels")
        return True

    def scene(self) -> Scene:
        """The recorded scene: the one renderer that drew."""
        drawn = [c for c in self._canvases if c.records]
        if len(drawn) != 1:
            raise RuntimeError(f"expected one recorded canvas, got {len(drawn)}")
        canvas = drawn[0]
        return Scene(int(canvas.renderer.width), int(canvas.renderer.height), float(canvas.renderer.dpi), list(self.layers), canvas.records)


# --- Fades -------------------------------------------------------------------


def fade_record(image: fades._FadeImage, renderer: RendererAgg, layer: int) -> FadeRecord | None:
    """
    The FadeRecord of what _FadeImage._draw_agg blends (None if it blends nothing).

    Same geometry as _FadeImage._draw_agg (maptoposter/render/fades.py): matplotlib
    resamples three strips; the edge columns come from the edge strips, every
    other column from the centre strip.
    """
    clip = image.get_clip_box()
    if clip is None:
        return None
    height, width = int(renderer.height), int(renderer.width)
    left, right, bottom, top = image.get_extent()
    in_bbox = Bbox(np.array([[left, bottom], [right, top]]))
    out_bbox = TransformedBbox(in_bbox, image.get_transform())
    clipped = Bbox.intersection(out_bbox, clip)
    source = image.get_array()
    if clipped is None or source is None:
        return None
    make_image: Callable[[ArrayLike, Bbox, TransformedBbox, Bbox], tuple[NDArray[np.uint8] | None, float, float, object]]
    make_image = getattr(image, "_make_image")
    strip_width = fades.FADE_STRIP_WIDTH
    strips: list[tuple[NDArray[np.uint8], int, int]] = []
    for x in (clipped.x0, (clipped.x0 + clipped.x1 - strip_width) / 2, clipped.x1 - strip_width):
        strip = Bbox(np.array([[x, clip.y0], [x + strip_width, clip.y1]]))
        pixels, image_x, image_y, _ = make_image(source, in_bbox, out_bbox, strip)
        if pixels is None:
            return None
        strips.append((np.asarray(pixels)[::-1], int(image_x), int(height - (image_y + pixels.shape[0]))))
    (left_strip, image_x0, image_top), (centre, _, _), (right_strip, right_x, _) = strips
    image_x1 = right_x + right_strip.shape[1]
    x0 = max(image_x0, math.floor(clip.x0 + 0.5), 0)
    x1 = min(image_x1, math.floor(clip.x1 + 0.5) + 1, width)
    y0 = max(image_top, math.floor(height - clip.y1 + 0.5), 0)
    y1 = min(image_top + centre.shape[0], math.floor(height - clip.y0 + 0.5) + 1, height)
    if x1 <= x0 or y1 <= y0:
        return None
    rows = slice(y0 - image_top, y1 - image_top)
    edge_columns = fades.FADE_EDGE_COLUMNS
    blocks: list[tuple[int, NDArray[np.uint8]]] = []
    for edge_x, edge in ((image_x0, left_strip[:, :edge_columns]), (image_x1 - edge_columns, right_strip[:, -edge_columns:])):
        e0, e1 = max(edge_x, x0), min(edge_x + edge_columns, x1)
        if e1 <= e0:
            e0 = e1 = x0
        blocks.append((e0, np.ascontiguousarray(edge[rows, e0 - edge_x:e1 - edge_x]) if e1 > e0 else np.zeros((y1 - y0, 0, 4), np.uint8)))
    (left_x, left_block), (right_x0, right_block) = blocks
    return FadeRecord(
        x0=x0, y0=y0, x1=x1, y1=y1, rows=np.ascontiguousarray(centre[rows, 0]), left_x=left_x, left=left_block,
        right_x=right_x0, right=right_block, clip_rect=(clip.x0, height - clip.y1, clip.x1, height - clip.y0), layer=layer,
    )


def agg_over(color: NDArray[np.int32], alpha: NDArray[np.int32], pixel: NDArray[np.int32]) -> NDArray[np.int32]:
    """Agg's draw_image blend of a straight-alpha source over an opaque pixel (FORMAT.md, FADE)."""
    blended: NDArray[np.int32] = ((color * 256 - pixel * 255) * alpha + pixel * 65280) // (65280 + alpha)
    return np.where(alpha == 255, color, blended)


def apply_fade(buffer: NDArray[np.uint8], record: FadeRecord) -> None:
    """Blend a FadeRecord into an RGBA buffer (top row first) in place; the region must be opaque."""
    region = buffer[record.y0:record.y1, record.x0:record.x1]
    source = np.broadcast_to(record.rows[:, None, :], region.shape).copy()
    for edge_x, edge in ((record.left_x, record.left), (record.right_x, record.right)):
        source[:, edge_x - record.x0:edge_x - record.x0 + edge.shape[1]] = edge
    src = source.astype(np.int32)
    region[..., :3] = agg_over(src[..., :3], src[..., 3:], region[..., :3].astype(np.int32)).astype(np.uint8)
