"""
Cross-city capture templates ("x-templates"): the capture of a poster of a new map, derived with no matplotlib import.

A capture template (render.capture_template) derives the capture of any theme
on one map. An x-template also derives the capture of another map (map B) at
the same size, theme shape, fonts and options: the capture template of map A
plus what matplotlib computed for it (the context, recorded during the
capture by render.native_poster). Between two maps only these capture bytes
change: the map layers (which layers the bundle has, and the data-to-pixel
affine of each), extras_at, the bundle path, the two FADE records (the fade
pixels depend on the data transform through float rounding) and the TEXT
records of the city, country and coordinates. The rest (canvas, crop,
backgrounds, clip rectangles, divider, attribution, scene header, PNG
Software text) is the same. derive_capture makes the bytes that change:

- the axes limits of B: map_geometry.crop_limits of the bundle's projected
  center (else of the center point projected with pyproj, as
  render.poster.get_crop_limits does);
- the data transform of B: transLimits of B's limits, composed with A's
  transAxes as matplotlib composes transData; and each map layer's affine;
- the layers of B: A's layers that B's bundle has, in A's order; a polygon
  layer that A lacks gets the style of A's other polygon layers and its
  theme fill;
- the fades: matplotlib's _FadeImage fast path (map_geometry.fade_blend),
  with matplotlib's own C functions _path.affine_transform and
  _image.resample, loaded without the matplotlib package;
- the texts: render.text_model.

Nothing is hardcoded from matplotlib: the transforms, rcParams, anchors,
fonts and image properties are A's, recorded by matplotlib. The model has no
version checks. It is checked instead: before an x-template file is written
(save, in a run that already imported matplotlib), the model must give A's
capture again byte for byte, and the capture of a real matplotlib capture of
A's bundle with another center, radius, theme and texts. At each derive, the
data transform and the fades rebuilt from A's limits must be A's, bit for
bit. Anything else (a check that fails, a layer or road class that A does not
have, a text that may move the crop, a glyph that only the Last Resort font
has, a theme color that is not "#RRGGBB", any error) is a miss: matplotlib
captures the poster, as without x-templates.

Not used for --topo, --gpx and formats other than PNG.

The key (xtemplate_key) is that of the capture template without the map and
the text: no bundle, and RenderOptions with the center point, radius and
names cleared. The runtime digest (Python, platform, dependency versions,
extension identity, code digest), the matplotlibrc files, the PROJ
environment, the fonts, the theme shape and every other RenderOptions field
are in it.

For --all-themes, the second poster of map B in a process makes B's own
capture template from two derived captures (B's capture in the first theme
and in its probe theme): the other themes derive from it, and it is written
to CACHE_DIR/capture_templates as any template.

File: CACHE_DIR/capture_xtemplates/<key>.mtpx (CAPTURE_FORMAT.md). Numbers,
UTF-8 JSON and bytes only, never unpickled or executed, written atomically;
any failed check is a miss.

Environment:
  MAPTOPOSTER_CAPTURE_CACHE   "0": no x-templates either (no reads, no writes).

No CLI switches: a library.
"""

import dataclasses
import hashlib
import io
import json
import logging
import mmap
import struct
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, BinaryIO, Final, cast

import numpy as np
from numpy.typing import NDArray

from maptoposter import config
from maptoposter.bundle_format import (
    ArrayEntry,
    BundleError,
    _array,
    _center_from_meta,
    _crs_from_meta,
    _layer_names,
    read_table,
)
from maptoposter.cache import _atomic_write
from maptoposter.render import (
    capture_cache,
    capture_template,
    map_geometry,
    text_content,
    text_model,
)
from maptoposter.render.capture_cache import CapturedPoster
from maptoposter.render.capture_template import Template
from maptoposter.render.text_model import TextContext, TextSlot
from maptoposter.road_classes import (
    _COMBINED_ROAD_ORDER,
    ROAD_CLASSES,
    _combined_road_classes,
    road_draw_mask,
)

if TYPE_CHECKING:
    # Only used for type hints.
    from maptoposter.options import RenderOptions
    from maptoposter.themes import Theme

logger = logging.getLogger(__name__)

XTEMPLATES_DIR: Final = "capture_xtemplates"
MAGIC: Final = b"MTPXTPL\0"
# Bump when the file format changes. A code change needs no bump: the key has
# the package source (capture_cache._code_digest).
FORMAT_VERSION: Final = 1
# Header: magic, format version, header size, key (SHA-256), SHA-256 of the
# payload, context and template lengths.
_HEADER: Final = struct.Struct("<8sII32s32sQQ")
HEADER_SIZE: Final = _HEADER.size

type Json = dict[str, object]
type Rect = tuple[float, float, float, float]
type Matrix = tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]
type Center = tuple[float, float]

# A text window must stay this far (display pixels) inside the figure: the
# crop of the poster (the figure, padded) then does not depend on it.
_TEXT_MARGIN: Final = 1.0
# The texts that change between maps (render.text_content roles).
_MAP_TEXTS: Final = (text_content.ROLE_CITY, text_content.ROLE_COUNTRY, text_content.ROLE_COORDINATES)
# The self-check capture of save: A's bundle with another center and radius (fractions of the radius) and other texts.
_CHECK_SHIFT: Final = (0.3141592653589793, -0.2718281828459045)
_CHECK_RADIUS: Final = 0.7071067811865476
_CHECK_POINT_SHIFT: Final = (-0.1234567, 0.7654321)
# Invented names, not places: a Latin name longer than 10 letters (a smaller font) and a country.
_CHECK_CITY: Final = "Qwerty Vale 42"
_CHECK_COUNTRY: Final = "Examplia"


class Unsupported(Exception):
    """A poster the x-template does not derive: matplotlib captures it."""


class XTemplateError(Exception):
    """An x-template file that cannot be read or made: a miss."""


# --- Context -------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FadeImage:
    """A fade image of the capture (AxesImage), as matplotlib's _make_image reads it."""

    # get_extent: (left, right, bottom, top) in data coordinates.
    extent: Rect
    interpolation: str
    resample: bool | None
    filternorm: bool
    filterrad: float
    origin: str
    alpha: float | None
    # get_clip_box: (x0, y0, x1, y1) in display pixels, or None.
    clip_box: Rect | None
    clip_on: bool
    clip_path: bool
    # A render.fades._FadeImage (its fast path is the FADE record).
    fast: bool
    # The image array: shape and dtype.
    shape: tuple[int, ...]
    dtype: str


@dataclass(frozen=True, slots=True)
class MapContext:
    """What the model needs from matplotlib to rebuild the map-dependent bytes of a capture (render.native_poster records it)."""

    # The axes limits (get_xlim, get_ylim).
    xlim: tuple[float, float]
    ylim: tuple[float, float]
    # The 3x3 matrices of transAxes and transData, and of the capture renderer's y flip.
    trans_axes: Matrix
    trans_data: Matrix
    flip: Matrix
    # The figure in display pixels (x0, y0, x1, y1): transFigure of the unit square.
    figure_box: Rect
    # The images of the axes, in draw order.
    fades: tuple[FadeImage, ...]

    def to_json(self) -> Json:
        return dataclasses.asdict(self)

    @classmethod
    def from_json(cls, data: object) -> MapContext:
        """The context of to_json's value; raises ValueError for anything else."""
        try:
            return _map_context_from_json(data)
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f"not a map context: {e}") from e


def _typed[T](value: object, kind: type[T]) -> T:
    """value if it is a kind (a bool is not an int or float here); raises TypeError otherwise."""
    if not isinstance(value, kind) or (kind is not bool and isinstance(value, bool)):
        raise TypeError(f"{value!r} is not {kind.__name__}")
    return value


def _float(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{value!r} is not a number")
    return float(value)


def _floats(value: object, count: int) -> tuple[float, ...]:
    if not isinstance(value, list | tuple) or len(value) != count:
        raise ValueError(f"{value!r} is not {count} numbers")
    return tuple(_float(v) for v in value)


def _rect(value: object) -> Rect:
    x0, y0, x1, y1 = _floats(value, 4)
    return (x0, y0, x1, y1)


def _pair(value: object) -> tuple[float, float]:
    a, b = _floats(value, 2)
    return (a, b)


def _matrix(value: object) -> Matrix:
    if not isinstance(value, list | tuple) or len(value) != 3:
        raise ValueError(f"{value!r} is not a 3x3 matrix")
    r0, r1, r2 = (_floats(row, 3) for row in value)
    return ((r0[0], r0[1], r0[2]), (r1[0], r1[1], r1[2]), (r2[0], r2[1], r2[2]))


def _fade_from_json(data: object) -> FadeImage:
    d = _typed(data, dict)
    resample, alpha, clip_box = d["resample"], d["alpha"], d["clip_box"]
    shape = d["shape"]
    if not isinstance(shape, list | tuple):
        raise TypeError("shape")
    return FadeImage(
        extent=_rect(d["extent"]),
        interpolation=_typed(d["interpolation"], str),
        resample=None if resample is None else _typed(resample, bool),
        filternorm=_typed(d["filternorm"], bool),
        filterrad=_float(d["filterrad"]),
        origin=_typed(d["origin"], str),
        alpha=None if alpha is None else _float(alpha),
        clip_box=None if clip_box is None else _rect(clip_box),
        clip_on=_typed(d["clip_on"], bool),
        clip_path=_typed(d["clip_path"], bool),
        fast=_typed(d["fast"], bool),
        shape=tuple(_typed(n, int) for n in shape),
        dtype=_typed(d["dtype"], str),
    )


def _map_context_from_json(data: object) -> MapContext:
    d = _typed(data, dict)
    fades = d["fades"]
    if not isinstance(fades, list | tuple):
        raise TypeError("fades")
    return MapContext(
        xlim=_pair(d["xlim"]),
        ylim=_pair(d["ylim"]),
        trans_axes=_matrix(d["trans_axes"]),
        trans_data=_matrix(d["trans_data"]),
        flip=_matrix(d["flip"]),
        figure_box=_rect(d["figure_box"]),
        fades=tuple(_fade_from_json(f) for f in fades),
    )


# --- The map of B: what its bundle file has -----------------------------------------------


@dataclass(frozen=True, slots=True)
class MapSource:
    """The parts of a prepared bundle file that the layers of a capture depend on (read with no matplotlib)."""

    path: str
    # Layers with data (a true flag in the metadata) and their item counts.
    polygons: dict[str, int]
    lines: dict[str, int]
    # The road classes "combined" mode draws, by --road-twins mode.
    road_classes: dict[str, list[str]]
    center_xy: Center | None
    crs_meta: object


def read_map(path: str) -> MapSource:
    """The MapSource of a bundle file; raises BundleError (or OSError) if the file is not valid."""
    with Path(path).open("rb") as f:
        buf = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    try:
        entries, meta = read_table(buf)
        if not isinstance(meta, dict):
            raise BundleError("bad metadata")
        by_name = {e.name: e for e in entries}

        def count(name: str) -> int:
            entry = by_name.get(name)
            if entry is None or entry.dtype != np.dtype("<i8") or len(entry.shape) != 1 or entry.shape[0] < 1:
                raise BundleError(f"bad offsets {name!r}")
            return entry.shape[0] - 1

        polygons = {name: count(f"polygons/{name}/offsets") for name, present in _layer_names(meta, "polygons") if present}
        lines = {name: count(f"lines/{name}/offsets") for name, present in _layer_names(meta, "lines") if present}
        road_classes = _drawn_road_classes(buf, by_name)
        return MapSource(path, polygons, lines, road_classes, _center_from_meta(meta), meta.get("crs"))
    finally:
        # No view of the mapping is left (_drawn_road_classes returned): unmap now.
        buf.close()


def _drawn_road_classes(buf: mmap.mmap, entries: Mapping[str, ArrayEntry]) -> dict[str, list[str]]:
    """The road classes that "combined" mode draws, by --road-twins mode; raises BundleError for bad road arrays."""
    arrays: dict[str, np.ndarray] = {}
    for name, dtype in (("road_offsets", "<i8"), ("road_classes", "u1"), ("road_twins", "?")):
        entry = entries.get(name)
        if entry is None or entry.dtype != np.dtype(dtype) or len(entry.shape) != 1:
            raise BundleError(f"bad array {name!r}")
        arrays[name] = _array(buf, entry)
    offsets, classes, twins = arrays["road_offsets"], arrays["road_classes"], arrays["road_twins"]
    if len(offsets) != len(classes) + 1 or len(twins) != len(classes):
        raise BundleError("road arrays differ in length")
    if len(classes) and int(classes.max()) >= len(ROAD_CLASSES):
        raise BundleError("road class code out of range")
    return {mode: _combined_road_classes(offsets, classes, road_draw_mask(twins, mode)) for mode in ("drop", "keep")}


def map_center(source: MapSource, point: tuple[float, float]) -> Center:
    """
    The projected map center of the poster, as render.poster.get_crop_limits takes it.

    The bundle's stored center; for a bundle without one, the center point
    (lat, lon) projected into the bundle's CRS with pyproj (prepare.project_center).
    """
    if source.center_xy is not None:
        return source.center_xy
    from pyproj import Transformer

    lat, lon = point
    x, y = Transformer.from_crs("EPSG:4326", _crs_from_meta(source.crs_meta), always_xy=True).transform(lon, lat)
    return float(x), float(y)


# --- Transforms, as matplotlib composes them ------------------------------------------------


class _Affine:
    """An affine transform for _image.resample: is_affine, and the matrix as an array (Affine2DBase.__array__)."""

    is_affine = True

    def __init__(self, matrix: NDArray[np.float64]) -> None:
        self._matrix = matrix

    def __array__(self, dtype: object = None, copy: object = None) -> NDArray[np.float64]:
        return self._matrix if dtype is None else self._matrix.astype(cast("np.dtype[np.float64]", dtype))


@dataclass(frozen=True, slots=True)
class _Extensions:
    """matplotlib's C functions the model calls: _path.affine_transform and _image.resample."""

    affine_transform: Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]]
    resample: Callable[..., None]
    nearest: object


def _extensions() -> _Extensions:
    """matplotlib's _path and _image extensions, loaded without the matplotlib package; raises Unsupported if missing."""
    path_module: ModuleType | None = text_model.matplotlib_extension("_path")
    image_module: ModuleType | None = text_model.matplotlib_extension("_image")
    affine = getattr(path_module, "affine_transform", None)
    resample = getattr(image_module, "resample", None)
    nearest = getattr(image_module, "NEAREST", None)
    if affine is None or resample is None or nearest is None:
        raise Unsupported("matplotlib's _path.affine_transform or _image.resample/NEAREST not found")
    return _Extensions(affine, resample, nearest)


def _array3(matrix: Matrix) -> NDArray[np.float64]:
    return np.array(matrix, dtype=float)


def _same_bits(a: NDArray[np.float64] | Sequence[float], b: NDArray[np.float64] | Sequence[float]) -> bool:
    """True if the float64 values are equal bit for bit (0.0 is not -0.0)."""
    return np.ascontiguousarray(a, dtype="<f8").tobytes() == np.ascontiguousarray(b, dtype="<f8").tobytes()


def _scaled(m: NDArray[np.float64], sx: float, sy: float) -> NDArray[np.float64]:
    """Affine2D.scale: the rows scaled in place (here on a copy)."""
    out = m.copy()
    out[0, :] *= sx
    out[1, :] *= sy
    return out


def _translated(m: NDArray[np.float64], tx: float, ty: float) -> NDArray[np.float64]:
    """Affine2D.translate: the last column moved in place (here on a copy)."""
    out = m.copy()
    out[0, 2] += tx
    out[1, 2] += ty
    return out


def _trans_limits(xlim: tuple[float, float], ylim: tuple[float, float]) -> NDArray[np.float64]:
    """transLimits: BboxTransformFrom of the view limits (a linear scale)."""
    xs = (min(xlim), max(xlim)) if xlim[0] <= xlim[1] else (max(xlim), min(xlim))
    ys = (min(ylim), max(ylim)) if ylim[0] <= ylim[1] else (max(ylim), min(ylim))
    inl, inb, inw, inh = xs[0], ys[0], xs[1] - xs[0], ys[1] - ys[0]
    x_scale = 1.0 / inw
    y_scale = 1.0 / inh
    return np.array([[x_scale, 0.0, -inl * x_scale], [0.0, y_scale, -inb * y_scale], [0.0, 0.0, 1.0]], float)


def _trans_data(trans_axes: NDArray[np.float64], xlim: tuple[float, float], ylim: tuple[float, float]) -> NDArray[np.float64]:
    """transData = transScale + (transLimits + transAxes): the composite matrices, as CompositeAffine2D multiplies them."""
    inner = np.dot(trans_axes, _trans_limits(xlim, ylim))
    composite: NDArray[np.float64] = np.dot(inner, np.identity(3))
    return composite


def _layer_affine(flip: NDArray[np.float64], trans_data: NDArray[np.float64]) -> list[float]:
    """The LAYOUT.md affine [a, b, c, d, e, f] of a map layer: transData + the capture renderer's y flip."""
    m = np.dot(flip, trans_data)
    return [float(m[0, 0]), float(m[1, 0]), float(m[0, 1]), float(m[1, 1]), float(m[0, 2]), float(m[1, 2])]


def _transformed_bbox(ext: _Extensions, points: NDArray[np.float64], m: NDArray[np.float64]) -> NDArray[np.float64]:
    """TransformedBbox.get_points of an affine transform: the four corners through _path.affine_transform, their bounds."""
    p = points
    corners = np.array([[p[0, 0], p[0, 1]], [p[1, 0], p[0, 1]], [p[0, 0], p[1, 1]], [p[1, 0], p[1, 1]]], float)
    out = ext.affine_transform(corners, m)
    xs = (min(out[:, 0]), max(out[:, 0]))
    if p[0, 0] > p[1, 0]:
        xs = xs[::-1]
    ys = (min(out[:, 1]), max(out[:, 1]))
    if p[0, 1] > p[1, 1]:
        ys = ys[::-1]
    return np.array([[xs[0], ys[0]], [xs[1], ys[1]]])


def _intersection(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64] | None:
    """Bbox.intersection of two boxes (points arrays)."""
    x0 = np.maximum(min(a[:, 0]), min(b[:, 0]))
    x1 = np.minimum(max(a[:, 0]), max(b[:, 0]))
    y0 = np.maximum(min(a[:, 1]), min(b[:, 1]))
    y1 = np.minimum(max(a[:, 1]), max(b[:, 1]))
    return np.array([[x0, y0], [x1, y1]], float) if x0 <= x1 and y0 <= y1 else None


# --- Fades (render.fades._FadeImage, matplotlib's _make_image of an RGBA uint8 image) -------


def _make_image(
    ext: _Extensions, fade: FadeImage, a8: NDArray[np.uint8], in_bbox: NDArray[np.float64], out_bbox: NDArray[np.float64],
    clip_bbox: NDArray[np.float64], trans_data: NDArray[np.float64],
) -> tuple[NDArray[np.uint8] | None, float, float]:
    """AxesImage._make_image of the fade in a clip box: (pixels, row 0 at the bottom, or None; left x; bottom y)."""
    clipped = _intersection(out_bbox, clip_bbox)
    if clipped is None:
        return None, 0.0, 0.0
    flat = clipped.flatten() * 1.0  # magnification 1
    x0 = np.floor(flat[0] + 0.5)
    y0 = np.ceil(flat[1] - 0.5 - 1e-8)
    x1 = np.floor(flat[2] + 0.5 + 1e-8)
    y1 = np.ceil(flat[3] - 0.5)
    mag = np.array([[x0, y0], [x1, y1]], float)
    width, height = mag[1, 0] - mag[0, 0], mag[1, 1] - mag[0, 1]
    if width == 0 or height == 0:
        return None, 0.0, 0.0
    scale = _translated(_scaled(np.identity(3), (in_bbox[1, 0] - in_bbox[0, 0]) / a8.shape[1],
                                (in_bbox[1, 1] - in_bbox[0, 1]) / a8.shape[0]), in_bbox[0, 0], in_bbox[0, 1])
    t0 = np.dot(trans_data, scale)
    t2 = _translated(_scaled(np.identity(3), 1.0, 1.0), -mag[0, 0], -mag[0, 1])
    t = np.dot(t2, t0)
    out_shape = (int(height), int(width))
    a = np.divide(a8, 0xff, dtype=np.float32)
    alpha_in = a[..., 3]
    if (alpha_in != 1).any():
        a = a * alpha_in[..., None]
        a[..., 3] = alpha_in
    # _resample with "nearest" of an image with origin "lower": the data flipped in x, the transform with it.
    flipped = _scaled(_translated(np.identity(3), -a.shape[1], 0), -1, 1)
    data = np.flip(a, axis=1)
    out = np.zeros(out_shape + a.shape[2:], a.dtype)
    ext.resample(data, out, _Affine(np.dot(t, flipped)), ext.nearest, fade.resample, 1, fade.filternorm, fade.filterrad)
    alpha_out = out[..., 3].copy()
    out /= np.where(alpha_out != 0, alpha_out, 1)[..., None]
    out[..., 3] = alpha_out
    return (out * 255).astype(np.uint8), float(mag[0, 0] / 1.0), float(mag[0, 1] / 1.0)


def _fade_location(fade: FadeImage, xlim: tuple[float, float], ylim: tuple[float, float]) -> map_geometry.FadeLocation:
    """The location of a fade of the capture of these limits, from its extent; raises Unsupported if it is not a poster fade."""
    if (not fade.fast or fade.interpolation != "nearest" or fade.origin != "lower" or fade.alpha is not None
            or fade.clip_path or not fade.clip_on or fade.clip_box is None or fade.shape != (256, 1, 4)
            or fade.dtype != "uint8"):
        raise Unsupported("an image that is not a poster fade on its fast path")
    for location in map_geometry.FADE_LOCATIONS:
        if _same_bits(map_geometry.fade_extent(xlim, ylim, location), fade.extent):
            return location
    raise Unsupported("a fade extent that is not a poster fade's")


def _fade_record(
    ext: _Extensions, fade: FadeImage, location: map_geometry.FadeLocation, rgb: tuple[int, int, int],
    xlim: tuple[float, float], ylim: tuple[float, float], trans_data: NDArray[np.float64], width: int, height: int,
) -> bytes:
    """The payload of the FADE record of a fade with these limits and data transform (render.fades._FadeImage._agg_fade)."""
    clip_box = cast("Rect", fade.clip_box)
    clip = np.array([[clip_box[0], clip_box[1]], [clip_box[2], clip_box[3]]], float)
    gradient = map_geometry.fade_gradient(rgb, location)
    left, right, bottom, top = map_geometry.fade_extent(xlim, ylim, location)
    in_bbox = np.array([[left, bottom], [right, top]], float)
    out_bbox = _transformed_bbox(ext, in_bbox, trans_data)
    clipped = _intersection(out_bbox, clip)
    if clipped is None or clipped[1, 0] - clipped[0, 0] < map_geometry.FADE_MIN_FAST_WIDTH:
        raise Unsupported("a fade outside the fast path")

    def strip_image(strip: map_geometry.Rect) -> tuple[NDArray[np.uint8] | None, float, float]:
        sx0, sy0, sx1, sy1 = strip
        return _make_image(ext, fade, gradient, in_bbox, out_bbox, np.array([[sx0, sy0], [sx1, sy1]]), trans_data)

    blend = map_geometry.fade_blend(
        (float(clip[0, 0]), float(clip[0, 1]), float(clip[1, 0]), float(clip[1, 1])),
        (float(clipped[0, 0]), float(clipped[1, 0])), strip_image, width, height,
    )
    if isinstance(blend, bool):
        raise Unsupported("a fade that blends nothing (no FADE record)")
    return map_geometry.fade_payload(blend)


# --- The x-template --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class XTemplate:
    """Map A's capture template and the context of its capture."""

    key: str
    template: Template
    text: TextContext
    map: MapContext


def xtemplate_key(theme: Theme, options: RenderOptions) -> str | None:
    """
    The x-template key of a poster (64 hex digits), or None for no x-template.

    capture_template.template_key without the bundle and with the map and
    text options cleared (_neutral). None as capture_cache.capture_key gives
    None, and for --topo, --gpx and formats other than PNG.
    """
    if options.terrain_grid is not None or options.routes or options.output_format.lower() != "png":
        return None
    return capture_cache.cache_key(
        None, capture_template.theme_shape(theme), _neutral(options), ("xtemplate", FORMAT_VERSION)
    )


def _neutral(options: RenderOptions) -> RenderOptions:
    """options without what changes between maps: the center point, the radius and the names."""
    return dataclasses.replace(
        options, point=(0.0, 0.0), dist=0.0, city="", country="", country_label=None, name_label=None,
        display_city=None, display_country=None,
    )


def _poster_texts(options: RenderOptions) -> dict[str, tuple[str, float]]:
    """The text and font size of the city, country and coordinates (render.text._add_text_artists), by role."""
    display_city, display_country = text_content.display_names(options)
    scale = text_content.scale_factor(options.width, options.height)
    return {
        text_content.ROLE_CITY: (text_content.city_text(display_city), text_content.city_font_size(display_city, scale)),
        text_content.ROLE_COUNTRY: (text_content.country_text(display_country), text_content.country_font_size(scale)),
        text_content.ROLE_COORDINATES: (
            text_content.coordinates_text(options.point), text_content.coordinates_font_size(scale)
        ),
    }


def _inside(window: Rect, box: Rect) -> bool:
    return (box[0] + _TEXT_MARGIN <= window[0] and window[2] <= box[2] - _TEXT_MARGIN
            and box[1] + _TEXT_MARGIN <= window[1] and window[3] <= box[3] - _TEXT_MARGIN)


def _hex_rgb(value: object, what: str) -> tuple[int, int, int]:
    rgb = capture_template.hex_rgb(value)
    if rgb is None:
        raise Unsupported(f"{what} {value!r} is not #RRGGBB")
    return rgb


def _layer_color(theme: Theme, layer: Mapping[str, object]) -> object:
    """The theme color of a layers.json layer (render.areas): its color key, else its fallback key; None if neither."""
    values = cast("dict[str, object]", theme)
    fallback_key = layer.get("fallback_key")
    return values.get(cast("str", layer["color_key"])) or (values.get(cast("str", fallback_key)) if fallback_key else None)


def _by_zorder(layers: Sequence[Mapping[str, object]]) -> list[Mapping[str, object]]:
    """layers.json layers in draw order: by zorder, in file order for equal zorders (matplotlib's stable sort)."""
    return sorted(layers, key=lambda layer: _float(layer["zorder"]))


def _style(layer: Json) -> Json:
    """A layout layer without its label, geometry, fill and affine: its style."""
    return {k: v for k, v in layer.items() if k not in ("label", "geometry", "fill", "affine")}


def _map_layers(layers: list[Json], source: MapSource, theme: Theme, options: RenderOptions) -> tuple[int, list[Json]]:
    """
    (backgrounds, layers) of map B: the background layers of A, then the map layers of B's bundle, from A's.

    Raises Unsupported when A's layers do not follow the draw order of
    render.poster, or B has a layer, road class or line that A cannot give.
    """
    backgrounds = 0
    while backgrounds < len(layers) and cast("Json", layers[backgrounds]["geometry"])["kind"] == "path":
        backgrounds += 1
    kinds = [cast("Json", layer["geometry"])["kind"] for layer in layers[backgrounds:]]
    expected_order = {"polygons": 0, "roads": 1, "roads_separate": 1, "lines": 2}
    if any(k not in expected_order for k in kinds) or kinds != sorted(kinds, key=lambda k: expected_order[cast("str", k)]):
        raise Unsupported("map A's layers are not in the order of the poster")
    polygons_a: dict[str, Json] = {}
    roads_a: dict[str, Json] = {}
    separate_a: list[Json] = []
    lines_a: list[Json] = []
    for layer in layers[backgrounds:]:
        geometry = cast("Json", layer["geometry"])
        match geometry["kind"]:
            case "polygons":
                polygons_a[cast("str", geometry["layer"])] = layer
            case "roads":
                roads_a[ROAD_CLASSES[cast("int", geometry["road_class"])]] = layer
            case "roads_separate":
                separate_a.append(layer)
            case _:
                lines_a.append(layer)
    config = options.layers_config
    polygon_config = _by_zorder(cast("Sequence[Mapping[str, object]]", config["polygon_layers"]))
    line_config = _by_zorder(cast("Sequence[Mapping[str, object]]", config["line_layers"]))

    # Polygons: in zorder; a layer A lacks takes the style of A's others (all the same) and its theme fill.
    if list(polygons_a) != [c["name"] for c in polygon_config if c["name"] in polygons_a]:
        raise Unsupported("map A's polygon layers are not in zorder")
    out: list[Json] = list(layers[:backgrounds])
    for layer_config in polygon_config:
        name = cast("str", layer_config["name"])
        color = _layer_color(theme, layer_config)
        if not source.polygons.get(name) or not color:
            continue
        if name in polygons_a:
            out.append(dict(polygons_a[name]))
            continue
        siblings = list(polygons_a.values())
        if not siblings or any(_style(s) != _style(siblings[0]) for s in siblings):
            raise Unsupported(f"polygon layer {name}: no style from map A")
        for sibling_name, sibling in polygons_a.items():
            sibling_color = _layer_color(theme, next(c for c in polygon_config if c["name"] == sibling_name))
            r, g, b = _hex_rgb(sibling_color, f"polygon layer {sibling_name} color")
            if sibling["fill"] != [r / 255, g / 255, b / 255, 1.0]:
                raise Unsupported(f"polygon layer {sibling_name}: a fill that is not its theme color")
        r, g, b = _hex_rgb(color, f"polygon layer {name} color")
        out.append({**siblings[0], "label": name, "geometry": {"kind": "polygons", "layer": name},
                    "fill": [r / 255, g / 255, b / 255, 1.0]})

    # Roads: "separate" is one layer whatever the bundle; "combined" one per class drawn, A's style.
    if separate_a:
        out.extend(dict(layer) for layer in separate_a)
    elif options.road_render == "separate":
        raise Unsupported("map A has no separate road layer")
    else:
        if list(roads_a) != [c for c in _COMBINED_ROAD_ORDER if c in roads_a]:
            raise Unsupported("map A's road layers are not in the combined order")
        drawn = source.road_classes[options.road_twins]
        for road_class in drawn:
            if road_class not in roads_a:
                raise Unsupported(f"road class {road_class} not in map A")
            out.append(dict(roads_a[road_class]))

    # Lines: A's layers (a line and its core) of the layers B's bundle has, in zorder.
    names_a = [cast("str", cast("Json", layer["geometry"])["layer"]) for layer in lines_a]
    if [n for n in dict.fromkeys(names_a)] != [c["name"] for c in line_config if c["name"] in names_a]:
        raise Unsupported("map A's line layers are not in zorder")
    for layer_config in line_config:
        name = cast("str", layer_config["name"])
        if not source.lines.get(name) or not _layer_color(theme, layer_config):
            continue
        mine = [layer for layer, n in zip(lines_a, names_a, strict=True) if n == name]
        if not mine:
            raise Unsupported(f"line layer {name} not in map A")
        out.extend(dict(layer) for layer in mine)
    return backgrounds, out


def derive_capture(xt: XTemplate, theme: Theme, options: RenderOptions, source: MapSource, center: Center) -> CapturedPoster:
    """
    The capture of map B (source, center, options) in theme, from the x-template of map A; raises Unsupported.

    options and theme must have xt's key (the caller looks it up by key).
    """
    base = xt.template.derive(theme)
    if base is None:
        raise Unsupported("a theme color of a template slot is not #RRGGBB")
    ext = _extensions()
    layout = cast("Json", json.loads(base.layout_json))
    header_end, records = capture_template._records(base.extras)
    width, height = base.width, base.height
    context = xt.map

    # The data transform: the model must give A's own, bit for bit.
    trans_axes = _array3(context.trans_axes)
    flip = _array3(context.flip)
    trans_data_a = _trans_data(trans_axes, context.xlim, context.ylim)
    if not _same_bits(trans_data_a, _array3(context.trans_data)):
        raise Unsupported("the data transform model does not give map A's")
    affine_a = _layer_affine(flip, trans_data_a)
    layers = cast("list[Json]", layout["layers"])
    backgrounds, new_layers = _map_layers(layers, source, theme, options)
    if not all(_same_bits(cast("list[float]", layer["affine"]), affine_a) for layer in layers[backgrounds:]):
        raise Unsupported("a map layer of A has another affine than the data transform model's")
    extras_at = cast("list[int]", layout["extras_at"])
    if any(at != len(layers) for at in extras_at):
        raise Unsupported("extra records between map layers")

    xlim, ylim = map_geometry.crop_limits(center, (float(options.width), float(options.height)), options.dist)
    trans_data = _trans_data(trans_axes, xlim, ylim)
    affine = _layer_affine(flip, trans_data)
    for layer in new_layers[backgrounds:]:
        layer["affine"] = affine
    layout["layers"] = new_layers
    layout["extras_at"] = [len(new_layers)] * len(extras_at)
    layout["bundle"] = source.path

    # The extra records: fades and the map texts made again, the others as in A.
    texts = _poster_texts(options)
    slots = xt.text.slots
    fades = context.fades
    rgb = _hex_rgb(cast("dict[str, object]", theme).get("gradient_color"), "gradient_color")
    out: list[bytes] = []
    fade_index = text_index = 0
    for record in records:
        payload = base.extras[record.start:record.end]
        if record.tag == capture_template.TAG_FADE:
            if fade_index >= len(fades):
                raise Unsupported("more FADE records than fade images")
            fade = fades[fade_index]
            location = _fade_location(fade, context.xlim, context.ylim)
            if _fade_record(ext, fade, location, rgb, context.xlim, context.ylim, trans_data_a, width, height) != payload:
                raise Unsupported("the fade model does not give map A's fade")
            payload = _fade_record(ext, fade, location, rgb, xlim, ylim, trans_data, width, height)
            fade_index += 1
        elif record.tag == capture_template.TAG_TEXT:
            if text_index >= len(slots):
                raise Unsupported("more TEXT records than text slots")
            slot = slots[text_index]
            text_index += 1
            if slot is not None and slot.role in _MAP_TEXTS:
                payload = _text_payload(xt.text, slot, payload, *texts[slot.role], context.figure_box)
        elif record.tag != capture_template.TAG_PATH:
            raise Unsupported(f"record tag {record.tag}")
        out.append(payload)
    if fade_index != len(fades) or text_index != len(slots):
        raise Unsupported("the records are not those of the context")
    extras = b"".join((
        base.extras[:header_end],
        *(capture_template.RECORD_HEADER.pack(record.tag, 0, 0, len(p)) + p for record, p in zip(records, out, strict=True)),
    ))
    return CapturedPoster(width, height, json.dumps(layout), extras, base.software)


def _text_payload(context: TextContext, slot: TextSlot, base: bytes, text: str, size_pt: float, figure_box: Rect) -> bytes:
    """
    The TEXT record of a map text of B: the slot's anchor, alignment and fonts, base's color and clip (A's record in the theme).

    Raises Unsupported unless both A's and B's texts are inside the figure
    (the crop is then the same) and every glyph is in the text's fonts.
    """
    head = capture_template.TEXT_HEAD.unpack_from(base)
    color = cast("tuple[float, float, float, float]", tuple(head[6:10]))
    clip = cast("Rect", tuple(head[10:14])) if head[0] & capture_template.TEXT_CLIP_RECT else None
    themed = dataclasses.replace(slot, color=color, clip_rect=clip)
    for checked, size in ((slot.text, slot.size_pt), (text, size_pt)):
        window = text_model.text_window(context, themed, checked, size)
        if window is None or not _inside(window, figure_box):
            raise Unsupported(f"text {slot.role}: may move the crop")
    if not text_model.has_glyphs(context, themed, text):
        raise Unsupported(f"text {slot.role}: a glyph not in its fonts")
    record = text_model.text_record(context, themed, text, size_pt)
    if record is None:
        raise Unsupported(f"text {slot.role}: not covered by the text model")
    return record


# --- Files ------------------------------------------------------------------------------------


def xtemplate_path(key: str) -> Path:
    """The file of an x-template key."""
    return Path(config.CACHE_DIR) / XTEMPLATES_DIR / f"{key}.mtpx"


def write_xtemplate(f: BinaryIO, xt: XTemplate) -> None:
    """Write an x-template file (CAPTURE_FORMAT.md) to an open binary file."""
    context = json.dumps({"template_key": xt.template.key, "text": xt.text.to_json(), "map": xt.map.to_json()}).encode()
    template = io.BytesIO()
    capture_template.write_template(template, xt.template)
    payload = (context, template.getvalue())
    digest = hashlib.sha256()
    for part in payload:
        digest.update(part)
    f.write(_HEADER.pack(MAGIC, FORMAT_VERSION, HEADER_SIZE, bytes.fromhex(xt.key), digest.digest(), *(len(p) for p in payload)))
    f.writelines(payload)


def read_xtemplate(data: bytes, key: str) -> XTemplate:
    """The XTemplate of the bytes of a file of key; raises XTemplateError for any problem (the template's probe check included)."""
    if len(data) < HEADER_SIZE:
        raise XTemplateError(f"truncated: {len(data)} bytes, header needs {HEADER_SIZE}")
    magic, version, header_size, file_key, digest, context_length, template_length = _HEADER.unpack_from(data)
    if magic != MAGIC:
        raise XTemplateError("bad magic")
    if version != FORMAT_VERSION:
        raise XTemplateError(f"format version {version}, expected {FORMAT_VERSION}")
    if header_size != HEADER_SIZE:
        raise XTemplateError(f"header size {header_size}, expected {HEADER_SIZE}")
    if file_key != bytes.fromhex(key):
        raise XTemplateError("the file is for another key")
    if HEADER_SIZE + context_length + template_length != len(data):
        raise XTemplateError(f"file is {len(data)} bytes, the header says otherwise")
    if hashlib.sha256(memoryview(data)[HEADER_SIZE:]).digest() != digest:
        raise XTemplateError("payload checksum does not match")
    template_start = HEADER_SIZE + context_length
    try:
        context = _typed(json.loads(data[HEADER_SIZE:template_start]), dict)
        template_key = _typed(context["template_key"], str)
        bytes.fromhex(template_key)
        text = TextContext.from_json(context["text"])
        map_context = MapContext.from_json(context["map"])
        template = capture_template.read_template(data[template_start:], template_key)
    except (KeyError, TypeError, ValueError, capture_template.TemplateError) as e:
        raise XTemplateError(f"bad context or template ({e})") from e
    return XTemplate(key, template, text, map_context)


# X-templates by file (xtemplate_path), read (or written) once per process; None: no valid file.
_XTEMPLATES: dict[Path, XTemplate | None] = {}
# X-template files this process tried to make (save).
_ATTEMPTED: set[Path] = set()
# The first capture this process derived for each capture template key of a map B: (theme, capture).
_FIRST_DERIVED: dict[str, tuple[Theme, CapturedPoster]] = {}


def load(key: str) -> XTemplate | None:
    """The x-template of key, or None on a miss (a file that fails any check: debug log)."""
    path = xtemplate_path(key)
    if path in _XTEMPLATES:
        return _XTEMPLATES[path]
    xt = None
    try:
        xt = read_xtemplate(path.read_bytes(), key)
    except FileNotFoundError:
        logger.debug("cache miss: x-template")
    except (OSError, XTemplateError) as e:
        logger.debug("X-template unreadable (%s)", e)
    else:
        logger.debug("cache hit: x-template")
    _XTEMPLATES[path] = xt
    return xt


def derive(bundle_path: str, theme: Theme, options: RenderOptions) -> CapturedPoster | None:
    """
    The capture of a poster derived from the x-template of its key, or None (no x-template, or a poster it does not derive).

    Never raises: any problem is a miss (debug log), and matplotlib captures
    the poster. The second poster of a map in a process makes the map's own
    capture template (see the module docstring).
    """
    try:
        key = xtemplate_key(theme, options)
        xt = None if key is None else load(key)
        if xt is None:
            return None
        source = read_map(bundle_path)
        center = map_center(source, options.point)
        template_key = capture_template.template_key(bundle_path, theme, options)
        first = None if template_key is None else _FIRST_DERIVED.get(template_key)
        if template_key is not None and first is not None:
            poster = _derive_with_map_template(xt, theme, options, source, center, template_key, first)
        else:
            poster = derive_capture(xt, theme, options, source, center)
            if template_key is not None:
                _FIRST_DERIVED[template_key] = (theme, poster)
    except Exception as e:  # noqa: BLE001 - never lose a poster: matplotlib captures it instead.
        logger.debug("X-template: capture not derived (%s: %s)", type(e).__name__, e)
        return None
    logger.debug("Capture derived from an x-template")
    return poster


def _derive_with_map_template(
    xt: XTemplate, theme: Theme, options: RenderOptions, source: MapSource, center: Center, template_key: str,
    first: tuple[Theme, CapturedPoster],
) -> CapturedPoster:
    """
    The capture of theme from the capture template of map B, made from B's first derived capture and its probe theme.

    The template is written (capture_template.store): the next themes derive
    from it. If it cannot be made (debug log), the capture is derived from the x-template.
    """
    first_theme, first_poster = first
    probe = capture_template.probe_theme(first_theme)
    try:
        template = capture_template.discover(
            first_theme, first_poster, probe, derive_capture(xt, probe, options, source, center), template_key
        )
    except (Unsupported, capture_template.TemplateError) as e:
        logger.debug("X-template: no capture template of the map (%s)", e)
        return derive_capture(xt, theme, options, source, center)
    capture_template.store(template)
    derived = template.derive(theme)
    return derived if derived is not None else derive_capture(xt, theme, options, source, center)


def save(
    theme: Theme, options: RenderOptions, poster: CapturedPoster, text: TextContext | None, map_context: MapContext | None,
    bundle_path: str, center: Center, capture: Callable[[Center, Theme, RenderOptions], CapturedPoster | None],
) -> None:
    """
    After the capture of a poster of map A (poster, with its contexts): write the x-template of its key, if it has none yet.

    In a run that has imported matplotlib (render.poster). Needs the capture
    template of A's map (render.capture_template.save makes it first).
    capture(center, theme, options) captures A's bundle with another center,
    theme and options: the self-check. Once per key per process. Nothing is
    written if a check fails (debug log); a failed write is a warning. Never
    raises for these.
    """
    key = xtemplate_key(theme, options)
    if key is None or xtemplate_path(key) in _ATTEMPTED or load(key) is not None:
        return
    path = xtemplate_path(key)
    _ATTEMPTED.add(path)
    try:
        xt = _make(key, theme, options, poster, text, map_context, bundle_path, center, capture)
    except (Unsupported, XTemplateError, capture_template.TemplateError) as e:
        logger.debug("X-template: not made (%s)", e)
        return
    try:
        _atomic_write(path, lambda f: write_xtemplate(f, xt))
    except OSError as e:
        logger.warning("⚠ X-template write failed (%s)", e)
    _XTEMPLATES[path] = xt


def _make(
    key: str, theme: Theme, options: RenderOptions, poster: CapturedPoster, text: TextContext | None,
    map_context: MapContext | None, bundle_path: str, center: Center,
    capture: Callable[[Center, Theme, RenderOptions], CapturedPoster | None],
) -> XTemplate:
    """The checked x-template of map A's capture (save); raises Unsupported or XTemplateError if a check fails."""
    template_key = capture_template.template_key(bundle_path, theme, options)
    template = None if template_key is None else capture_template.load(template_key)
    if template is None:
        raise XTemplateError("no capture template of map A")
    if text is None or map_context is None:
        raise XTemplateError("no text or map context")
    if not text_model.self_check(poster.extras, text).ok:
        raise XTemplateError("the text model does not make map A's texts")
    xt = XTemplate(key, template, text, map_context)
    # The file must read back as written (JSON numbers and strings).
    xt = read_xtemplate(_file_bytes(xt), key)
    source = read_map(bundle_path)
    # Map A itself, then A's bundle at another center and radius, with other texts, point and theme.
    if capture_template.capture_digest(derive_capture(xt, theme, options, source, center)) != capture_template.capture_digest(poster):
        raise XTemplateError("the derived capture of map A is not its capture")
    dist = options.dist
    other_center = (center[0] + dist * _CHECK_SHIFT[0], center[1] + dist * _CHECK_SHIFT[1])
    lat, lon = options.point
    other_options = dataclasses.replace(
        options, dist=dist * _CHECK_RADIUS, point=(lat + _CHECK_POINT_SHIFT[0], lon + _CHECK_POINT_SHIFT[1]),
        display_city=_CHECK_CITY, display_country=_CHECK_COUNTRY,
    )
    other_theme = capture_template.probe_theme(theme)
    real = capture(other_center, other_theme, other_options)
    if real is None:
        raise XTemplateError("the check capture was not made")
    derived = derive_capture(xt, other_theme, other_options, source, other_center)
    if capture_template.capture_digest(derived) != capture_template.capture_digest(real):
        raise XTemplateError("the derived check capture is not matplotlib's")
    return xt


def _file_bytes(xt: XTemplate) -> bytes:
    f = io.BytesIO()
    write_xtemplate(f, xt)
    return f.getvalue()
