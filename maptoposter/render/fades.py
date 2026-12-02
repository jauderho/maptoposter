"""
Gradient fades: the top and bottom fade images, and the Agg buffer helpers
(_agg_buffer, _agg_over) that the fast PNG drawing of the fade (_FadeImage)
and of the --topo hillshade (render.terrain) use.
"""

import math
from collections.abc import Buffer, Callable
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, override

import matplotlib.colors as mcolors
import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.image import AxesImage
from matplotlib.transforms import Bbox, TransformedBbox
from numpy.typing import ArrayLike, NDArray

from maptoposter.render.bands import band_threads, map_row_bands
from maptoposter.render.native import native_module
from maptoposter.themes import Theme

if TYPE_CHECKING:
    # Only used for type hints.
    from matplotlib.backend_bases import RendererBase


def _agg_buffer(renderer: RendererAgg) -> NDArray[np.uint8]:
    """The RGBA pixel buffer of an Agg renderer, top row first (writable view)."""
    # buffer_rgba has no type hints: bind it to a typed name before the call.
    buffer_rgba: Callable[[], memoryview] = renderer.buffer_rgba
    return np.asarray(buffer_rgba())


def _agg_over(color: NDArray[np.int32], alpha: NDArray[np.int32], pixel: NDArray[np.int32]) -> NDArray[np.int32]:
    """
    Agg's draw_image result for a straight-alpha RGBA image (color, alpha) over opaque pixels, with the same rounding.

    out = (((c << 8) - 255 p) a + (255 p << 8)) // (65280 + a); alpha 255 copies the color.
    """
    blended: NDArray[np.int32] = ((color * 256 - pixel * 255) * alpha + pixel * 65280) // (65280 + alpha)
    return np.where(alpha == 255, color, blended)


# _FadeImage: matplotlib resamples strips of this width (pixels). The last
# column of a strip can differ from the full image, unless it is the image's
# right edge; the other columns are the same.
FADE_STRIP_WIDTH = 4
# Columns at each image edge that can differ from the other columns (for
# example transparent when the image edge is near a pixel centre).
FADE_EDGE_COLUMNS = 2
# Below this image width (pixels) the plain drawing is used.
FADE_MIN_FAST_WIDTH = 4 * FADE_STRIP_WIDTH
# Pixel rows of the fade blended in one band (render.bands).
FADE_BAND_ROWS = 64


type _BlendFade = Callable[[Buffer, Buffer, Buffer, int, int], None]


@dataclass(frozen=True, slots=True)
class FadeBlend:
    """
    What a _FadeImage blends on an Agg canvas (the fast path), in pixels, y down.

    The region [x0, x1) x [y0, y1) is opaque. Each pixel takes its straight-alpha
    source RGBA from its edge block if its column is in one (left: columns
    [left_x, left_x + left.shape[1]), right likewise), else from its row
    (rows[y - y0]); _agg_over is the blend. The columns [inner_x0, inner_x1)
    are the ones between the edge blocks.
    """

    x0: int
    y0: int
    x1: int
    y1: int
    rows: NDArray[np.uint8]  # (y1 - y0, 4)
    inner_x0: int
    inner_x1: int
    left_x: int
    left: NDArray[np.uint8]  # (y1 - y0, columns, 4)
    right_x: int
    right: NDArray[np.uint8]  # (y1 - y0, columns, 4)


class FadeRecorder:
    """
    An Agg renderer that records fades instead of blending them (render.native_poster).

    A _FadeImage drawn on it hands its FadeBlend to record_fade; it never touches the pixel buffer.
    """

    def record_fade(self, fade: FadeBlend) -> None:
        raise NotImplementedError


@cache
def _native_blend_fade() -> _BlendFade | None:
    """maptoposter_native.blend_fade, or None for the numpy blend (render.native.native_module)."""
    native = native_module()
    if native is None:
        return None
    blend_fade: _BlendFade = native.blend_fade
    return blend_fade


class _FadeImage(AxesImage):
    """
    A gradient fade (create_gradient_fade): one color and one alpha per pixel row.

    On the Agg canvas, matplotlib resamples only three narrow strips of the
    image: at the left edge, at the centre and at the right edge. The edge
    columns come from the edge strips; all other columns are the same as the
    centre one. Each pixel row of the centre column is blended over the full
    width with a lookup table and Agg's integer formula (_agg_over). The
    pixels are the same as the plain AxesImage drawing, which resamples the
    full width. Other renderers (SVG, PDF) use the plain drawing. With the
    optional native extension (_native_blend_fade) Rust applies the lookup
    tables (the same pixels), on threads above the size of
    bands.BANDS_PARALLEL_MIN_PIXELS.
    """

    @override
    def draw(self, renderer: RendererBase) -> None:
        if not self.get_visible():
            return
        if isinstance(renderer, RendererAgg) and self._draw_agg(renderer):
            return
        super().draw(renderer)

    def _agg_fade(self, width: int, height: int) -> FadeBlend | bool:
        """
        What the fast path blends on a width x height Agg canvas (FadeBlend).

        True if it blends nothing, False if the plain drawing must be used instead.
        """
        clip = self.get_clip_box()
        if clip is None or not self.get_clip_on() or self.get_clip_path() is not None or self.get_alpha() is not None:
            return False
        left, right, bottom, top = self.get_extent()
        in_bbox = Bbox(np.array([[left, bottom], [right, top]]))
        out_bbox = TransformedBbox(in_bbox, self.get_transform())
        clipped = Bbox.intersection(out_bbox, clip)
        if clipped is None:
            return True
        source = self.get_array()
        if clipped.width < FADE_MIN_FAST_WIDTH or source is None:
            return False
        # _make_image (matplotlib's resampling) has no type hints: bind it to a typed name before the call.
        make_image: Callable[[ArrayLike, Bbox, TransformedBbox, Bbox], tuple[NDArray[np.uint8] | None, float, float, object]]
        make_image = getattr(self, "_make_image")
        # (pixels top row first, left pixel column, top pixel row) of each strip.
        strips: list[tuple[NDArray[np.uint8], int, int]] = []
        for x in (clipped.x0, (clipped.x0 + clipped.x1 - FADE_STRIP_WIDTH) / 2, clipped.x1 - FADE_STRIP_WIDTH):
            strip = Bbox(np.array([[x, clip.y0], [x + FADE_STRIP_WIDTH, clip.y1]]))
            image, image_x, image_y, _ = make_image(source, in_bbox, out_bbox, strip)
            if image is None:
                return True
            # Image row 0 is the bottom pixel row. Agg's draw_image truncates the position (C casts).
            strips.append((np.asarray(image)[::-1], int(image_x), int(height - (image_y + image.shape[0]))))
        (left_strip, image_x0, image_top), (centre, _, _), (right_strip, right_x, _) = strips
        image_x1 = right_x + right_strip.shape[1]
        # The image pixels inside Agg's clip box (rounded, inclusive).
        x0 = max(image_x0, math.floor(clip.x0 + 0.5), 0)
        x1 = min(image_x1, math.floor(clip.x1 + 0.5) + 1, width)
        y0 = max(image_top, math.floor(height - clip.y1 + 0.5), 0)
        y1 = min(image_top + centre.shape[0], math.floor(height - clip.y0 + 0.5) + 1, height)
        if x1 <= x0 or y1 <= y0:
            return True
        rows = slice(y0 - image_top, y1 - image_top)
        # The edge columns inside [x0, x1): (first column, pixels) of each edge.
        edges: list[tuple[int, NDArray[np.uint8]]] = []
        for edge_x, edge in ((image_x0, left_strip[:, :FADE_EDGE_COLUMNS]),
                             (image_x1 - FADE_EDGE_COLUMNS, right_strip[:, -FADE_EDGE_COLUMNS:])):
            e0 = max(edge_x, x0)
            e1 = max(min(edge_x + FADE_EDGE_COLUMNS, x1), e0)
            edges.append((e0, edge[rows, e0 - edge_x:e1 - edge_x]))
        (left_x, left_pixels), (right_x0, right_pixels) = edges
        return FadeBlend(
            x0=x0, y0=y0, x1=x1, y1=y1, rows=centre[rows, 0],
            inner_x0=max(x0, image_x0 + FADE_EDGE_COLUMNS), inner_x1=min(x1, image_x1 - FADE_EDGE_COLUMNS),
            left_x=left_x, left=left_pixels, right_x=right_x0, right=right_pixels,
        )

    def _draw_agg(self, renderer: RendererAgg) -> bool:
        """Blend into the Agg buffer (or record, for a FadeRecorder). False if the plain drawing must be used instead."""
        height, width = int(renderer.height), int(renderer.width)
        fade = self._agg_fade(width, height)
        if isinstance(fade, bool):
            return fade
        if isinstance(renderer, FadeRecorder):
            renderer.record_fade(fade)
            return True
        buf = _agg_buffer(renderer)
        y0, y1, x0, x1 = fade.y0, fade.y1, fade.x0, fade.x1
        if not (buf[y0:y1, x0:x1, 3] == 255).all():
            return False
        for edge_x, edge in ((fade.left_x, fade.left), (fade.right_x, fade.right)):
            if edge.shape[1]:
                pixels = edge.astype(np.int32)
                block = buf[y0:y1, edge_x:edge_x + edge.shape[1], :3]
                block[...] = _agg_over(pixels[..., :3], pixels[..., 3:], block.astype(np.int32))
        # Between the edge columns: one lookup table per run of equal rows.
        region = buf[y0:y1, fade.inner_x0:fade.inner_x1]
        src = fade.rows
        starts = np.flatnonzero(np.r_[True, (src[1:] != src[:-1]).any(axis=1)])
        pixel = np.arange(256, dtype=np.int32)[None, :, None]
        tables = _agg_over(src[starts, None, :3].astype(np.int32), src[starts, None, 3:].astype(np.int32), pixel).astype(np.uint8)
        blend_fade = _native_blend_fade()
        if blend_fade is not None:
            blend_fade(region, tables, starts, FADE_BAND_ROWS, band_threads(height * width))
            return True
        ends = [*starts[1:], len(src)]

        def blend(band: slice) -> None:
            # The runs that have rows in this band, cut to the band.
            for index in range(int(np.searchsorted(starts, band.start, side="right")) - 1, len(starts)):
                if starts[index] >= band.stop:
                    break
                block = region[max(starts[index], band.start):min(ends[index], band.stop)]
                for channel in range(3):
                    block[..., channel] = tables[index, :, channel][block[..., channel]]

        map_row_bands(blend, len(src), FADE_BAND_ROWS, height * width)
        return True


def create_gradient_fade(ax: Axes, color: str, location: str = "bottom", zorder: float = 10) -> None:
    """
    Creates a fade effect at the top or bottom of the map.

    The image is one column of 256 RGBA rows, one row per 8-bit alpha level,
    drawn with nearest-neighbour resampling. Each pixel row then changes by at
    most one level: no colour banding. A colormapped image with the default
    interpolation gives steps of two levels and costs more CPU.

    On the Agg canvas (PNG) the image is a _FadeImage: the same pixels as the
    plain AxesImage drawing for less CPU, because matplotlib resamples three
    narrow strips instead of the full width, and each pixel row (one color and
    alpha) is blended with a lookup table. SVG and PDF use the plain drawing.
    """
    rgb = np.round(np.array(mcolors.to_rgb(color)) * 255)
    gradient = np.empty((256, 1, 4), dtype=np.uint8)
    gradient[:, :, :3] = rgb

    if location == "bottom":
        gradient[:, 0, 3] = np.arange(255, -1, -1)
        extent_y_start: float = 0
        extent_y_end = 0.25
    else:
        gradient[:, 0, 3] = np.arange(256)
        extent_y_start = 0.75
        extent_y_end = 1.0

    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    y_range = ylim[1] - ylim[0]

    y_bottom = ylim[0] + y_range * extent_y_start
    y_top = ylim[0] + y_range * extent_y_end

    image = ax.imshow(
        gradient,
        extent=(xlim[0], xlim[1], y_bottom, y_top),
        aspect="auto",
        interpolation="nearest",
        zorder=zorder,
        origin="lower",
    )
    # Same image; only the PNG drawing is faster (see _FadeImage).
    image.__class__ = _FadeImage


def _add_fade_artists(ax: Axes, theme: Theme, svg_gid: Callable[[str, str], str | None]) -> None:
    """The bottom and top gradient fades (zorder 10), in that order."""
    create_gradient_fade(ax, theme["gradient_color"], location="bottom", zorder=10)
    ax.images[-1].set_gid(svg_gid("fade-bottom", "Fade: bottom"))
    create_gradient_fade(ax, theme["gradient_color"], location="top", zorder=10)
    ax.images[-1].set_gid(svg_gid("fade-top", "Fade: top"))
