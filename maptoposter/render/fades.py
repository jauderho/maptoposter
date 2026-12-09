"""
Gradient fades: the top and bottom fade images, and the Agg buffer helpers
(_agg_buffer, _agg_over) that the fast PNG drawing of the fade (_FadeImage)
and of the --topo hillshade (render.terrain) use.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING, override

import matplotlib.colors as mcolors
import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.image import AxesImage
from matplotlib.transforms import Bbox, TransformedBbox
from numpy.typing import ArrayLike, NDArray

from maptoposter.render.bands import map_row_bands
from maptoposter.render.map_geometry import (
    FADE_MIN_FAST_WIDTH,
    FadeBlend,
    FadeLocation,
    Rect,
    fade_blend,
    fade_extent,
    fade_gradient,
)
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


# Pixel rows of the fade blended in one band (render.bands).
FADE_BAND_ROWS = 64


class FadeRecorder:
    """
    An Agg renderer that records fades instead of blending them (render.native_poster).

    A _FadeImage drawn on it hands its FadeBlend to record_fade; it never touches the pixel buffer.
    """

    def record_fade(self, fade: FadeBlend) -> None:
        raise NotImplementedError


class _FadeImage(AxesImage):
    """
    A gradient fade (create_gradient_fade): one color and one alpha per pixel row.

    On the Agg canvas, matplotlib resamples only three narrow strips of the
    image: at the left edge, at the centre and at the right edge. The edge
    columns come from the edge strips; all other columns are the same as the
    centre one. Each pixel row of the centre column is blended over the full
    width with a lookup table and Agg's integer formula (_agg_over). The
    pixels are the same as the plain AxesImage drawing, which resamples the
    full width. Other renderers (SVG, PDF) use the plain drawing.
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
        make_image = getattr(self, "_make_image")  # noqa: B009 - private matplotlib method, not in the stubs

        def strip_image(strip: Rect) -> tuple[NDArray[np.uint8] | None, float, float]:
            x0, y0, x1, y1 = strip
            image, image_x, image_y, _ = make_image(source, in_bbox, out_bbox, Bbox(np.array([[x0, y0], [x1, y1]])))
            return image, image_x, image_y

        return fade_blend((clip.x0, clip.y0, clip.x1, clip.y1), (clipped.x0, clipped.x1), strip_image, width, height)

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
    # Any location other than "bottom" is the top fade.
    where: FadeLocation = "bottom" if location == "bottom" else "top"
    gradient = fade_gradient(rgb, where)
    left, right, y_bottom, y_top = fade_extent(ax.get_xlim(), ax.get_ylim(), where)

    image = ax.imshow(
        gradient,
        extent=(left, right, y_bottom, y_top),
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
