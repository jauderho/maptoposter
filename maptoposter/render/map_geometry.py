"""
Map geometry without matplotlib: the crop limits of the poster
(render.poster.get_crop_limits), and the gradient fades: their image, their
extent and what their fast path blends (render.fades) as a FADE record
(maptoposter-rs/FORMAT.md, as render.native_poster writes it).

render.poster and render.fades use these with matplotlib; render.cross_template
uses them to derive a capture with no matplotlib import.

No CLI switches: a library.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
from numpy.typing import NDArray

from maptoposter.render.capture_template import FADE_EDGE, FADE_HEAD

type Rect = tuple[float, float, float, float]
type Limits = tuple[tuple[float, float], tuple[float, float]]
type FadeLocation = Literal["bottom", "top"]
# make_image of a fade strip (x0, y0, x1, y1): (pixels with row 0 at the bottom or None, left pixel x, bottom pixel y).
type StripImage = Callable[[Rect], tuple[NDArray[np.uint8] | None, float, float]]

# _FadeImage: matplotlib resamples strips of this width (pixels). The last
# column of a strip can differ from the full image, unless it is the image's
# right edge; the other columns are the same.
FADE_STRIP_WIDTH: Final = 4
# Columns at each image edge that can differ from the other columns (for
# example transparent when the image edge is near a pixel centre).
FADE_EDGE_COLUMNS: Final = 2
# Below this image width (pixels) the plain drawing is used.
FADE_MIN_FAST_WIDTH: Final = 4 * FADE_STRIP_WIDTH
# The fades, in draw order (render.fades._add_fade_artists).
FADE_LOCATIONS: Final[tuple[FadeLocation, ...]] = ("bottom", "top")
# The part of the map height that each fade covers (bottom, top), in axes fractions.
_FADE_SPAN: Final[dict[FadeLocation, tuple[float, float]]] = {"bottom": (0, 0.25), "top": (0.75, 1.0)}


def crop_limits(center_xy: tuple[float, float], size_inches: tuple[float, float], dist: float) -> Limits:
    """
    The axes limits (xlim, ylim) of the poster: the square of radius dist around center_xy, cut to the poster aspect.

    Crop inward to preserve the aspect ratio while guaranteeing full coverage
    of the requested radius. size_inches: the figure size (Figure.get_size_inches).
    """
    center_x, center_y = center_xy
    fig_width, fig_height = size_inches
    aspect = fig_width / fig_height

    # Start from the *requested* radius
    half_x = dist
    half_y = dist

    # Cut inward to match aspect
    if aspect > 1:  # landscape → reduce height
        half_y = half_x / aspect
    else:  # portrait → reduce width
        half_x = half_y * aspect

    return (
        (center_x - half_x, center_x + half_x),
        (center_y - half_y, center_y + half_y),
    )


def fade_gradient(rgb: NDArray[np.floating] | tuple[int, int, int], location: FadeLocation) -> NDArray[np.uint8]:
    """
    The fade image: one column of 256 RGBA rows, one row per 8-bit alpha level (render.fades.create_gradient_fade).

    rgb: the 8-bit color (0-255 values). The bottom fade is opaque at its
    bottom row, the top fade at its top row (origin "lower").
    """
    gradient = np.empty((256, 1, 4), dtype=np.uint8)
    gradient[:, :, :3] = rgb
    gradient[:, 0, 3] = np.arange(255, -1, -1) if location == "bottom" else np.arange(256)
    return gradient


def fade_extent(xlim: tuple[float, float], ylim: tuple[float, float], location: FadeLocation) -> Rect:
    """The (left, right, bottom, top) data extent of a fade: the map width, a quarter of its height."""
    extent_y_start, extent_y_end = _FADE_SPAN[location]
    y_range = ylim[1] - ylim[0]
    y_bottom = ylim[0] + y_range * extent_y_start
    y_top = ylim[0] + y_range * extent_y_end
    return (xlim[0], xlim[1], y_bottom, y_top)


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


def fade_blend(clip: Rect, clipped_x: tuple[float, float], make_image: StripImage, width: int, height: int) -> FadeBlend | bool:
    """
    What the fast path of a fade blends on a width x height Agg canvas (FadeBlend), from three resampled strips.

    clip: the image's clip box (x0, y0, x1, y1), display pixels y up;
    clipped_x: (x0, x1) of the image's display box inside the clip box, at
    least FADE_MIN_FAST_WIDTH wide. make_image resamples the image in a strip.
    True if it blends nothing.
    """
    clip_x0, clip_y0, clip_x1, clip_y1 = clip
    left, right = clipped_x
    # (pixels top row first, left pixel column, top pixel row) of each strip.
    strips: list[tuple[NDArray[np.uint8], int, int]] = []
    for x in (left, (left + right - FADE_STRIP_WIDTH) / 2, right - FADE_STRIP_WIDTH):
        image, image_x, image_y = make_image((x, clip_y0, x + FADE_STRIP_WIDTH, clip_y1))
        if image is None:
            return True
        # Image row 0 is the bottom pixel row. Agg's draw_image truncates the position (C casts).
        strips.append((np.asarray(image)[::-1], int(image_x), int(height - (image_y + image.shape[0]))))
    (left_strip, image_x0, image_top), (centre, _, _), (right_strip, right_x, _) = strips
    image_x1 = right_x + right_strip.shape[1]
    # The image pixels inside Agg's clip box (rounded, inclusive).
    x0 = max(image_x0, math.floor(clip_x0 + 0.5), 0)
    x1 = min(image_x1, math.floor(clip_x1 + 0.5) + 1, width)
    y0 = max(image_top, math.floor(height - clip_y1 + 0.5), 0)
    y1 = min(image_top + centre.shape[0], math.floor(height - clip_y0 + 0.5) + 1, height)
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


def fade_payload(fade: FadeBlend) -> bytes:
    """The payload of the FADE record of a fade (after its record header)."""
    return b"".join((
        FADE_HEAD.pack(0, fade.x0, fade.y0, fade.x1, fade.y1, 0.0, 0.0, 0.0, 0.0),
        np.ascontiguousarray(fade.rows, dtype=np.uint8).tobytes(),
        FADE_EDGE.pack(fade.left_x, fade.left.shape[1]),
        np.ascontiguousarray(fade.left, dtype=np.uint8).tobytes(),
        FADE_EDGE.pack(fade.right_x, fade.right.shape[1]),
        np.ascontiguousarray(fade.right, dtype=np.uint8).tobytes(),
    ))
