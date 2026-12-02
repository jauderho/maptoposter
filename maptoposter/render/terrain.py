"""
--topo drawing: the hillshade overlay (_HillshadeImage) and the contour lines
of a terrain grid. Imported by render_poster only when a terrain grid is given.
"""

import math
from collections.abc import Buffer, Callable
from functools import cache
from typing import TYPE_CHECKING, cast, override

# Contour levels (--topo only).
lazy from maptoposter import terrain

import matplotlib.colors as mcolors
import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.image import AxesImage
from numpy.typing import NDArray

from maptoposter.render.bands import band_threads, map_row_bands
from maptoposter.render.fades import _agg_buffer
from maptoposter.render.native import native_module
from maptoposter.render.native_poster import HillshadeBlend, HillshadeRecorder
from maptoposter.themes import Theme

if TYPE_CHECKING:
    # Only used for type hints.
    from matplotlib.backend_bases import RendererBase
    from matplotlib.contour import ContourSet

    from maptoposter.terrain import TerrainGrid


# --topo drawing. Hillshade: a single-color overlay whose alpha grows with the
# shade (0 on flat ground and slopes facing the light), above the background
# and below water (0.5). Contours: above the polygon layers, below roads (1).
HILLSHADE_AZIMUTH_DEG = 315.0
HILLSHADE_ALTITUDE_DEG = 45.0
HILLSHADE_MAX_ALPHA = 0.25
# Real slopes at poster scale are shallow; exaggerate them so hills show.
HILLSHADE_VERT_EXAG = 3.0
HILLSHADE_ZORDER = 0.4
# Rows of the hillshade blended at once on the Agg canvas (bounds the temporary arrays).
HILLSHADE_BAND_ROWS = 64
CONTOUR_ZORDER = 0.9
# Alpha of contours drawn in the theme "text" color (no "contour" key).
CONTOUR_FALLBACK_ALPHA = 0.35
# Line widths before scale_factor, as for roads.
CONTOUR_WIDTH = 0.25
INDEX_CONTOUR_WIDTH = 0.5


def _hillshade_alpha(grid: TerrainGrid) -> NDArray[np.float64]:
    """
    Overlay alpha (0..HILLSHADE_MAX_ALPHA) of a terrain grid: shade relative to flat ground.

    Same normals and light direction as matplotlib's LightSource.hillshade,
    without its per-image contrast stretch (which would tint flat ground).
    Sea (< 0 m) is drawn flat.
    """
    light = mcolors.LightSource(azdeg=HILLSHADE_AZIMUTH_DEG, altdeg=HILLSHADE_ALTITUDE_DEG)
    elevation = np.maximum(grid.elevation.astype(np.float64), 0.0) * HILLSHADE_VERT_EXAG
    # Row 0 is south, so the y spacing is positive (LightSource assumes north-up rows).
    e_dy, e_dx = np.gradient(elevation, float(grid.y[1] - grid.y[0]), float(grid.x[1] - grid.x[0]))
    normal = np.stack([-e_dx, -e_dy, np.ones_like(elevation)], axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    direction = light.direction
    intensity = normal @ direction
    shade = np.clip(1.0 - intensity / direction[2], 0.0, 1.0)
    alpha: NDArray[np.float64] = shade * HILLSHADE_MAX_ALPHA
    return alpha


def _upsample_bilinear(grid: NDArray[np.float32], u: NDArray[np.float64], v: NDArray[np.float64]) -> NDArray[np.float32]:
    """grid sampled at fractional columns u and rows v (bilinear, edges clamped): shape (len(v), len(u))."""
    ny, nx = grid.shape
    u = np.clip(u, 0.0, nx - 1.0)
    v = np.clip(v, 0.0, ny - 1.0)
    c0 = np.minimum(u.astype(np.intp), max(nx - 2, 0))
    r0 = np.minimum(v.astype(np.intp), max(ny - 2, 0))
    fu = (u - c0).astype(np.float32)
    fv = (v - r0).astype(np.float32)[:, None]
    c1 = np.minimum(c0 + 1, nx - 1)
    r1 = np.minimum(r0 + 1, ny - 1)
    rows = grid[r0] * (1 - fv) + grid[r1] * fv
    out: NDArray[np.float32] = rows[:, c0] * (1 - fu) + rows[:, c1] * fu
    return out


type _BlendHillshade = Callable[[Buffer, Buffer, Buffer, Buffer, tuple[int, int, int], int, int], None]


@cache
def _native_blend_hillshade() -> _BlendHillshade | None:
    """maptoposter_native.blend_hillshade, or None for the numpy blend (render.native.native_module)."""
    native = native_module()
    if native is None:
        return None
    blend_hillshade: _BlendHillshade = native.blend_hillshade
    return blend_hillshade


class _HillshadeImage(AxesImage):
    """
    The --topo hillshade: one color whose alpha follows the shade (hillshade_alpha).

    On the Agg canvas (PNG) it is drawn by blending the color into the pixel
    buffer with numpy: a bilinear upsample of the alpha grid to the device
    pixels, then out = pixel + (color - pixel) * alpha in integer math.
    matplotlib's image path resamples and color-converts a full-poster RGBA
    float image instead: about 0.5 s CPU on a 12x16 in poster, against about
    0.1 s here. Other renderers (SVG, PDF) and pixels that are not opaque
    (a transparent theme background) use the plain AxesImage drawing.

    With the optional native extension (_native_blend_hillshade) Rust does the
    upsample and the blend in one pass over the pixels, with the same float32
    and integer steps (the same pixels), on threads above the size of
    bands.BANDS_PARALLEL_MIN_PIXELS.
    """

    hillshade_alpha: NDArray[np.float32]
    hillshade_rgb: tuple[int, int, int]

    @override
    def draw(self, renderer: RendererBase) -> None:
        if not self.get_visible():
            return
        if isinstance(renderer, RendererAgg) and self._draw_agg(renderer):
            return
        super().draw(renderer)

    def _blend(self, renderer: RendererAgg) -> HillshadeBlend | None:
        """What _draw_agg blends on the renderer's canvas, or None if no pixel is covered."""
        height, width = int(renderer.height), int(renderer.width)
        left, right, bottom, top = self.get_extent()
        (dx0, dy0), (dx1, dy1) = self.get_transform().transform(np.array([[left, bottom], [right, top]]))
        clip = self.get_clip_box() or self.axes.bbox
        x0 = max(math.floor(max(min(dx0, dx1), clip.x0)), 0)
        x1 = min(math.ceil(min(max(dx0, dx1), clip.x1)), width)
        y0 = max(math.floor(max(min(dy0, dy1), clip.y0)), 0)
        y1 = min(math.ceil(min(max(dy0, dy1), clip.y1)), height)
        if x1 <= x0 or y1 <= y0:
            return None
        ny, nx = self.hillshade_alpha.shape
        # Pixel centres in grid cell units (cell centres at 0..n-1); buffer rows go top-down.
        u = (np.arange(x0, x1) + 0.5 - dx0) / (dx1 - dx0) * nx - 0.5
        v = (np.arange(y1 - 1, y0 - 1, -1) + 0.5 - dy0) / (dy1 - dy0) * ny - 0.5
        return HillshadeBlend(x0, height - y1, x1, height - y0, self.hillshade_alpha, u, v, self.hillshade_rgb)

    def _draw_agg(self, renderer: RendererAgg) -> bool:
        """Blend into the Agg buffer (or record, for a HillshadeRecorder). False if the plain drawing must be used instead."""
        shade = self._blend(renderer)
        if shade is None:
            return True
        if isinstance(renderer, HillshadeRecorder):
            renderer.record_hillshade(shade)
            return True
        buf = _agg_buffer(renderer)
        height, width = buf.shape[:2]
        region = buf[shade.y0:shade.y1, shade.x0:shade.x1]
        if not (region[..., 3] == 255).all():
            return False
        # The same pixels as 32-bit words (one RGBA pixel each); the buffer is C-contiguous.
        region32 = buf.view(np.uint32)[shade.y0:shade.y1, shade.x0:shade.x1, 0]
        u, v = shade.u, shade.v
        blend_hillshade = _native_blend_hillshade()
        if blend_hillshade is not None:
            blend_hillshade(region, self.hillshade_alpha, u, v, self.hillshade_rgb, HILLSHADE_BAND_ROWS, band_threads(height * width))
            return True
        first = region32[0, 0]
        uniform = (region32 == first).all()
        if uniform:
            # Usual case: only the axes background is below (zorder < HILLSHADE_ZORDER),
            # so every pixel is one color. One table lookup per pixel: 257 alpha levels.
            levels = np.arange(257, dtype=np.int32)[:, None]
            pixel = region[0, 0].astype(np.int32)
            table = pixel + (((np.array(self.hillshade_rgb + (255,), dtype=np.int32) - pixel) * levels) >> 8)
            table[:, 3] = pixel[3]
            words = np.ascontiguousarray(table.astype(np.uint8)).view(np.uint32)[:, 0]

        # Bands of rows keep the float and index temporaries small at high dpi.
        def blend(rows: slice) -> None:
            alpha = (_upsample_bilinear(self.hillshade_alpha, u, v[rows]) * 256 + 0.5).astype(np.intp)
            if uniform:
                region32[rows] = words[alpha]
                return
            for channel, value in enumerate(self.hillshade_rgb):
                pixel = region[rows, :, channel].astype(np.int32)
                region[rows, :, channel] = pixel + (((value - pixel) * alpha) >> 8)

        map_row_bands(blend, len(v), HILLSHADE_BAND_ROWS, height * width)
        return True


def _add_terrain_artists(
    ax: Axes,
    grid: TerrainGrid,
    theme: Theme,
    scale_factor: float,
    contour_interval: float | None,
    gids: tuple[str | None, str | None] = (None, None),
) -> ContourSet | None:
    """
    Hillshade image and contour lines of a terrain grid (--topo). gids: SVG ids (hillshade, contours).

    Returns the contour lines (None without contour levels), for the native renderer (render.native_poster).
    """
    color = mcolors.to_rgb(theme.get("hillshade") or theme["text"])
    alpha = _hillshade_alpha(grid)
    rgba = np.empty((*grid.elevation.shape, 4))
    rgba[..., :3] = color
    rgba[..., 3] = alpha
    image = ax.imshow(rgba, extent=grid.extent, origin="lower", interpolation="bilinear", zorder=HILLSHADE_ZORDER, gid=gids[0])
    # Same image; only the PNG drawing is faster (see _HillshadeImage).
    image.__class__ = _HillshadeImage
    hillshade = cast(_HillshadeImage, image)
    hillshade.hillshade_alpha = alpha.astype(np.float32)
    hillshade.hillshade_rgb = (round(color[0] * 255), round(color[1] * 255), round(color[2] * 255))

    levels, is_index = terrain.contour_levels(grid.elevation, contour_interval)
    if not levels.size:
        return None
    contour_color = theme.get("contour")
    return ax.contour(
        grid.x,
        grid.y,
        grid.elevation,
        levels=levels,
        colors=contour_color or theme["text"],
        alpha=1.0 if contour_color else CONTOUR_FALLBACK_ALPHA,
        linewidths=np.where(is_index, INDEX_CONTOUR_WIDTH, CONTOUR_WIDTH) * scale_factor,
        zorder=CONTOUR_ZORDER,
        gid=gids[1],
    )
