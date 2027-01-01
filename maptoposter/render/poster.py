"""
The poster: figure and axes, the map layers in draw order, and the save.

render_poster is a pure rendering step from the prepared bundle: no network
I/O and no graph projection, and the theme is passed in, so it is safe to run
in a worker process (--all-themes). The --topo, --gpx and --svg-layers
modules are lazy imports, used only when that option is on.

A native poster whose capture is in the capture cache (render.capture_cache)
is rendered from it, with no figure.
"""

from maptoposter.render import matplotlib_docs  # noqa: F401, I001 - before the matplotlib modules
import logging
from collections.abc import Callable
from functools import partial
from typing import Any

import matplotlib
import matplotlib.colors as mcolors
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from maptoposter.options import RenderOptions
from maptoposter.prepare import PreparedData, project_center
from maptoposter.render import (
    capture_cache,
    capture_template,
    cross_template,
    native_poster,
    png,
    text_content,
)
from maptoposter.render.areas import (
    _add_line_artists,
    _add_polygon_artists,
    _fill_line_segments,
)
from maptoposter.render.capture_cache import (
    CapturedPoster,
    NativeJob,
    NativeRender,
    log_done,
    log_saving,
    log_start,
)
from maptoposter.render.fades import _add_fade_artists
from maptoposter.render.map_geometry import crop_limits
from maptoposter.render.native import render_threads
from maptoposter.render.roads import (
    _add_road_artists,
    _fill_combined_road_paths,
    _fill_separate_road_paths,
    _road_layer_id,
)
from maptoposter.render.text import _add_attribution_artist, _add_text_artists
from maptoposter.road_classes import ROAD_CLASSES
from maptoposter.themes import Theme

# --gpx only.
lazy from maptoposter.render.routes import _add_route_artists

# --svg-layers only (post-processing of the saved SVG file).
lazy from maptoposter.render.svg import _add_svg_layers

# --topo only: contours and hillshade.
lazy from maptoposter.render.terrain import _add_terrain_artists

logger = logging.getLogger(__name__)

# The Agg backend: a spawned --all-themes worker of python -m maptoposter
# imports this module, not maptoposter.cli. Nothing here uses pyplot.
matplotlib.use("Agg")

# Slightly more aggressive path simplification than the 0.111 default. Measured
# effect on this project's output: RMSE 0.0 vs default (0 pixels differ) and a
# small (~2%, within run-to-run noise here) warm single-theme render time win.
# Set at import: every matplotlib render imports this module before it builds
# a Path (polygon layers build theirs at draw time, PolygonLayer.paths()).
matplotlib.rcParams["path.simplify_threshold"] = 1.0


def get_crop_limits(
    crs: Any,
    center_lat_lon: tuple[float, float],
    fig: Figure,
    dist: float,
    center_xy: tuple[float, float] | None = None,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """
    Crop inward to preserve aspect ratio while guaranteeing
    full coverage of the requested radius.

    Args:
        crs: Projected CRS (as used by the graph/prepared bundle) to project the
            center point into.
        center_lat_lon: (latitude, longitude) of the map center.
        fig: Matplotlib figure (used for its aspect ratio).
        dist: Requested radius in meters.
        center_xy: The center already projected into crs (PreparedData["center_xy"]).
            None projects center_lat_lon with pyproj (project_center).
    """
    # The prepared bundle is keyed by the center point, so its stored center is
    # this point's; project it only for a bundle without one.
    center = center_xy if center_xy is not None else project_center(crs, *center_lat_lon)
    fig_width, fig_height = fig.get_size_inches()
    return crop_limits(center, (fig_width, fig_height), dist)


def render_poster(
    prepared: PreparedData, theme: Theme, output_file: str, options: RenderOptions, *, defer_native: bool = False
) -> NativeJob | None:
    """
    Render a complete map poster (roads, polygon/line layers, typography) from
    prepared data.

    Pure rendering step: no network I/O and no graph projection. Safe to call from a
    worker process since `theme` is passed explicitly rather than read from a global.

    A poster the native renderer draws is rendered from its cached capture
    if there is one (render.capture_cache), or from the capture derived from
    its template (render.capture_template), with no figure. Else its capture
    is written to the cache, and the template of its map if it has none.

    Args:
        prepared: Bundle returned by prepare_render_data().
        theme: Theme dict (as returned by load_theme()).
        output_file: Path where poster will be saved.
        options: The render settings of the run (RenderOptions), the same for every theme.
        defer_native: For a poster the native renderer draws, return its NativeJob
            after the capture instead of rendering it (--all-themes renders it on a
            thread). Every other poster is saved here, and None is returned.
    """
    render_start = log_start(theme, output_file, options)
    # The native PNG renderer (render.native_poster) or matplotlib's Agg.
    native_reason = native_poster.ineligible_reason(prepared, theme, options)
    capture_key = None
    if native_reason is not None:
        logger.debug("Native render: off (%s)", native_reason)
    else:
        bundle_path = prepared["bundle_path"]  # Eligible: the bundle file exists.
        capture_key = capture_cache.capture_key(bundle_path, theme, options)
        cached = None if capture_key is None else capture_template.load_or_derive(capture_key, bundle_path, theme, options)
        render_png = native_poster._native_render_poster_png()
        if cached is not None and render_png is not None:
            log_saving(output_file)
            cached_job = NativeJob(
                output_file, NativeRender(render_png, bundle_path, cached),
                lambda: draw_matplotlib(prepared, theme, output_file, options), render_start,
            )
            if defer_native:
                return cached_job
            cached_job.render_now(render_threads(), png.png_threads())
            return None

    job = _draw(prepared, theme, output_file, options, render_start, native_reason is None, capture_key, defer_native)
    if job is not None:
        return job
    log_done(output_file, render_start)
    return None


def draw_matplotlib(prepared: PreparedData, theme: Theme, output_file: str, options: RenderOptions) -> None:
    """Draw and save the poster with matplotlib, not the native renderer: the fallback of a failed native render of a cached capture."""
    _draw(prepared, theme, output_file, options, 0.0, native=False, capture_key=None, defer_native=False)


def _draw(
    prepared: PreparedData, theme: Theme, output_file: str, options: RenderOptions, render_start: float,
    native: bool, capture_key: str | None, defer_native: bool,
) -> NativeJob | None:
    """
    Build the poster figure and save it (render_poster without the capture cache lookup).

    With native (an eligible poster), the native renderer draws it, and its
    capture goes to the cache with capture_key (with the template of its map,
    render.capture_template). Returns the NativeJob of a deferred native
    poster (defer_native), else None.
    """
    fig, native_map, svg_layers, svg_labels = _figure(prepared, theme, options, native)
    if native_map is not None and capture_key is not None:
        native_map.capture_key = capture_key
        native_map.on_capture = lambda captured: _save_template(prepared, theme, options, captured, native_map.capture)

    captured = _save_poster(
        fig, theme, output_file, options.output_format, svg_layers, svg_labels, options.dpi, native_map,
        defer_native=defer_native,
    )
    if captured is not None:
        on_capture = None if native_map is None else native_map.on_capture
        return NativeJob(
            output_file, captured, lambda: _save_png_matplotlib(fig, theme, output_file, options.dpi, native_map), render_start,
            None if on_capture is None else partial(on_capture, captured.poster),
        )
    return None


def _save_template(
    prepared: PreparedData, theme: Theme, options: RenderOptions, captured: CapturedPoster,
    capture: native_poster.Capture | None,
) -> None:
    """
    After a native capture: the template of its map (render.capture_template) and its x-template
    (render.cross_template, from capture's contexts), if there are none; never raises.
    """
    bundle_path = prepared["bundle_path"]  # A native poster: the bundle file exists.

    def capture_with(center_xy: tuple[float, float], other: Theme, other_options: RenderOptions) -> CapturedPoster | None:
        fig, other_map, _, _ = _figure({**prepared, "center_xy": center_xy}, other, other_options, native=True)
        if other_map is None:
            return None
        return native_poster.captured_poster(fig, other["bg"], other_options.dpi, other_map)

    center = prepared.get("center_xy") or project_center(prepared["crs"], *options.point)
    try:
        capture_template.save(bundle_path, theme, options, captured, lambda probe: capture_with(center, probe, options))
    except Exception as e:  # noqa: BLE001 - the template is optional: the poster is rendered anyway.
        logger.debug("Capture template: not made (%s: %s)", type(e).__name__, e)
    try:
        cross_template.save(
            theme, options, captured, None if capture is None else capture.text_context,
            None if capture is None else capture.map_context, bundle_path, center, capture_with,
        )
    except Exception as e:  # noqa: BLE001 - the x-template is optional: the poster is rendered anyway.
        logger.debug("X-template: not made (%s: %s)", type(e).__name__, e)


def _figure(
    prepared: PreparedData, theme: Theme, options: RenderOptions, native: bool
) -> tuple[Figure, native_poster.NativeMap | None, bool, dict[str, str]]:
    """
    The poster figure, not saved: (figure, its NativeMap with native else None, svg_layers, svg labels).

    With native, the road and line collections have stand-in paths (NativeMap.fill_paths).
    """
    # --svg-layers: gid (SVG group id) and layer label of each artist.
    svg_layers = options.svg_layers and options.output_format.lower() == "svg"
    svg_labels: dict[str, str] = {}

    def svg_gid(gid: str, label: str) -> str | None:
        """Gid for an artist (its label recorded), or None without svg_layers."""
        if not svg_layers:
            return None
        svg_labels[gid] = label
        return gid

    # Handle display names for i18n support
    display_city, display_country = text_content.display_names(options)

    fig, ax = _new_figure(theme, options.width, options.height, svg_gid)

    polygon_artists = _add_polygon_artists(ax, prepared, theme, options.layers_config, svg_gid)

    # Calculate scale factor based on smaller dimension (reference 12 inches).
    # Used both for text sizing and for road/line-layer linewidth scaling (issue #125).
    scale_factor = text_content.scale_factor(options.width, options.height)

    # Layer 1b: --topo hillshade and contours
    contours = None
    if options.terrain_grid is not None:
        contours = _add_terrain_artists(
            ax, options.terrain_grid, theme, scale_factor, options.contour_interval,
            (svg_gid("hillshade", "Hillshade"), svg_gid("contours", "Contours")),
        )

    # Layer 2: Roads with hierarchy coloring
    # For the native renderer, the road and line collections get stand-in
    # paths: it builds them from the bundle. fill_paths sets the real ones
    # if matplotlib draws the poster after all.
    defer_paths = native
    road_artists = _add_road_artists(
        ax, prepared, theme, scale_factor, options.road_render, options.road_twins, svg_layers, defer_paths
    )
    for road_class in ROAD_CLASSES:
        svg_gid(_road_layer_id(road_class), f"Roads: {road_class}")

    line_artists = _add_line_artists(ax, prepared, theme, options.layers_config, scale_factor, svg_gid, defer_paths)
    native_map = None
    if defer_paths:

        def fill_paths() -> None:
            if options.road_render == "separate":
                for _, collection in road_artists:
                    _fill_separate_road_paths(prepared, theme, scale_factor, options.road_twins, collection)
            else:
                _fill_combined_road_paths(prepared, options.road_twins, road_artists)
            _fill_line_segments(prepared, line_artists)

        native_map = native_poster.native_map(
            prepared, options.road_twins, polygon_artists, road_artists, line_artists, fill_paths,
            [] if contours is None else [contours],
        )

    crop_xlim, crop_ylim = _set_map_limits(ax, fig, prepared, options.point, options.dist)

    # Layer 2c: --gpx routes
    if options.routes:
        route_artist = _add_route_artists(
            ax, options.routes, prepared["crs"], theme, scale_factor, crop_xlim, crop_ylim, svg_gid("route", "Route")
        )
        if native_map is not None:
            native_map.add_path_records(route_artist)

    # Layer 3: Gradients (Top and Bottom)
    _add_fade_artists(ax, theme, svg_gid)

    # The text is skipped for --no-text; the attribution below stays (OSM licence).
    texts = []
    if not options.no_text:
        texts = _add_text_artists(ax, theme, options.point, display_city, display_country, options.fonts, scale_factor, svg_gid)
    texts.append(_add_attribution_artist(ax, theme, options.terrain_grid, svg_gid))
    if native_map is not None:
        for role, text in texts:
            native_map.add_text(text, role)
    return fig, native_map, svg_layers, svg_labels


def _new_figure(theme: Theme, width: float, height: float, svg_gid: Callable[[str, str], str | None]) -> tuple[Figure, Axes]:
    """The poster figure on an Agg canvas and its map axes (full figure, no ticks, spines or margins)."""
    # A Figure on an Agg canvas, not pyplot: same figure as plt.subplots with
    # the Agg backend, without importing pyplot or keeping a figure manager.
    # PosterCanvas is FigureCanvasAgg plus the capture of the native renderer.
    fig = Figure(figsize=(width, height), facecolor=theme["bg"])
    native_poster.PosterCanvas(fig)
    ax = fig.add_subplot()
    ax.set_facecolor(theme["bg"])
    ax.set_position((0.0, 0.0, 1.0, 1.0))
    fig.set_gid(svg_gid("poster", "Poster"))
    fig.patch.set_gid(svg_gid("background", "Background"))
    ax.set_gid(svg_gid("map", "Map"))
    ax.patch.set_gid(svg_gid("map-background", "Map background"))

    # Match osmnx's ox.plot_graph/_config_ax axes configuration: no margins, no
    # visible spines/ticks/axis. Without this, matplotlib's default tick labels
    # (large projected-CRS coordinate numbers) extend well past the plot area and
    # get included in the bbox_inches="tight" crop, inflating the saved image.
    ax.margins(0)
    ax.tick_params(which="both", direction="in")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)

    return fig, ax


def _set_map_limits(
    ax: Axes, fig: Figure, prepared: PreparedData, point: tuple[float, float], dist: float
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Set the axes limits to the crop of the poster aspect (get_crop_limits); returns them (xlim, ylim)."""
    # Determine cropping limits to maintain the poster aspect ratio
    crop_xlim, crop_ylim = get_crop_limits(prepared["crs"], point, fig, dist, prepared.get("center_xy"))
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(crop_xlim)
    ax.set_ylim(crop_ylim)
    return crop_xlim, crop_ylim


def _save_poster(
    fig: Figure,
    theme: Theme,
    output_file: str,
    output_format: str,
    svg_layers: bool,
    svg_labels: dict[str, str],
    dpi: int,
    native: native_poster.NativeMap | None = None,
    *,
    defer_native: bool = False,
) -> NativeRender | None:
    """
    Save the figure: an RGB PNG (opaque background) or matplotlib's PNG, SVG (with --svg-layers post-processing) or PDF.

    With native (an eligible PNG poster), the native renderer draws the PNG;
    matplotlib draws it if that is not supported or fails (native_poster.save_png).
    With defer_native, a poster the native renderer can draw is captured, not
    rendered: its NativeRender is returned. Otherwise None.
    """
    # 5. Save
    log_saving(output_file)

    fmt = output_format.lower()

    if fmt == "png":
        # Avoid bbox_inches="tight": it re-draws the figure at screen DPI to
        # measure content, then draws AGAIN at the target DPI. Setting the
        # figure's DPI to the print DPI first and measuring once with
        # get_tightbbox() gives an identical crop for a single draw pass.
        # Calling fig.savefig() directly (instead of plt.savefig()) also
        # avoids pyplot's post-save draw_idle() redraw.
        fig.set_dpi(dpi)
        if native is not None:
            if defer_native:
                captured = native_poster.capture_png(fig, theme["bg"], dpi, native)
                if captured is not None:
                    return captured
            elif native_poster.save_png(fig, theme["bg"], output_file, dpi, native):
                return None
        _save_png_matplotlib(fig, theme, output_file, dpi, native)
    else:
        if svg_layers:
            # Draw each image (fade) on its own, with its gid: the SVG backend
            # otherwise merges the two fades into one image with no id.
            fig.suppressComposite = True
        # Vector formats (svg/pdf) aren't the hot path; keep the original,
        # well-tested bbox_inches="tight" behavior for them to avoid parity risk.
        fig.savefig(
            output_file,
            format=fmt,
            facecolor=theme["bg"],
            bbox_inches="tight",
            pad_inches=0.05,
        )
        if svg_layers:
            _add_svg_layers(output_file, svg_labels)
    return None


def _save_png_matplotlib(fig: Figure, theme: Theme, output_file: str, dpi: int, native: native_poster.NativeMap | None) -> None:
    """Save the PNG drawn by matplotlib (fig at dpi): native's stand-in paths filled first, if any."""
    if native is not None:
        native.fill_paths()
    bbox = fig.get_tightbbox().padded(0.05)
    if mcolors.to_rgba(theme["bg"])[3] == 1.0:
        # Opaque background: every pixel is opaque, so an RGB PNG is lossless.
        png._save_png_rgb(fig, output_file, theme["bg"], bbox, dpi)
    else:
        fig.savefig(
            output_file,
            format="png",
            facecolor=theme["bg"],
            bbox_inches=bbox,
            dpi=dpi,
            pil_kwargs={"compress_level": png.PNG_COMPRESS_LEVEL},
        )
