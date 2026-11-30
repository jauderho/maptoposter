"""
The poster: figure and axes, the map layers in draw order, and the save.

render_poster is a pure rendering step from the prepared bundle: no network
I/O and no graph projection, and the theme is passed in, so it is safe to run
in a worker process (--all-themes). The --topo, --gpx and --svg-layers
modules are lazy imports, used only when that option is on.
"""

import logging
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

lazy from pyproj import Transformer
# --svg-layers only (post-processing of the saved SVG file).
lazy from maptoposter.render.svg import _add_svg_layers
# --topo only: contours and hillshade.
lazy from maptoposter.render.terrain import _add_terrain_artists
# --gpx only.
lazy from maptoposter.render.routes import _add_route_artists

import matplotlib
import matplotlib.colors as mcolors
import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numpy.typing import NDArray

from maptoposter.layers import LayersConfig
from maptoposter.prepare import PreparedData
from maptoposter.render import png
from maptoposter.render.areas import _add_line_artists, _add_polygon_artists
from maptoposter.render.fades import _add_fade_artists
from maptoposter.render.roads import RoadRender, RoadTwins, _add_road_artists, _road_layer_id
from maptoposter.render.text import _add_attribution_artist, _add_text_artists
from maptoposter.road_classes import ROAD_CLASSES
from maptoposter.themes import Theme

if TYPE_CHECKING:
    # Only used for type hints.
    from maptoposter.terrain import TerrainGrid

logger = logging.getLogger(__name__)

# Slightly more aggressive path simplification than the 0.111 default. Measured
# effect on this project's output: RMSE 0.0 vs default (0 pixels differ) and a
# small (~2%, within run-to-run noise here) warm single-theme render time win.
# Set at module level so spawned --all-themes worker processes inherit it too.
matplotlib.rcParams["path.simplify_threshold"] = 1.0


def get_crop_limits(
    crs: Any, center_lat_lon: tuple[float, float], fig: Figure, dist: float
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
    """
    lat, lon = center_lat_lon

    # Project center point into the prepared data's CRS. Uses pyproj directly
    # (already a transitive dependency via geopandas) instead of osmnx, so this
    # warm-path call doesn't need to import osmnx.
    center_x, center_y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon, lat)

    fig_width, fig_height = fig.get_size_inches()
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


def render_poster(
    prepared: PreparedData,
    theme: Theme,
    point: tuple[float, float],
    dist: float,
    output_file: str,
    output_format: str,
    layers_config: LayersConfig,
    width: float = 12,
    height: float = 16,
    city: str = "",
    country: str = "",
    country_label: str | None = None,
    name_label: str | None = None,
    display_city: str | None = None,
    display_country: str | None = None,
    fonts: dict[str, str] | None = None,
    road_render: RoadRender = "combined",
    road_twins: RoadTwins = "drop",
    no_text: bool = False,
    svg_layers: bool = False,
    routes: list[NDArray[np.float64]] | None = None,
    terrain_grid: TerrainGrid | None = None,
    contour_interval: float | None = None,
    dpi: int = 300,
) -> None:
    """
    Render a complete map poster (roads, polygon/line layers, typography) from
    prepared data.

    Pure rendering step: no network I/O and no graph projection. Safe to call from a
    worker process since `theme` is passed explicitly rather than read from a global.

    Args:
        prepared: Bundle returned by prepare_render_data().
        theme: Theme dict (as returned by load_theme()).
        point: (latitude, longitude) tuple for map center.
        dist: Compensated map radius in meters (same value passed to prepare_render_data).
        output_file: Path where poster will be saved.
        output_format: File format ('png', 'svg', or 'pdf').
        layers_config: Parsed layers.json (or DEFAULT_LAYERS_CONFIG). Cheap JSON, so it's
            re-read/passed in at render time rather than baked into the prepared bundle;
            supplies per-layer zorder/color-key/linewidth/core config.
        width: Poster width in inches (default: 12).
        height: Poster height in inches (default: 16).
        city: City name for display on poster.
        country: Country name for display on poster.
        country_label: Optional override for country text on poster.
        name_label: Optional override for city name.
        display_city: Optional explicit display name for city (i18n).
        display_country: Optional explicit display name for country (i18n).
        fonts: Optional font paths dict; falls back to module-level FONTS.
        road_render: "combined" (default) or "separate"; see _add_road_artists.
        road_twins: "drop" (default) or "keep"; see _road_twin_flags.
        no_text: Leave out the city, country and coordinates text and the divider line.
            The OpenStreetMap attribution always stays.
        svg_layers: SVG only: one Inkscape layer (labelled <g>, stable id) per
            drawn layer (each road class, polygon and line layer, fade and text).
            Ignored for png and pdf.
        routes: Optional --gpx polylines of (lat, lon) points (load_gpx); see _add_route_artists.
        terrain_grid: Elevation grid for --topo (terrain.load_terrain); None
            (default) draws no hillshade or contours.
        contour_interval: Contour interval in meters; None picks one from the
            elevation range (terrain.auto_contour_interval).
        dpi: PNG resolution (default: 300). Ignored for svg and pdf.
    """
    # --svg-layers: gid (SVG group id) and layer label of each artist.
    svg_layers = svg_layers and output_format.lower() == "svg"
    svg_labels: dict[str, str] = {}

    def svg_gid(gid: str, label: str) -> str | None:
        """Gid for an artist (its label recorded), or None without svg_layers."""
        if not svg_layers:
            return None
        svg_labels[gid] = label
        return gid

    # Handle display names for i18n support
    # Priority: display_city/display_country > name_label/country_label > city/country
    display_city = display_city or name_label or city
    display_country = display_country or country_label or country

    render_start = time.perf_counter()
    logger.info("Rendering '%s' poster for %s, %s...", theme.get("name", "theme"), city, country)
    logger.debug("Render: format=%s size=%sx%s in output=%s", output_format, width, height, output_file)

    fig, ax = _new_figure(theme, width, height, svg_gid)

    _add_polygon_artists(ax, prepared, theme, layers_config, svg_gid)

    # Calculate scale factor based on smaller dimension (reference 12 inches).
    # Used both for text sizing and for road/line-layer linewidth scaling (issue #125).
    scale_factor = min(height, width) / 12.0

    # Layer 1b: --topo hillshade and contours
    if terrain_grid is not None:
        _add_terrain_artists(
            ax, terrain_grid, theme, scale_factor, contour_interval,
            (svg_gid("hillshade", "Hillshade"), svg_gid("contours", "Contours")),
        )

    # Layer 2: Roads with hierarchy coloring
    _add_road_artists(ax, prepared, theme, scale_factor, road_render, road_twins, svg_layers)
    for road_class in ROAD_CLASSES:
        svg_gid(_road_layer_id(road_class), f"Roads: {road_class}")

    _add_line_artists(ax, prepared, theme, layers_config, scale_factor, svg_gid)

    crop_xlim, crop_ylim = _set_map_limits(ax, fig, prepared, point, dist)

    # Layer 2c: --gpx routes
    if routes:
        _add_route_artists(ax, routes, prepared["crs"], theme, scale_factor, crop_xlim, crop_ylim, svg_gid("route", "Route"))

    # Layer 3: Gradients (Top and Bottom)
    _add_fade_artists(ax, theme, svg_gid)

    # The text is skipped for --no-text; the attribution below stays (OSM licence).
    if not no_text:
        _add_text_artists(ax, theme, point, display_city, display_country, fonts, scale_factor, svg_gid)
    _add_attribution_artist(ax, theme, terrain_grid, svg_gid)

    _save_poster(fig, theme, output_file, output_format, svg_layers, svg_labels, dpi)

    logger.info("✓ Done! Poster saved as %s", output_file)
    logger.debug("Render stage took %.2fs", time.perf_counter() - render_start)


def _new_figure(theme: Theme, width: float, height: float, svg_gid: Callable[[str, str], str | None]) -> tuple[Figure, Axes]:
    """The poster figure on an Agg canvas and its map axes (full figure, no ticks, spines or margins)."""
    # A Figure on an Agg canvas, not pyplot: same figure as plt.subplots with
    # the Agg backend, without importing pyplot or keeping a figure manager.
    fig = Figure(figsize=(width, height), facecolor=theme["bg"])
    FigureCanvasAgg(fig)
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
    crop_xlim, crop_ylim = get_crop_limits(prepared["crs"], point, fig, dist)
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
) -> None:
    """Save the figure: an RGB PNG (opaque background) or matplotlib's PNG, SVG (with --svg-layers post-processing) or PDF."""
    # 5. Save
    logger.info("Saving to %s...", output_file)

    fmt = output_format.lower()

    if fmt == "png":
        # Avoid bbox_inches="tight": it re-draws the figure at screen DPI to
        # measure content, then draws AGAIN at the target DPI. Setting the
        # figure's DPI to the print DPI first and measuring once with
        # get_tightbbox() gives an identical crop for a single draw pass.
        # Calling fig.savefig() directly (instead of plt.savefig()) also
        # avoids pyplot's post-save draw_idle() redraw.
        fig.set_dpi(dpi)
        bbox = fig.get_tightbbox().padded(0.05)
        if mcolors.to_rgba(theme["bg"])[3] == 1.0:
            # Opaque background: every pixel is opaque, so an RGB PNG is lossless.
            png._save_png_rgb(fig, output_file, theme["bg"], bbox, dpi)
        else:
            fig.savefig(
                output_file,
                format=fmt,
                facecolor=theme["bg"],
                bbox_inches=bbox,
                dpi=dpi,
                pil_kwargs={"compress_level": png.PNG_COMPRESS_LEVEL},
            )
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
