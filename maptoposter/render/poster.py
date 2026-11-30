"""
The poster: figure and axes, the map layers in draw order, and the save.

render_poster is a pure rendering step from the prepared bundle: no network
I/O and no graph projection, and the theme is passed in, so it is safe to run
in a worker process (--all-themes). The --topo, --gpx and --svg-layers
modules are lazy imports, used only when that option is on.
"""

import logging
import time
from typing import TYPE_CHECKING, Any

lazy from pyproj import Transformer
# --svg-layers only (post-processing of the saved SVG file).
lazy from maptoposter.render.svg import _add_svg_layers
# --topo only: contours and hillshade, and the elevation data credit.
lazy from maptoposter import terrain
lazy from maptoposter.render.terrain import _add_terrain_artists
# --gpx only.
lazy from maptoposter.render.routes import _add_route_artists

import matplotlib
import matplotlib.colors as mcolors
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from numpy.typing import NDArray

from maptoposter.layers import LayersConfig
from maptoposter.prepare import PreparedData
from maptoposter.render import png
from maptoposter.render.fades import create_gradient_fade
from maptoposter.render.roads import RoadRender, RoadTwins, _add_road_artists, _road_layer_id
from maptoposter.render.text import FONTS, is_latin_script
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

    # Layer 1: Polygons (matplotlib-native PathCollection - no geopandas import
    # needed on the render path; paths were built once in prepare_render_data).
    # Color resolution: theme[color_key], falling back to theme[fallback_key] if
    # given, else the layer is skipped entirely (e.g. the 17 existing themes have
    # no farmland/forest/grass keys, so those layers fall back to "parks").
    polygons = prepared["polygons"]
    for layer in layers_config["polygon_layers"]:
        paths = polygons.get(layer["name"])
        if not paths:
            continue
        fallback_key = layer.get("fallback_key")
        color = theme.get(layer["color_key"]) or (theme.get(fallback_key) if fallback_key else None)
        if not color:
            continue
        # autolim=False here and below: the axes limits are set explicitly
        # (set_xlim/set_ylim) after all layers are added, so the per-collection
        # data-limit scan is wasted work.
        ax.add_collection(
            PathCollection(
                paths, facecolor=color, edgecolor="none", zorder=layer["zorder"],
                gid=svg_gid(layer["name"], layer["name"].capitalize()),
            ),
            autolim=False,
        )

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

    # Layer 2b: configurable line layers (e.g. rail), each as its own
    # LineCollection at its configured zorder. If the theme defines the layer's
    # core_key (e.g. "rail_core"), draw a second, narrower LineCollection on top
    # in that color for a dual-stroke "neon" look; themes without the core key
    # (all 17 existing themes) just get the single-stroke line.
    line_data = prepared["lines"]
    for layer in layers_config["line_layers"]:
        segments = line_data.get(layer["name"])
        if not segments:
            continue
        fallback_key = layer.get("fallback_key")
        color = theme.get(layer["color_key"]) or (theme.get(fallback_key) if fallback_key else None)
        if not color:
            continue
        linewidth = layer["linewidth"] * scale_factor
        ax.add_collection(
            LineCollection(
                segments, colors=color, linewidths=linewidth, zorder=layer["zorder"],
                gid=svg_gid(layer["name"], layer["name"].capitalize()),
            ),
            autolim=False,
        )

        core_key = layer.get("core_key")
        core_color = theme.get(core_key) if core_key else None
        if core_color:
            core_width = linewidth * layer.get("core_width_ratio", 0.4)
            ax.add_collection(
                LineCollection(
                    segments,
                    colors=core_color,
                    linewidths=core_width,
                    zorder=layer["zorder"] + 0.01,
                    gid=svg_gid(f"{layer['name']}-core", f"{layer['name'].capitalize()}: core"),
                ),
                autolim=False,
            )

    # Determine cropping limits to maintain the poster aspect ratio
    crop_xlim, crop_ylim = get_crop_limits(prepared["crs"], point, fig, dist)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(crop_xlim)
    ax.set_ylim(crop_ylim)

    # Layer 2c: --gpx routes
    if routes:
        _add_route_artists(ax, routes, prepared["crs"], theme, scale_factor, crop_xlim, crop_ylim, svg_gid("route", "Route"))

    # Layer 3: Gradients (Top and Bottom)
    create_gradient_fade(ax, theme["gradient_color"], location="bottom", zorder=10)
    ax.images[-1].set_gid(svg_gid("fade-bottom", "Fade: bottom"))
    create_gradient_fade(ax, theme["gradient_color"], location="top", zorder=10)
    ax.images[-1].set_gid(svg_gid("fade-top", "Fade: top"))

    # The text is skipped for --no-text; the attribution below stays (OSM licence).
    if not no_text:
        # Base font sizes (at 12 inches width)
        base_main = 60
        base_sub = 22
        base_coords = 14
        base_attr = 8

        # 4. Typography - use custom fonts if provided, otherwise use default FONTS
        active_fonts = fonts or FONTS
        if active_fonts:
            # font_main is calculated dynamically later based on length
            font_sub = FontProperties(
                fname=active_fonts["light"], size=base_sub * scale_factor
            )
            font_coords = FontProperties(
                fname=active_fonts["regular"], size=base_coords * scale_factor
            )
            font_attr = FontProperties(
                fname=active_fonts["light"], size=base_attr * scale_factor
            )
        else:
            # Fallback to system fonts
            font_sub = FontProperties(
                family="monospace", weight="normal", size=base_sub * scale_factor
            )
            font_coords = FontProperties(
                family="monospace", size=base_coords * scale_factor
            )
            font_attr = FontProperties(family="monospace", size=base_attr * scale_factor)

        # Format city name based on script type
        # Latin scripts: apply uppercase and letter spacing for aesthetic
        # Non-Latin scripts (CJK, Thai, Arabic, etc.): no spacing, preserve case structure
        if is_latin_script(display_city):
            # Latin script: uppercase with letter spacing (e.g., "P  A  R  I  S")
            spaced_city = "  ".join(list(display_city.upper()))
        else:
            # Non-Latin script: no spacing, no forced uppercase
            # For scripts like Arabic, Thai, Japanese, etc.
            spaced_city = display_city

        # Dynamically adjust font size based on city name length to prevent truncation
        # We use the already scaled "main" font size as the starting point.
        base_adjusted_main = base_main * scale_factor
        city_char_count = len(display_city)

        # Heuristic: If length is > 10, start reducing.
        if city_char_count > 10:
            length_factor = 10 / city_char_count
            adjusted_font_size = max(base_adjusted_main * length_factor, 10 * scale_factor)
        else:
            adjusted_font_size = base_adjusted_main

        if active_fonts:
            font_main_adjusted = FontProperties(
                fname=active_fonts["bold"], size=adjusted_font_size
            )
        else:
            font_main_adjusted = FontProperties(
                family="monospace", weight="bold", size=adjusted_font_size
            )

        # --- BOTTOM TEXT ---
        ax.text(
            0.5,
            0.14,
            spaced_city,
            transform=ax.transAxes,
            color=theme["text"],
            ha="center",
            fontproperties=font_main_adjusted,
            zorder=11,
            gid=svg_gid("text-city", "Text: city"),
        )

        ax.text(
            0.5,
            0.10,
            display_country.upper(),
            transform=ax.transAxes,
            color=theme["text"],
            ha="center",
            fontproperties=font_sub,
            zorder=11,
            gid=svg_gid("text-country", "Text: country"),
        )

        lat, lon = point
        coords = (
            f"{lat:.4f}° N / {lon:.4f}° E"
            if lat >= 0
            else f"{abs(lat):.4f}° S / {lon:.4f}° E"
        )
        if lon < 0:
            coords = coords.replace("E", "W")

        ax.text(
            0.5,
            0.07,
            coords,
            transform=ax.transAxes,
            color=theme["text"],
            alpha=0.7,
            ha="center",
            fontproperties=font_coords,
            zorder=11,
            gid=svg_gid("text-coordinates", "Text: coordinates"),
        )

        ax.plot(
            [0.4, 0.6],
            [0.125, 0.125],
            transform=ax.transAxes,
            color=theme["text"],
            linewidth=1 * scale_factor,
            zorder=11,
            gid=svg_gid("text-divider", "Text: divider"),
        )

    # --- ATTRIBUTION (bottom right) ---
    if FONTS:
        font_attr = FontProperties(fname=FONTS["light"], size=8)
    else:
        font_attr = FontProperties(family="monospace", size=8)

    credit = "© OpenStreetMap contributors"
    if terrain_grid is not None:
        credit += f" · {terrain.ATTRIBUTION}"
    ax.text(
        0.98,
        0.02,
        credit,
        transform=ax.transAxes,
        color=theme["text"],
        alpha=0.5,
        ha="right",
        va="bottom",
        fontproperties=font_attr,
        zorder=11,
        gid=svg_gid("text-attribution", "Text: attribution"),
    )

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

    logger.info("✓ Done! Poster saved as %s", output_file)
    logger.debug("Render stage took %.2fs", time.perf_counter() - render_start)
