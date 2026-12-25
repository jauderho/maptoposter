"""
RenderOptions: the render settings of one run, the same for every theme.

render_poster and the --all-themes worker (maptoposter.parallel) take one
RenderOptions plus the values that differ per theme (theme, output file and
the prepared bundle or its cache key). The object is pickled into each
process-pool task, so it stays a module-level class of this module.

A leaf module: it imports no other maptoposter module at run time. The
types of the fields are for the type checkers only.
"""

# No slots=True here or in the other modules of the warm path: dataclass then
# imports inspect (about 2 ms).
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    # Only used for type hints.
    import numpy as np
    from numpy.typing import NDArray

    from maptoposter.layers import LayersConfig
    from maptoposter.road_classes import RoadRender, RoadTwins
    from maptoposter.terrain import TerrainGrid
    from maptoposter.themes import Theme


@dataclass(frozen=True)
class RenderOptions:
    """
    Per-run render settings of render_poster.

    Attributes:
        point: (latitude, longitude) tuple for map center.
        dist: Compensated map radius in meters (same value passed to prepare_render_data).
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

    point: tuple[float, float]
    dist: float
    output_format: str
    layers_config: LayersConfig
    width: float = 12
    height: float = 16
    city: str = ""
    country: str = ""
    country_label: str | None = None
    name_label: str | None = None
    display_city: str | None = None
    display_country: str | None = None
    fonts: dict[str, str] | None = None
    road_render: RoadRender = "combined"
    road_twins: RoadTwins = "drop"
    no_text: bool = False
    svg_layers: bool = False
    routes: list[NDArray[np.float64]] | None = None
    terrain_grid: TerrainGrid | None = None
    contour_interval: float | None = None
    dpi: int = 300


@dataclass(frozen=True)
class ThemeJob:
    """One poster to render: the loaded theme and its output file."""

    theme: Theme
    output_file: str
