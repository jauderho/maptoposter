"""
Poster text: the city name, country, coordinates and divider line, and the
credit line, with the default fonts (FONTS). The strings and font sizes are
those of render.text_content (is_latin_script is there too).
"""

from collections.abc import Callable
from typing import TYPE_CHECKING

from matplotlib.axes import Axes
from matplotlib.font_manager import FontProperties
from matplotlib.text import Text

from maptoposter.fonts import load_fonts
from maptoposter.render import text_content
from maptoposter.themes import Theme

# --topo only: the elevation data credit.
lazy from maptoposter import terrain

if TYPE_CHECKING:
    # Only used for type hints.
    from maptoposter.terrain import TerrainGrid

FONTS = load_fonts()


# Font loading is in maptoposter.fonts.


def _add_text_artists(
    ax: Axes,
    theme: Theme,
    point: tuple[float, float],
    display_city: str,
    display_country: str,
    fonts: dict[str, str] | None,
    scale_factor: float,
    svg_gid: Callable[[str, str], str | None],
) -> list[tuple[str, Text]]:
    """
    The city name, country, coordinates and divider line (zorder 11); fonts falls back to FONTS.

    Returns the texts and their roles (text_content.ROLE_*), in draw order.
    """
    # 4. Typography - use custom fonts if provided, otherwise use default FONTS
    active_fonts = fonts or FONTS
    if active_fonts:
        # font_main is calculated dynamically later based on length
        font_sub = FontProperties(
            fname=active_fonts["light"], size=text_content.country_font_size(scale_factor)
        )
        font_coords = FontProperties(
            fname=active_fonts["regular"], size=text_content.coordinates_font_size(scale_factor)
        )
    else:
        # Fallback to system fonts
        font_sub = FontProperties(
            family="monospace", weight="normal", size=text_content.country_font_size(scale_factor)
        )
        font_coords = FontProperties(
            family="monospace", size=text_content.coordinates_font_size(scale_factor)
        )

    # City name: letter spaced for Latin scripts; its font size from its length.
    spaced_city = text_content.city_text(display_city)
    adjusted_font_size = text_content.city_font_size(display_city, scale_factor)

    if active_fonts:
        font_main_adjusted = FontProperties(
            fname=active_fonts["bold"], size=adjusted_font_size
        )
    else:
        font_main_adjusted = FontProperties(
            family="monospace", weight="bold", size=adjusted_font_size
        )

    # --- BOTTOM TEXT ---
    city = ax.text(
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

    country = ax.text(
        0.5,
        0.10,
        text_content.country_text(display_country),
        transform=ax.transAxes,
        color=theme["text"],
        ha="center",
        fontproperties=font_sub,
        zorder=11,
        gid=svg_gid("text-country", "Text: country"),
    )

    coordinates = ax.text(
        0.5,
        0.07,
        text_content.coordinates_text(point),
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
    return [
        (text_content.ROLE_CITY, city),
        (text_content.ROLE_COUNTRY, country),
        (text_content.ROLE_COORDINATES, coordinates),
    ]


def _add_attribution_artist(ax: Axes, theme: Theme, terrain_grid: TerrainGrid | None, svg_gid: Callable[[str, str], str | None]) -> tuple[str, Text]:
    """
    The credit line (bottom right, zorder 11): OpenStreetMap, plus the elevation data with a terrain grid.

    Returns the text and its role (text_content.ROLE_ATTRIBUTION).
    """
    # --- ATTRIBUTION (bottom right) ---
    if FONTS:
        font_attr = FontProperties(fname=FONTS["light"], size=text_content.ATTRIBUTION_SIZE)
    else:
        font_attr = FontProperties(family="monospace", size=text_content.ATTRIBUTION_SIZE)

    credit = text_content.attribution_text(None if terrain_grid is None else terrain.ATTRIBUTION)
    attribution = ax.text(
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
    return text_content.ROLE_ATTRIBUTION, attribution
