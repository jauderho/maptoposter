"""
Poster text: the city name, country, coordinates and divider line, and the
credit line, with the default fonts (FONTS) and the script check for the city
name (is_latin_script).
"""

from collections.abc import Callable
from typing import TYPE_CHECKING

from matplotlib.axes import Axes
from matplotlib.font_manager import FontProperties

from maptoposter.fonts import load_fonts
from maptoposter.themes import Theme

# --topo only: the elevation data credit.
lazy from maptoposter import terrain

if TYPE_CHECKING:
    # Only used for type hints.
    from maptoposter.terrain import TerrainGrid

FONTS = load_fonts()


# Font loading is in maptoposter.fonts.


def is_latin_script(text: str) -> bool:
    """
    Check if text is primarily Latin script.
    Used to determine if letter-spacing should be applied to city names.

    :param text: Text to analyze
    :return: True if text is primarily Latin script, False otherwise
    """
    if not text:
        return True

    latin_count = 0
    total_alpha = 0

    for char in text:
        if char.isalpha():
            total_alpha += 1
            # Latin Unicode ranges:
            # - Basic Latin: U+0000 to U+007F
            # - Latin-1 Supplement: U+0080 to U+00FF
            # - Latin Extended-A: U+0100 to U+017F
            # - Latin Extended-B: U+0180 to U+024F
            if ord(char) < 0x250:
                latin_count += 1

    # If no alphabetic characters, default to Latin (numbers, symbols, etc.)
    if total_alpha == 0:
        return True

    # Consider it Latin if >80% of alphabetic characters are Latin
    return (latin_count / total_alpha) > 0.8


def coordinates_text(lat: float, lon: float) -> str:
    """The coordinates line: absolute degrees with the hemisphere letters (no minus sign)."""
    return f"{abs(lat):.4f}° {'N' if lat >= 0 else 'S'} / {abs(lon):.4f}° {'E' if lon >= 0 else 'W'}"


def _add_text_artists(
    ax: Axes,
    theme: Theme,
    point: tuple[float, float],
    display_city: str,
    display_country: str,
    fonts: dict[str, str] | None,
    scale_factor: float,
    svg_gid: Callable[[str, str], str | None],
) -> None:
    """The city name, country, coordinates and divider line (zorder 11); fonts falls back to FONTS."""
    # Base font sizes (at 12 inches width)
    base_main = 60
    base_sub = 22
    base_coords = 14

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
    else:
        # Fallback to system fonts
        font_sub = FontProperties(
            family="monospace", weight="normal", size=base_sub * scale_factor
        )
        font_coords = FontProperties(
            family="monospace", size=base_coords * scale_factor
        )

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

    coords = coordinates_text(*point)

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


def _add_attribution_artist(ax: Axes, theme: Theme, terrain_grid: TerrainGrid | None, svg_gid: Callable[[str, str], str | None]) -> None:
    """The credit line (bottom right, zorder 11): OpenStreetMap, plus the elevation data with a terrain grid."""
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
