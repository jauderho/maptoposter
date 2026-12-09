"""
The poster text without matplotlib: the strings and font sizes of the city
name, country, coordinates and credit line, and the script check for the city
name (is_latin_script).

render.text draws these texts with matplotlib and render.text_model draws
them without it. Both get the strings and sizes from this module. So do
render.poster and render.cross_template for the names shown (display_names)
and the scale of the text (scale_factor).
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    # Only used for type hints.
    from maptoposter.options import RenderOptions

# The roles of the poster texts, in draw order.
ROLE_CITY = "city"
ROLE_COUNTRY = "country"
ROLE_COORDINATES = "coordinates"
ROLE_ATTRIBUTION = "attribution"

# Base font sizes in points, at 12 inches width (scaled by the scale factor).
BASE_MAIN = 60
BASE_SUB = 22
BASE_COORDS = 14
# The credit line is not scaled.
ATTRIBUTION_SIZE = 8

ATTRIBUTION = "© OpenStreetMap contributors"


def display_names(options: RenderOptions) -> tuple[str, str]:
    """
    The city and country names on the poster (i18n).

    Priority: display_city/display_country > name_label/country_label > city/country.
    """
    display_city = options.display_city or options.name_label or options.city
    display_country = options.display_country or options.country_label or options.country
    return display_city, display_country


def scale_factor(width: float, height: float) -> float:
    """The scale of the text and of the road and line widths: the smaller poster side over 12 inches (the reference)."""
    return min(height, width) / 12.0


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


def city_text(display_city: str) -> str:
    """The city name as drawn: Latin script upper case with letter spacing, other scripts as given."""
    # Latin scripts: apply uppercase and letter spacing for aesthetic
    # Non-Latin scripts (CJK, Thai, Arabic, etc.): no spacing, preserve case structure
    if is_latin_script(display_city):
        # Latin script: uppercase with letter spacing (e.g., "P  A  R  I  S")
        return "  ".join(list(display_city.upper()))
    # Non-Latin script: no spacing, no forced uppercase
    # For scripts like Arabic, Thai, Japanese, etc.
    return display_city


def city_font_size(display_city: str, scale_factor: float) -> float:
    """The city name's font size in points: smaller for long names, to prevent truncation."""
    # We use the already scaled "main" font size as the starting point.
    base_adjusted_main = BASE_MAIN * scale_factor
    city_char_count = len(display_city)

    # Heuristic: If length is > 10, start reducing.
    if city_char_count > 10:
        length_factor = 10 / city_char_count
        return max(base_adjusted_main * length_factor, 10 * scale_factor)
    return base_adjusted_main


def country_text(display_country: str) -> str:
    """The country as drawn (upper case)."""
    return display_country.upper()


def country_font_size(scale_factor: float) -> float:
    return BASE_SUB * scale_factor


def coordinates_text(point: tuple[float, float]) -> str:
    """The coordinates line of (lat, lon): 4 decimals, N/S and E/W."""
    lat, lon = point
    coords = (
        f"{lat:.4f}° N / {lon:.4f}° E"
        if lat >= 0
        else f"{abs(lat):.4f}° S / {lon:.4f}° E"
    )
    if lon < 0:
        coords = coords.replace("E", "W")
    return coords


def coordinates_font_size(scale_factor: float) -> float:
    return BASE_COORDS * scale_factor


def attribution_text(elevation_credit: str | None) -> str:
    """The credit line: OpenStreetMap, plus the elevation data credit (--topo) if given."""
    credit = ATTRIBUTION
    if elevation_credit is not None:
        credit += f" · {elevation_credit}"
    return credit
