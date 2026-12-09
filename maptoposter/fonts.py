"""
Font Management Module
Handles font loading, Google Fonts integration, and caching.
"""

import logging
import os
import re
from pathlib import Path

# PEP 810 lazy import: only download_google_font uses it, so loading the local
# Roboto fonts (the warm render path) does not import requests and urllib3.
lazy import requests

logger = logging.getLogger(__name__)

# The directory that holds the maptoposter package: the repo root of a
# checkout, or site-packages of an installed wheel.
_ROOT_DIR = Path(__file__).resolve().parent.parent
# Where an installed wheel keeps themes/, fonts/ and layers.json
# (pyproject.toml, [tool.hatch.build.targets.wheel.force-include]).
BUNDLED_DATA_DIR = _ROOT_DIR / "maptoposter_data"


def resource_path(name: str) -> str:
    """
    Path of a read-only program resource (themes, fonts, layers.json).

    The first that exists of: ./name (a checkout, or the user's own themes in
    the working directory), name in _ROOT_DIR (a checkout run from another
    directory), name in BUNDLED_DATA_DIR (an installed wheel, such as
    uvx maptoposter). If none exists: ./name.
    """
    for base in (Path(), _ROOT_DIR, BUNDLED_DATA_DIR):
        path = base / name
        if path.exists():
            return str(path)
    return name


FONTS_DIR = resource_path("fonts")
# Downloaded Google Fonts go to the working directory: the installed package
# directory can be read-only.
FONTS_CACHE_DIR = Path("fonts") / "cache"

WEIGHT_KEYS = {300: "light", 400: "regular", 700: "bold"}


def _cached_font_files(font_name_safe: str, weights: list[int]) -> dict[str, str] | None:
    """
    Font paths of all requested weights if each is already in FONTS_CACHE_DIR
    (a non-empty .woff2 or .ttf file), else None.
    """
    font_files = {}
    for weight in weights:
        weight_key = WEIGHT_KEYS.get(weight, "regular")
        for ext in ("woff2", "ttf"):
            font_path = FONTS_CACHE_DIR / f"{font_name_safe}_{weight_key}.{ext}"
            if font_path.is_file() and font_path.stat().st_size > 0:
                font_files[weight_key] = str(font_path)
                break
        else:
            return None
    return font_files


def download_google_font(font_family: str, weights: list[int] | None = None) -> dict[str, str] | None:
    """
    Download a font family from Google Fonts and cache it locally.
    Returns dict with font paths for different weights, or None if download fails.

    :param font_family: Google Fonts family name (e.g., 'Noto Sans JP', 'Open Sans')
    :param weights: List of font weights to download (300=light, 400=regular, 700=bold)
    :return: Dict with 'light', 'regular', 'bold' keys mapping to font file paths
    """
    if weights is None:
        weights = [300, 400, 700]
    logger.debug("Google Font request: family=%r weights=%s cache_dir=%s", font_family, weights, FONTS_CACHE_DIR)

    # Create fonts cache directory
    FONTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # Normalize font family name for file paths
    font_name_safe = font_family.replace(" ", "_").lower()

    cached = _cached_font_files(font_name_safe, weights)
    if cached is not None:
        # All weights on disk: no request to the Google Fonts API.
        for weight_key in cached:
            logger.info("  Using cached %s %s", font_family, weight_key)
        return _fill_missing_weights(cached)

    font_files = {}

    try:
        # Google Fonts API endpoint - request all weights at once
        weights_str = ";".join(map(str, weights))
        api_url = "https://fonts.googleapis.com/css2"

        # Use requests library for cleaner HTTP handling
        params = {"family": f"{font_family}:wght@{weights_str}"}
        headers = {
            "User-Agent": "Mozilla/5.0"  # Get .woff2 files (better compression)
        }

        # Fetch CSS file
        response = requests.get(api_url, params=params, headers=headers, timeout=10)
        response.raise_for_status()
        css_content = response.text

        # Parse CSS to extract weight-specific URLs
        # Google Fonts CSS has @font-face blocks with font-weight and src: url()
        weight_url_map = {}

        # Split CSS into font-face blocks
        font_face_blocks = re.split(r"@font-face\s*\{", css_content)

        for block in font_face_blocks[1:]:  # Skip first empty split
            # Extract font-weight
            weight_match = re.search(r"font-weight:\s*(\d+)", block)
            if not weight_match:
                continue

            weight = int(weight_match.group(1))

            # Extract URL (prefer woff2, fallback to ttf)
            url_match = re.search(r"url\((https://[^)]+\.(woff2|ttf))\)", block)
            if url_match:
                weight_url_map[weight] = url_match.group(1)

        # Download each weight
        for weight in weights:
            weight_key = WEIGHT_KEYS.get(weight, "regular")

            # Find URL for this weight
            weight_url = weight_url_map.get(weight)

            # If exact weight not found, try to find closest
            if not weight_url and weight_url_map:
                # Find closest weight
                closest_weight = min(
                    weight_url_map.keys(), key=lambda x: abs(x - weight)
                )
                weight_url = weight_url_map[closest_weight]
                logger.info(
                    "  Using weight %s for %s (requested %s not available)", closest_weight, weight_key, weight
                )

            if weight_url:
                # Determine file extension
                file_ext = "woff2" if weight_url.endswith(".woff2") else "ttf"

                # Download font file
                font_filename = f"{font_name_safe}_{weight_key}.{file_ext}"
                font_path = FONTS_CACHE_DIR / font_filename

                if not (font_path.is_file() and font_path.stat().st_size > 0):
                    logger.info("  Downloading %s %s (%s)...", font_family, weight_key, weight)
                    try:
                        font_response = requests.get(weight_url, timeout=10)
                        font_response.raise_for_status()
                        # Write a temp file, then rename: an interrupted download
                        # never leaves a partial font that the cache check accepts.
                        tmp_path = font_path.with_name(f".{font_filename}.{os.getpid()}.tmp")
                        try:
                            tmp_path.write_bytes(font_response.content)
                            os.replace(tmp_path, font_path)
                        finally:
                            tmp_path.unlink(missing_ok=True)
                    except Exception as e:  # noqa: BLE001 - a failed weight is skipped
                        logger.warning("  ⚠ Failed to download %s: %s", weight_key, e)
                        continue
                else:
                    logger.info("  Using cached %s %s", font_family, weight_key)

                font_files[weight_key] = str(font_path)

        return _fill_missing_weights(font_files) if font_files else None

    except Exception as e:  # noqa: BLE001 - any download error falls back to the bundled fonts
        logger.warning("⚠ Error downloading Google Font '%s': %s", font_family, e)
        return None


def _fill_missing_weights(font_files: dict[str, str]) -> dict[str, str]:
    """Use the regular font (or, without one, the first font) for each missing weight."""
    # Ensure we have at least regular weight
    if "regular" not in font_files and font_files:
        # Use first available as regular
        font_files["regular"] = next(iter(font_files.values()))
        logger.info("  Using %s weight as regular", next(iter(font_files)))

    # If we don't have all three weights, duplicate available ones
    if "bold" not in font_files and "regular" in font_files:
        font_files["bold"] = font_files["regular"]
        logger.info("  Using regular weight as bold")
    if "light" not in font_files and "regular" in font_files:
        font_files["light"] = font_files["regular"]
        logger.info("  Using regular weight as light")
    return font_files


def default_font_paths() -> dict[str, str]:
    """The paths of the local Roboto fonts (load_fonts without a family), whether they exist or not."""
    return {
        "bold": str(Path(FONTS_DIR) / "Roboto-Bold.ttf"),
        "regular": str(Path(FONTS_DIR) / "Roboto-Regular.ttf"),
        "light": str(Path(FONTS_DIR) / "Roboto-Light.ttf"),
    }


def load_fonts(font_family: str | None = None) -> dict[str, str] | None:
    """
    Load fonts from local directory or download from Google Fonts.
    Returns dict with font paths for different weights.

    :param font_family: Google Fonts family name (e.g., 'Noto Sans JP', 'Open Sans').
                       If None, uses local Roboto fonts.
    :return: Dict with 'bold', 'regular', 'light' keys mapping to font file paths,
             or None if all loading methods fail
    """
    # If custom font family specified, try to download from Google Fonts
    if font_family and font_family.lower() != "roboto":
        logger.info("Loading Google Font: %s", font_family)
        fonts = download_google_font(font_family)
        if fonts:
            logger.info("✓ Font '%s' loaded successfully", font_family)
            return fonts

        logger.warning("⚠ Failed to load '%s', falling back to local Roboto", font_family)

    # Default: Load local Roboto fonts
    fonts = default_font_paths()

    # Verify fonts exist
    for path in fonts.values():
        if not Path(path).exists():
            logger.warning("⚠ Font not found: %s", path)
            return None

    return fonts
