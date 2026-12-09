"""
Poster themes: the Theme JSON type, theme loading and the theme list.

Themes are JSON files in THEMES_DIR (themes/). Readers use THEMES_DIR of this
module, so a test that patches it here reaches every reader.
"""

import json
import logging
from pathlib import Path
from typing import NotRequired, ReadOnly, TypedDict, cast

from maptoposter.config import FILE_ENCODING
from maptoposter.fonts import resource_path

logger = logging.getLogger(__name__)

THEMES_DIR = resource_path("themes")


class Theme(TypedDict):
    """Theme JSON (themes/*.json). Colors are any matplotlib color string."""

    bg: ReadOnly[str]
    text: ReadOnly[str]
    gradient_color: ReadOnly[str]
    water: ReadOnly[str]
    parks: ReadOnly[str]
    road_motorway: ReadOnly[str]
    road_primary: ReadOnly[str]
    road_secondary: ReadOnly[str]
    road_tertiary: ReadOnly[str]
    road_residential: ReadOnly[str]
    road_default: ReadOnly[str]
    name: NotRequired[ReadOnly[str]]
    description: NotRequired[ReadOnly[str]]
    # Optional layer colors, looked up through PolygonLayer/LineLayer color_key,
    # fallback_key and core_key.
    farmland: NotRequired[ReadOnly[str]]
    forest: NotRequired[ReadOnly[str]]
    grass: NotRequired[ReadOnly[str]]
    rail: NotRequired[ReadOnly[str]]
    rail_core: NotRequired[ReadOnly[str]]
    ocean: NotRequired[ReadOnly[str]]
    # Optional --gpx route color; falls back to "text".
    route: NotRequired[ReadOnly[str]]
    # --topo colors; both fall back to "text".
    contour: NotRequired[ReadOnly[str]]
    hillshade: NotRequired[ReadOnly[str]]


def get_available_themes() -> list[str]:
    """
    Scans the themes directory and returns a list of available theme names.
    """
    if not Path(THEMES_DIR).exists():
        Path(THEMES_DIR).mkdir(parents=True, exist_ok=True)
        return []

    themes: list[str] = []
    for file in sorted(p.name for p in Path(THEMES_DIR).iterdir()):
        if file.endswith(".json"):
            theme_name = file[:-5]  # Remove .json extension
            themes.append(theme_name)
    return themes


def _theme_file(theme_name: str) -> str:
    return str(Path(THEMES_DIR) / f"{theme_name}.json")


def read_theme_file(theme_name: str) -> Theme | None:
    """The theme JSON of theme_name, or None if it has no file. Logs nothing (load_theme logs)."""
    theme_file = _theme_file(theme_name)
    if not Path(theme_file).exists():
        return None
    with Path(theme_file).open(encoding=FILE_ENCODING) as f:
        return cast("Theme", json.load(f))


def log_loaded_theme(theme: Theme, theme_name: str) -> None:
    """The lines load_theme logs for a theme read from its file."""
    logger.info("✓ Loaded theme: %s", theme.get("name", theme_name))
    if "description" in theme:
        logger.info("  %s", theme["description"])


def load_theme(theme_name: str = "terracotta") -> Theme:
    """
    Load theme from JSON file in themes directory.
    """
    theme = read_theme_file(theme_name)

    if theme is None:
        theme_file = _theme_file(theme_name)
        logger.warning("⚠ Theme file '%s' not found. Using default terracotta theme.", theme_file)
        # Fallback to embedded terracotta theme
        return {
            "name": "Terracotta",
            "description": "Mediterranean warmth - burnt orange and clay tones on cream",
            "bg": "#F5EDE4",
            "text": "#8B4513",
            "gradient_color": "#F5EDE4",
            "water": "#A8C4C4",
            "parks": "#E8E0D0",
            "road_motorway": "#A0522D",
            "road_primary": "#B8653A",
            "road_secondary": "#C9846A",
            "road_tertiary": "#D9A08A",
            "road_residential": "#E5C4B0",
            "road_default": "#D9A08A",
        }

    log_loaded_theme(theme, theme_name)
    return theme


def list_themes() -> None:
    """List all available themes with descriptions."""
    available_themes = get_available_themes()
    if not available_themes:
        print("No themes found in 'themes/' directory.")
        return

    print("\nAvailable Themes:")
    print("-" * 60)
    for theme_name in available_themes:
        theme_path = str(Path(THEMES_DIR) / f"{theme_name}.json")
        try:
            with Path(theme_path).open(encoding=FILE_ENCODING) as f:
                theme_data = json.load(f)
                display_name = theme_data.get('name', theme_name)
                description = theme_data.get('description', '')
        except (OSError, json.JSONDecodeError):
            display_name = theme_name
            description = ""
        print(f"  {theme_name}")
        print(f"    {display_name}")
        if description:
            print(f"    {description}")
        print()
