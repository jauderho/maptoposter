"""
--gpx route artists. Imported by render_poster only when routes are given.
"""

import logging
from typing import Any

lazy from pyproj import Transformer

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from numpy.typing import NDArray

from maptoposter.themes import Theme

logger = logging.getLogger(__name__)

# Route line width in points at the 12 in reference size (scaled like roads).
ROUTE_LINEWIDTH = 2.0
# Above roads (1) and line layers (~1.05), below the gradient fades (10) and text (11).
ROUTE_ZORDER = 9


def _add_route_artists(
    ax: Axes,
    routes: list[NDArray[np.float64]],
    crs: Any,
    theme: Theme,
    scale_factor: float,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    gid: str | None = None,
) -> LineCollection:
    """
    Add the --gpx routes ((lat, lon) arrays from load_gpx) as one LineCollection at ROUTE_ZORDER; returns it.

    Color: theme "route", else theme "text". Logs a warning when no route point
    is inside xlim/ylim (the map area); the routes are still drawn.
    """
    lat = np.concatenate([route[:, 0] for route in routes])
    lon = np.concatenate([route[:, 1] for route in routes])
    x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon, lat)
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    inside = (x >= xlim[0]) & (x <= xlim[1]) & (y >= ylim[0]) & (y <= ylim[1])
    if not inside.any():
        logger.warning("⚠ No GPX route point is inside the map area; check the map center and --distance.")
    segments = np.split(np.column_stack((x, y)), np.cumsum([len(route) for route in routes])[:-1])
    collection = LineCollection(
        segments,
        colors=theme.get("route") or theme["text"],
        linewidths=ROUTE_LINEWIDTH * scale_factor,
        capstyle="round",
        joinstyle="round",
        zorder=ROUTE_ZORDER,
        gid=gid,
    )
    ax.add_collection(collection, autolim=False)
    return collection
