"""
Polygon and line layers (layers.json): water, parks and the other polygon
layers as PathCollections, rail and the other line layers as LineCollections.
"""

from collections.abc import Callable

from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PathCollection

from maptoposter.layers import LayersConfig
from maptoposter.prepare import PreparedData
from maptoposter.themes import Theme


def _add_polygon_artists(
    ax: Axes,
    prepared: PreparedData,
    theme: Theme,
    layers_config: LayersConfig,
    svg_gid: Callable[[str, str], str | None],
) -> None:
    """Add one PathCollection per polygon layer that has paths and a theme color, at the layer's zorder."""
    # Layer 1: Polygons (matplotlib-native PathCollection - no geopandas import
    # needed on the render path; the Paths are built from the flat layer arrays).
    # Color resolution: theme[color_key], falling back to theme[fallback_key] if
    # given, else the layer is skipped entirely (e.g. the 17 existing themes have
    # no farmland/forest/grass keys, so those layers fall back to "parks").
    polygons = prepared["polygons"]
    for layer in layers_config["polygon_layers"]:
        layer_data = polygons.get(layer["name"])
        if not layer_data:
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
                layer_data.paths(), facecolor=color, edgecolor="none", zorder=layer["zorder"],
                gid=svg_gid(layer["name"], layer["name"].capitalize()),
            ),
            autolim=False,
        )


def _add_line_artists(
    ax: Axes,
    prepared: PreparedData,
    theme: Theme,
    layers_config: LayersConfig,
    scale_factor: float,
    svg_gid: Callable[[str, str], str | None],
) -> None:
    """Add one LineCollection per line layer that has segments and a theme color (plus its core stroke)."""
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
