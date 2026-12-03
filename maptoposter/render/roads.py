"""
Road artists: the --road-render and --road-twins modes, the road class colors
and the road layer (one compound path per road class, or one path per edge).
"""

import itertools
import logging
from typing import Literal

import matplotlib
import matplotlib.colors as mcolors
import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import Collection, LineCollection, PathCollection
from matplotlib.path import Path as MplPath
from numpy.typing import NDArray

from maptoposter.prepare import PreparedData
from maptoposter.road_classes import _BASE_ROAD_WIDTHS, ROAD_CLASSES
from maptoposter.themes import Theme

logger = logging.getLogger(__name__)

# --road-render modes. "separate": one LineCollection with one path per edge,
# in edge order (classes interleaved). "combined": one compound path per road
# class (see _combined_road_paths); faster, but not pixel-identical.
type RoadRender = Literal["separate", "combined"]
ROAD_RENDER_MODES: tuple[RoadRender, ...] = ("separate", "combined")
# Class draw order of "combined" mode: minor roads first, major roads on top.
# "default" goes under "residential" (same width; residential is the more
# specific class).
_COMBINED_ROAD_ORDER: tuple[str, ...] = ("default", "residential", "tertiary", "secondary", "primary", "motorway")
# --road-twins modes. The street network has one edge per direction of a
# two-way street (u->v and v->u, same coordinates reversed). "keep" draws both;
# "drop" draws the first of each pair only (see _road_twin_flags).
type RoadTwins = Literal["keep", "drop"]
ROAD_TWIN_MODES: tuple[RoadTwins, ...] = ("keep", "drop")
# Width multipliers for --road-twins drop, in both road render modes. A two-way
# street drawn twice (keep) blends its anti-aliased edges twice and looks
# heavier; drawn once it loses ink. Measured on Boston, Hong Kong, New York and
# Tokyo (noir and forest, road ink = sum of |poster - poster without roads|):
# without these factors drop keeps 0.86 of the ink of thin roads (mostly
# two-way), 0.95-0.97 of mid roads and 1.00 of major roads (mostly oneway).
# With them each class is within 1.2% of keep. Not applied with keep: combined
# keep is already 2-7% heavier than separate keep.
_TWIN_DROP_WIDTH_SCALE: frozendict[str, float] = frozendict({
    "motorway": 1.00,
    "primary": 1.00,
    "secondary": 1.04,
    "tertiary": 1.04,
    "residential": 1.18,
    "default": 1.18,
})


# The stand-in path of a road collection whose geometry the native renderer
# builds from the bundle (defer_paths, render.native_poster): no vertices.
_NO_PATH = MplPath(np.zeros((0, 2)))
# The same for the "separate" LineCollection: one segment with no vertices.
_NO_SEGMENTS = [np.zeros((0, 2))]
# The label of the "separate" collection in the result of _add_road_artists
# (defer_paths); the "combined" ones are labelled with their road class.
SEPARATE_ROADS = "separate"


def _theme_road_colors(theme: Theme) -> dict[str, str]:
    """Map road-class labels to this theme's colors."""
    return {
        "motorway": theme["road_motorway"],
        "primary": theme["road_primary"],
        "secondary": theme["road_secondary"],
        "tertiary": theme["road_tertiary"],
        "residential": theme["road_residential"],
        "default": theme["road_default"],
    }


def _road_layer_id(road_class: str) -> str:
    """SVG layer id of a road class (--svg-layers), e.g. "roads-motorway"."""
    return f"roads-{road_class}"


def _road_segments(prepared: PreparedData, edges: NDArray[np.intp] | None = None) -> list[np.ndarray]:
    """Nx2 views of the road edges (all edges, or the given edge indices), for LineCollection."""
    coords = prepared["road_coords"]
    bounds = prepared["road_offsets"].tolist()
    if edges is None:
        return [coords[a:b] for a, b in itertools.pairwise(bounds)]
    return [coords[bounds[i]:bounds[i + 1]] for i in edges.tolist()]


def _combined_road_paths(
    coords: np.ndarray, offsets: np.ndarray, classes: np.ndarray, edges: NDArray[np.bool_]
) -> list[tuple[str, MplPath]]:
    """
    Build one compound path per road class, for --road-render combined.

    Each selected edge becomes one MOVETO followed by LINETOs. Edges keep their
    order inside a class. Classes come in _COMBINED_ROAD_ORDER; classes with no
    vertices are left out. Edges with fewer than two points draw nothing (as
    in a LineCollection). NaN vertices are kept: Agg breaks the line at them,
    as it does for the per-edge paths. Built with numpy only (no per-edge
    objects).

    Args:
        coords: (V, 2) road coordinates (PreparedData["road_coords"]).
        offsets: (E + 1,) edge offsets into coords.
        classes: (E,) road class codes (index into ROAD_CLASSES).
        edges: (E,) True for the edges to draw.

    Returns:
        (road class, compound path) pairs in draw order.
    """
    lengths = np.diff(offsets)
    codes = np.full(len(coords), MplPath.LINETO, dtype=MplPath.code_type)
    codes[offsets[:-1][lengths > 0]] = MplPath.MOVETO
    # Per vertex: class code of its edge, or a code no class has for edges not drawn.
    vertex_class = np.repeat(np.where(edges, classes, len(ROAD_CLASSES)), lengths)
    paths: list[tuple[str, MplPath]] = []
    for road_class in _COMBINED_ROAD_ORDER:
        mask = vertex_class == ROAD_CLASSES.index(road_class)
        if mask.any():
            paths.append((road_class, MplPath(coords[mask], codes[mask])))
    return paths


def _combined_road_classes(offsets: np.ndarray, classes: np.ndarray, edges: NDArray[np.bool_]) -> list[str]:
    """The road classes of _combined_road_paths (same arguments), in the same order, without building the paths."""
    drawn = classes[edges & (np.diff(offsets) > 0)]
    present = np.bincount(drawn, minlength=len(ROAD_CLASSES)) > 0
    return [c for c in _COMBINED_ROAD_ORDER if present[ROAD_CLASSES.index(c)]]


def _road_draw_mask(prepared: PreparedData, road_twins: RoadTwins) -> NDArray[np.bool_]:
    """True for the road edges drawn with road_twins (all, or not the twins)."""
    classes = prepared["road_classes"]
    return ~prepared["road_twins"] if road_twins == "drop" else np.ones(len(classes), dtype=bool)


def _fill_combined_road_paths(
    prepared: PreparedData, road_twins: RoadTwins, collections: list[tuple[str, Collection]]
) -> None:
    """Give the collections of _add_road_artists(defer_paths=True) their road paths, as without defer_paths."""
    draw = _road_draw_mask(prepared, road_twins)
    paths = dict(_combined_road_paths(prepared["road_coords"], prepared["road_offsets"], prepared["road_classes"], draw))
    for road_class, collection in collections:
        collection.set_paths([paths[road_class]])


def _road_widths(road_twins: RoadTwins) -> dict[str, float]:
    """Road line widths (points, before scale_factor) by class: _BASE_ROAD_WIDTHS, scaled for --road-twins drop."""
    return {c: w * (_TWIN_DROP_WIDTH_SCALE[c] if road_twins == "drop" else 1.0) for c, w in _BASE_ROAD_WIDTHS.items()}


def _separate_class_styles(
    theme: Theme, scale_factor: float, road_twins: RoadTwins
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    The RGBA rows (6, 4) and line widths (6,) of the "separate" road edges, one per class in ROAD_CLASSES order.

    Edge i has row classes[i] of each. to_rgba_array converts each class
    color once, not once per edge.
    """
    colors = _theme_road_colors(theme)
    widths = _road_widths(road_twins)
    class_colors = mcolors.to_rgba_array([colors[c] for c in ROAD_CLASSES])
    class_widths = np.array([widths[c] for c in ROAD_CLASSES]) * scale_factor
    return class_colors, class_widths


def _fill_separate_road_paths(
    prepared: PreparedData, theme: Theme, scale_factor: float, road_twins: RoadTwins, collection: Collection
) -> None:
    """Give the collection of _add_road_artists("separate", defer_paths=True) its edges, colors and widths, as without defer_paths."""
    if not isinstance(collection, LineCollection):
        raise TypeError("the separate road collection is a LineCollection")
    classes = prepared["road_classes"]
    edges = None if road_twins == "keep" else np.flatnonzero(_road_draw_mask(prepared, road_twins))
    edge_classes = classes if edges is None else classes[edges]
    class_colors, class_widths = _separate_class_styles(theme, scale_factor, road_twins)
    collection.set_segments(_road_segments(prepared, edges))
    collection.set_color(class_colors[edge_classes])
    collection.set_linewidth(class_widths[edge_classes])


def _add_road_artists(
    ax: Axes,
    prepared: PreparedData,
    theme: Theme,
    scale_factor: float,
    road_render: RoadRender,
    road_twins: RoadTwins,
    svg_layers: bool = False,
    defer_paths: bool = False,
) -> list[tuple[str, Collection]]:
    """
    Add the road layer at zorder 1.

    "separate": one LineCollection, one path per edge in edge order. With
    svg_layers, one LineCollection per road class instead (edge order inside
    a class, classes in _COMBINED_ROAD_ORDER), so each class is one SVG group.
    "combined": one PathCollection per road class (one compound path each),
    drawn in _COMBINED_ROAD_ORDER. Same colors, widths and default
    cap/join style and antialiasing as the LineCollection. Pixels differ only
    where segments overlap (Agg rasterizes the class once, so overlaps blend
    once) and where the class draw order changes which road is on top.
    road_twins "drop" leaves out the edges flagged in PreparedData["road_twins"]
    and scales the widths by _TWIN_DROP_WIDTH_SCALE.

    A PathCollection, not a PathPatch: Agg's draw_path simplifies paths of 128
    or more vertices (path.simplify_threshold) and moves road pixels;
    draw_path_collection does not simplify, as for the LineCollection.
    agg.path.chunksize does not apply to collections.

    svg_layers sets the gid of each per-class artist to _road_layer_id(class).

    Returns (road class, collection) of each "combined" collection, in draw
    order; nothing for "separate", or (SEPARATE_ROADS, collection) with
    defer_paths.

    defer_paths: for the native renderer, which builds the paths from the
    bundle. "combined": each collection gets a stand-in path with no
    vertices, not its road path; _fill_combined_road_paths sets the road
    paths if the poster is drawn by matplotlib after all. "separate"
    (without svg_layers): the collection gets one stand-in segment with no
    vertices and one color and width per road class
    (_separate_class_styles), not per edge; _fill_separate_road_paths sets
    the edges, colors and widths.
    """
    road_colors_by_class = _theme_road_colors(theme)
    widths = _road_widths(road_twins)
    classes = prepared["road_classes"]
    draw = _road_draw_mask(prepared, road_twins)
    logger.debug("Road edges: drawing %d of %d (road twins: %s)", int(draw.sum()), len(classes), road_twins)
    if road_render == "combined":
        if defer_paths:
            paths = [(c, _NO_PATH) for c in _combined_road_classes(prepared["road_offsets"], classes, draw)]
        else:
            paths = _combined_road_paths(prepared["road_coords"], prepared["road_offsets"], classes, draw)
        added: list[tuple[str, Collection]] = []
        for road_class, path in paths:
            collection = PathCollection(
                [path],
                facecolors="none",
                edgecolors=road_colors_by_class[road_class],
                linewidths=widths[road_class] * scale_factor,
                # A PathCollection defaults to patch.antialiased, a LineCollection to lines.antialiased.
                antialiaseds=matplotlib.rcParams["lines.antialiased"],
                zorder=1,
                gid=_road_layer_id(road_class) if svg_layers else None,
            )
            ax.add_collection(collection, autolim=False)
            added.append((road_class, collection))
        return added

    edges = None if road_twins == "keep" else np.flatnonzero(draw)
    if svg_layers:
        edge_codes = classes if edges is None else classes[edges]
        segments = _road_segments(prepared, edges)
        for road_class in _COMBINED_ROAD_ORDER:
            picked = np.flatnonzero(edge_codes == ROAD_CLASSES.index(road_class)).tolist()
            if picked:
                ax.add_collection(
                    LineCollection(
                        [segments[i] for i in picked],
                        colors=road_colors_by_class[road_class],
                        linewidths=widths[road_class] * scale_factor,
                        zorder=1,
                        gid=_road_layer_id(road_class),
                    ),
                    autolim=False,
                )
        return []

    class_colors, class_widths = _separate_class_styles(theme, scale_factor, road_twins)
    if defer_paths:
        # One empty path; colors and widths one row per road class (in
        # ROAD_CLASSES order), not per edge.
        line_collection = LineCollection(_NO_SEGMENTS, colors=class_colors, zorder=1)
        line_collection.set_linewidth(class_widths.tolist())
        ax.add_collection(line_collection, autolim=False)
        return [(SEPARATE_ROADS, line_collection)]

    edge_classes = classes if edges is None else classes[edges]
    line_collection = LineCollection(_road_segments(prepared, edges), colors=class_colors[edge_classes], zorder=1)
    # Set after construction: the collection scales the dash pattern once per
    # linewidth at each set_linewidth/set_linestyle call; the constructor
    # calls both.
    line_collection.set_linewidth(class_widths[edge_classes])
    ax.add_collection(line_collection, autolim=False)
    return []
