"""
Road classes: the OSM highway tag to road class mapping, the class order and
the base road widths.

ROAD_CLASSES is the code order of PreparedData["road_classes"] (an index into
it), so its order is part of the prepared cache format. A leaf module: the
fetch (street network merge rank), prepare and render code all use it.

Also the --road-render and --road-twins modes (render.roads draws them): the
cli reads them with no matplotlib import. And the road classes that "combined"
mode draws (_combined_road_classes), which render.cross_template reads with
no matplotlib import.
"""

from typing import Literal

lazy import numpy as np
lazy from numpy.typing import NDArray

# --road-render modes. "separate": one LineCollection with one path per edge,
# in edge order (classes interleaved). "combined": one compound path per road
# class (see render.roads._combined_road_paths); faster, but not pixel-identical.
type RoadRender = Literal["separate", "combined"]
ROAD_RENDER_MODES: tuple[RoadRender, ...] = ("separate", "combined")
# --road-twins modes. The street network has one edge per direction of a
# two-way street (u->v and v->u, same coordinates reversed). "keep" draws both;
# "drop" draws the first of each pair only (see prepare._road_twin_flags).
type RoadTwins = Literal["keep", "drop"]
ROAD_TWIN_MODES: tuple[RoadTwins, ...] = ("keep", "drop")

# Road classification hierarchy shared by width + color assignment.
# Order matters and mirrors the original get_edge_colors_by_type/get_edge_widths_by_type.
_BASE_ROAD_WIDTHS: frozendict[str, float] = frozendict({
    "motorway": 1.2,
    "primary": 1.0,
    "secondary": 0.8,
    "tertiary": 0.6,
    "residential": 0.4,
    "default": 0.4,
})
# Road class codes of PreparedData["road_classes"]: index into this tuple.
ROAD_CLASSES: tuple[str, ...] = tuple(_BASE_ROAD_WIDTHS)
# Class draw order of "combined" mode: minor roads first, major roads on top.
# "default" goes under "residential" (same width; residential is the more
# specific class).
_COMBINED_ROAD_ORDER: tuple[str, ...] = ("default", "residential", "tertiary", "secondary", "primary", "motorway")


def road_draw_mask(twins: NDArray[np.bool_], road_twins: RoadTwins) -> NDArray[np.bool_]:
    """True for the road edges drawn with road_twins (all, or not the twins), from PreparedData["road_twins"]."""
    return ~twins if road_twins == "drop" else np.ones(len(twins), dtype=bool)


def _combined_road_classes(offsets: np.ndarray, classes: np.ndarray, edges: NDArray[np.bool_]) -> list[str]:
    """The road classes of render.roads._combined_road_paths (same arguments), in the same order, without building the paths."""
    drawn = classes[edges & (np.diff(offsets) > 0)]
    present = np.bincount(drawn, minlength=len(ROAD_CLASSES)) > 0
    return [c for c in _COMBINED_ROAD_ORDER if present[ROAD_CLASSES.index(c)]]


def _classify_highway(highway: str | list[str] | None) -> str:
    """
    Classify a highway tag into a road-class label.

    Mirrors the priority order used by the original get_edge_colors_by_type /
    get_edge_widths_by_type functions, but produces a single label used to look
    up both width and (theme-dependent) color.
    """
    if isinstance(highway, list):
        highway = highway[0] if highway else "unclassified"
    if highway is None:
        highway = "unclassified"

    if highway in ("motorway", "motorway_link"):
        return "motorway"
    if highway in ("trunk", "trunk_link", "primary", "primary_link"):
        return "primary"
    if highway in ("secondary", "secondary_link"):
        return "secondary"
    if highway in ("tertiary", "tertiary_link"):
        return "tertiary"
    if highway in ("residential", "living_street", "unclassified"):
        return "residential"
    return "default"


_ROAD_CLASS_RANK: frozendict[str, int] = frozendict({c: i for i, c in enumerate(_BASE_ROAD_WIDTHS)})


def _highway_rank(highway: str) -> int:
    """Road-class rank of a highway value (0 = motorway), for street_network's merged edges."""
    return _ROAD_CLASS_RANK[_classify_highway(highway)]
