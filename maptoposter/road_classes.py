"""
Road classes: the OSM highway tag to road class mapping, the class order and
the base road widths.

ROAD_CLASSES is the code order of PreparedData["road_classes"] (an index into
it), so its order is part of the prepared cache format. A leaf module: the
fetch (street network merge rank), prepare and render code all use it.
"""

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
