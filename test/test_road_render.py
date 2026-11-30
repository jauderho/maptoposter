"""Offline tests for --road-render: the compound path builder and the road artists."""

import io
from pathlib import Path

import matplotlib.colors as mcolors
import numpy as np
import pytest
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.figure import Figure
from matplotlib.path import Path as MplPath
from numpy.typing import NDArray
from pyproj import Transformer

import create_map_poster as cmp

M, L = int(MplPath.MOVETO), int(MplPath.LINETO)


def _seg(*points: tuple[float, float]) -> NDArray[np.float64]:
    return np.array(points, dtype=float).reshape(-1, 2)


def _prepared(segments: list[NDArray[np.float64]], classes: list[str]) -> cmp.PreparedData:
    coords, offsets, codes = cmp._flat_roads(segments, classes)
    return {
        "road_coords": coords,
        "road_offsets": offsets,
        "road_classes": codes,
        "road_twins": cmp._road_twin_flags(coords, offsets, codes),
        "polygons": {},
        "lines": {},
        "crs": "EPSG:32633",
    }


def _paths(
    segments: list[NDArray[np.float64]], classes: list[str], edges: list[bool] | None = None
) -> list[tuple[str, MplPath]]:
    """_combined_road_paths of these segments (all edges drawn unless edges is given)."""
    coords, offsets, codes = cmp._flat_roads(segments, classes)
    draw = np.ones(len(segments), dtype=bool) if edges is None else np.array(edges, dtype=bool)
    return cmp._combined_road_paths(coords, offsets, codes, draw)


def _codes(path: MplPath) -> list[int]:
    """Path codes as a list (matplotlib types Path.codes as ArrayLike)."""
    codes: list[int] = np.asarray(path.codes).tolist()
    return codes


def _vertices(path: MplPath) -> NDArray[np.float64]:
    return np.asarray(path.vertices, dtype=np.float64)


def _render_roads(
    prepared: cmp.PreparedData, road_render: cmp.RoadRender, road_twins: cmp.RoadTwins = "keep"
) -> NDArray[np.uint8]:
    """RGBA pixels of only the road layer on a small Agg canvas."""
    fig = Figure(figsize=(2, 2), dpi=100, facecolor="black")
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_axis_off()
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    cmp._add_road_artists(ax, prepared, cmp.load_theme("noir"), 2.0, road_render, road_twins)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="raw", dpi=100)
    return np.frombuffer(buffer.getvalue(), dtype=np.uint8).reshape(200, 200, 4)


# --- _combined_road_paths ---


def test_combined_paths_codes_and_vertices_per_class() -> None:
    a = _seg((0, 0), (1, 0), (1, 1))
    b = _seg((5, 5), (6, 6))
    c = _seg((2, 2), (3, 3))
    paths = _paths([a, b, c], ["residential", "motorway", "residential"])

    assert [name for name, _ in paths] == ["residential", "motorway"]
    residential, motorway = paths[0][1], paths[1][1]
    assert np.array_equal(_vertices(residential), np.concatenate([a, c]))
    assert _codes(residential) == [M, L, L, M, L]
    assert np.array_equal(_vertices(motorway), b)
    assert _codes(motorway) == [M, L]
    assert np.asarray(residential.vertices).dtype == np.float64
    assert np.asarray(residential.codes).dtype == MplPath.code_type


def test_combined_paths_follow_minor_to_major_order() -> None:
    order = list(cmp._COMBINED_ROAD_ORDER)
    segments = [_seg((i, 0), (i, 1)) for i in range(len(order))]
    paths = _paths(segments, list(reversed(order)))
    assert [name for name, _ in paths] == order
    assert order[0] == "default" and order[-1] == "motorway"
    assert set(order) == set(cmp._BASE_ROAD_WIDTHS)


def test_combined_paths_vertex_total_matches_segments() -> None:
    rng = np.random.default_rng(7)
    classes = list(cmp._COMBINED_ROAD_ORDER)
    segments = [rng.random((int(rng.integers(2, 9)), 2)) for _ in range(200)]
    seg_classes = [classes[int(i)] for i in rng.integers(0, len(classes), 200)]
    paths = _paths(segments, seg_classes)

    assert sum(len(_vertices(p)) for _, p in paths) == sum(len(s) for s in segments)
    for name, path in paths:
        own = [s for s, c in zip(segments, seg_classes) if c == name]
        assert _codes(path).count(M) == len(own)
        assert np.array_equal(_vertices(path), np.concatenate(own))


def test_combined_paths_skip_empty_classes_and_empty_segments() -> None:
    paths = _paths([_seg(), _seg((0, 0), (1, 1))], ["motorway", "primary"])
    assert [name for name, _ in paths] == ["primary"]
    assert _codes(paths[0][1]) == [M, L]


def test_combined_paths_single_point_segment_is_a_lone_moveto() -> None:
    paths = _paths([_seg((4, 4)), _seg((0, 0), (1, 1))], ["primary", "primary"])
    path = paths[0][1]
    assert _codes(path) == [M, M, L]
    assert np.array_equal(_vertices(path), [[4, 4], [0, 0], [1, 1]])


def test_combined_paths_keep_nan_vertices() -> None:
    seg = _seg((0, 0), (np.nan, np.nan), (2, 2), (3, 2))
    path = _paths([seg], ["primary"])[0][1]
    assert np.array_equal(_vertices(path), seg, equal_nan=True)
    assert _codes(path) == [M, L, L, L]


def test_combined_paths_leave_out_edges_not_drawn() -> None:
    a, b, c = _seg((0, 0), (1, 1)), _seg((2, 2), (3, 3)), _seg((4, 4), (5, 5))
    paths = _paths([a, b, c], ["primary", "primary", "motorway"], edges=[True, False, False])
    assert [name for name, _ in paths] == ["primary"]
    assert np.array_equal(_vertices(paths[0][1]), a)
    assert _paths([a], ["primary"], edges=[False]) == []


# --- _flat_roads / _road_segments ---


def test_flat_roads_round_trip() -> None:
    segments = [_seg((0, 0), (1, 2), (3, 1)), _seg(), _seg((5, 5)), _seg((7, 7), (8, 8))]
    classes = ["residential", "motorway", "default", "primary"]
    coords, offsets, codes = cmp._flat_roads(segments, classes)
    assert coords.dtype == np.float64 and coords.shape == (6, 2) and coords.flags.c_contiguous
    assert offsets.dtype == np.int64 and offsets.tolist() == [0, 3, 3, 4, 6]
    assert codes.dtype == np.uint8 and [cmp.ROAD_CLASSES[c] for c in codes] == classes
    prepared = _prepared(segments, classes)
    got = cmp._road_segments(prepared)
    assert len(got) == 4 and all(np.array_equal(g, s) and g.shape == s.shape for g, s in zip(got, segments))
    assert [g.tolist() for g in cmp._road_segments(prepared, np.array([3, 0]))] == [segments[3].tolist(), segments[0].tolist()]


def test_flat_roads_empty_and_unknown_class() -> None:
    coords, offsets, codes = cmp._flat_roads([], [])
    assert coords.shape == (0, 2) and offsets.tolist() == [0] and codes.size == 0
    assert _paths([], []) == []
    assert not cmp._road_twin_flags(coords, offsets, codes).any()
    with pytest.raises(KeyError):
        cmp._flat_roads([_seg((0, 0), (1, 1))], ["footway"])


# --- _add_road_artists ---


def test_road_artists_per_mode() -> None:
    prepared = _prepared([_seg((1, 1), (2, 2)), _seg((3, 3), (4, 4))], ["primary", "default"])
    fig = Figure()
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    cmp._add_road_artists(ax, prepared, cmp.load_theme("noir"), 1.5, "separate", "keep")
    assert [type(c) for c in ax.collections] == [LineCollection]

    ax2 = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    theme = cmp.load_theme("noir")
    cmp._add_road_artists(ax2, prepared, theme, 1.5, "combined", "keep")
    collections = ax2.collections
    assert [type(c) for c in collections] == [PathCollection, PathCollection]
    for collection, road_class in zip(collections, ["default", "primary"]):
        assert collection.get_zorder() == 1
        assert np.asarray(collection.get_facecolor()).size == 0
        assert np.array_equal(collection.get_linewidth(), [cmp._BASE_ROAD_WIDTHS[road_class] * 1.5])
        edge = collection.get_edgecolor()
        assert np.array_equal(edge, mcolors.to_rgba_array(cmp._theme_road_colors(theme)[road_class]))
        assert collection.get_joinstyle() is None and collection.get_capstyle() is None


def test_combined_matches_separate_pixels_without_overlaps() -> None:
    """Same width, color, caps, joins and antialiasing: only overlaps may differ."""
    segments = [
        _seg((1, 1), (4, 2), (2, 4)),  # a join
        _seg((6, 1), (9, 3)),
        _seg((1, 8), (3, 6.5)),
        _seg((6, 6), (np.nan, np.nan), (7, 7), (9, 6)),  # NaN breaks the line
        _seg((5, 9)),  # draws nothing
    ]
    prepared = _prepared(segments, ["motorway", "residential", "default", "tertiary", "primary"])
    separate = _render_roads(prepared, "separate")
    assert separate[..., :3].any(), "roads were drawn"
    assert np.array_equal(separate, _render_roads(prepared, "combined"))


def test_combined_differs_only_where_segments_overlap() -> None:
    # Two edges that meet at (5, 5), as edges do at a street junction.
    prepared = _prepared([_seg((1, 5), (5, 5)), _seg((5, 5), (5, 9))], ["primary", "primary"])
    separate = _render_roads(prepared, "separate").astype(int)
    combined = _render_roads(prepared, "combined").astype(int)
    rows, cols = np.nonzero((separate != combined).any(axis=2))
    assert rows.size > 0
    # Pixel (row, col) of the junction: data (5, 5) on a 200x200 px canvas.
    assert np.abs(rows - 100).max() <= 3 and np.abs(cols - 100).max() <= 3


def test_render_poster_combined_is_deterministic(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    classes = list(cmp._COMBINED_ROAD_ORDER)
    center = np.array(Transformer.from_crs("EPSG:4326", "EPSG:32633", always_xy=True).transform(12.3, 45.0))
    segments = [center + rng.random((4, 2)) * 1000 - 500 for _ in range(300)]
    seg_classes = [classes[i % len(classes)] for i in range(300)]
    prepared = _prepared(segments, seg_classes)
    outputs = []
    for name, data in (("a.png", prepared), ("b.png", prepared), ("empty.png", _prepared([], []))):
        out = tmp_path / name
        cmp.render_poster(data, cmp.load_theme("noir"), (45.0, 12.3), 500.0, str(out), "png",
                          cmp.DEFAULT_LAYERS_CONFIG, width=2, height=2, road_render="combined")
        outputs.append(out.read_bytes())
    assert outputs[0] == outputs[1]
    assert outputs[0] != outputs[2], "roads were drawn"


def test_render_poster_defaults_are_combined_and_drop(tmp_path: Path) -> None:
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:32633", always_xy=True).transform(12.3, 45.0)
    # A two-way street (both directions) crossing a oneway street, around the map center.
    street = _seg((x - 100, y - 100), (x + 100, y + 100))
    prepared = _prepared(
        [street, _seg((x - 100, y + 100), (x + 100, y - 100)), street[::-1].copy()], ["residential"] * 3
    )
    theme = cmp.load_theme("noir")

    def render(options: tuple[cmp.RoadRender, cmp.RoadTwins] | None) -> bytes:
        out = tmp_path / f"{options}.png"
        args = (prepared, theme, (45.0, 12.3), 500.0, str(out), "png", cmp.DEFAULT_LAYERS_CONFIG)
        if options is None:
            cmp.render_poster(*args, width=2, height=2)
        else:
            cmp.render_poster(*args, width=2, height=2, road_render=options[0], road_twins=options[1])
        return out.read_bytes()

    default = render(None)
    assert default == render(("combined", "drop"))
    for other in (("separate", "keep"), ("separate", "drop"), ("combined", "keep")):
        assert default != render(other), other


def test_render_worker_passes_road_options(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[object] = []

    def fake_render(*_args: object, **kwargs: object) -> None:
        seen.append((kwargs.get("road_render"), kwargs.get("road_twins"), kwargs.get("no_text")))

    monkeypatch.setattr(cmp, "render_poster", fake_render)
    monkeypatch.setitem(cmp._PREPARED_CACHE_MEMO, "key", _prepared([], []))
    theme = cmp.load_theme("noir")
    out = cmp._render_worker(theme, "key", (45.0, 12.3), 500.0, "x.png", "png", cmp.DEFAULT_LAYERS_CONFIG,
                             2, 2, "c", "C", None, None, None, None, "combined", "drop", True)
    assert out == "x.png"
    assert seen == [("combined", "drop", True)]


# --- --road-twins ---


def _keep(segments: list[NDArray[np.float64]], classes: list[str] | None = None) -> list[bool]:
    """Not-a-twin flag of each segment (what --road-twins drop draws)."""
    coords, offsets, codes = cmp._flat_roads(segments, classes or ["residential"] * len(segments))
    keep: list[bool] = (~cmp._road_twin_flags(coords, offsets, codes)).tolist()
    return keep


def _reference_keep(segments: list[NDArray[np.float64]], classes: list[str]) -> list[bool]:
    """Plain-Python twin rule: drop a segment if an earlier unpaired one of its class is its exact reverse."""
    keep = [True] * len(segments)
    unpaired: dict[tuple[str, bytes], list[int]] = {}
    for i, (seg, road_class) in enumerate(zip(segments, classes)):
        if len(seg) == 0:
            continue
        reverse = (road_class, seg[::-1].tobytes() + len(seg).to_bytes(8))
        if unpaired.get(reverse):
            unpaired[reverse].pop(0)
            keep[i] = False
        else:
            unpaired.setdefault((road_class, seg.tobytes() + len(seg).to_bytes(8)), []).append(i)
    return keep


A = _seg((0, 0), (1, 2), (3, 1))


def test_twins_exact_reverse_later_one_dropped() -> None:
    assert _keep([A, A[::-1].copy()]) == [True, False]
    assert _keep([A[::-1].copy(), A]) == [True, False]
    other = _seg((10, 10), (11, 11))
    assert _keep([A, other, A[::-1].copy()]) == [True, True, False]


def test_twins_near_reverse_is_kept() -> None:
    near = A[::-1].copy()
    near[1, 0] = np.nextafter(near[1, 0], np.inf)
    assert _keep([A, near]) == [True, True]
    assert _keep([A, A[::-1][:2].copy()]) == [True, True]  # shorter, same start


def test_twins_oneway_and_same_direction_duplicates_are_kept() -> None:
    assert _keep([A]) == [True]
    assert _keep([A, _seg((3, 1), (5, 5))]) == [True, True]
    assert _keep([A, A.copy()]) == [True, True]


def test_twins_parallel_edges_with_other_geometry_are_kept() -> None:
    # u->v and v->u between the same nodes, along different ways.
    there = _seg((0, 0), (1, 1), (2, 0))
    back = _seg((2, 0), (1, -1), (0, 0))
    assert _keep([there, back]) == [True, True]


def test_twins_self_loops() -> None:
    loop = _seg((0, 0), (1, 0), (1, 1), (0, 0))
    assert _keep([loop]) == [True]
    assert _keep([loop, loop[::-1].copy()]) == [True, False]
    out_and_back = _seg((0, 0), (1, 1), (0, 0))  # equal to its own reverse
    assert _keep([out_and_back]) == [True]
    assert _keep([out_and_back, out_and_back.copy()]) == [True, False]


def test_twins_need_the_same_class() -> None:
    assert _keep([A, A[::-1].copy()], ["residential", "primary"]) == [True, True]


def test_twins_pair_one_to_one_in_edge_order() -> None:
    r = A[::-1].copy()
    assert _keep([A, r, r.copy()]) == [True, False, True]
    assert _keep([A, A.copy(), r]) == [True, True, False]
    assert _keep([A, r, A.copy(), r.copy()]) == [True, False, True, False]


def test_twins_empty_and_tiny_inputs() -> None:
    assert _keep([]) == []
    assert _keep([_seg(), _seg()]) == [True, True]
    assert _keep([_seg(), A, _seg(), A[::-1].copy()]) == [True, True, True, False]


def test_twins_match_reference_on_random_network() -> None:
    rng = np.random.default_rng(11)
    grid = rng.integers(0, 6, size=(400, 5, 2)).astype(float)
    segments: list[NDArray[np.float64]] = []
    classes: list[str] = []
    for i in range(400):
        seg = grid[i, : int(rng.integers(1, 6))]
        road_class = cmp._COMBINED_ROAD_ORDER[int(rng.integers(0, 2))]
        segments.append(seg)
        classes.append(road_class)
        if rng.random() < 0.6:  # two-way: add the reversed twin, sometimes much later
            segments.append(seg[::-1].copy())
            classes.append(road_class)
    perm = rng.permutation(len(segments))
    segments = [segments[i] for i in perm]
    classes = [classes[i] for i in perm]
    got = _keep(segments, classes)
    assert got == _reference_keep(segments, classes)
    assert got == _keep(segments, classes), "deterministic"
    assert 0 < got.count(False) < len(got)


def test_separate_drop_draws_only_edges_without_twin_flag() -> None:
    other = _seg((5, 5), (6, 6))
    prepared = _prepared([A, other, A[::-1].copy()], ["residential", "motorway", "residential"])
    assert prepared["road_twins"].tolist() == [False, False, True]
    fig = Figure()
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    cmp._add_road_artists(ax, prepared, cmp.load_theme("noir"), 1.0, "separate", "drop")
    (collection,) = ax.collections
    assert [np.asarray(p.vertices).tolist() for p in collection.get_paths()] == [A.tolist(), other.tolist()]
    assert np.asarray(collection.get_linewidth()).tolist() == pytest.approx([0.4 * 1.18, 1.2])


def test_render_poster_road_twins(tmp_path: Path) -> None:
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:32633", always_xy=True).transform(12.3, 45.0)
    street = _seg((x - 100, y - 100), (x + 100, y + 100))
    oneway = _seg((x - 100, y + 100), (x + 100, y - 100))
    theme = cmp.load_theme("noir")

    def render(name: str, segments: list[NDArray[np.float64]], road_twins: cmp.RoadTwins | None) -> bytes:
        out = tmp_path / f"{name}.png"
        args = (_prepared(segments, ["primary"] * len(segments)), theme, (45.0, 12.3), 500.0, str(out), "png",
                cmp.DEFAULT_LAYERS_CONFIG)
        if road_twins is None:
            cmp.render_poster(*args, width=2, height=2)
        else:
            cmp.render_poster(*args, width=2, height=2, road_twins=road_twins)
        return out.read_bytes()

    two_way = [street, oneway, street[::-1].copy()]
    dropped = render("drop", two_way, "drop")
    assert dropped == render("default", two_way, None)
    assert dropped != render("keep", two_way, "keep")
    assert dropped == render("drop_again", two_way, "drop")
    assert dropped == render("no_twins", [street, oneway], "drop")


# --- prepared_v4 bundle ---


def _random_network(seed: int) -> tuple[list[NDArray[np.float64]], list[str]]:
    """Random edges around the EPSG:32633 point of (45.0, 12.3); about half two-way (reversed twin added)."""
    rng = np.random.default_rng(seed)
    center = np.array(Transformer.from_crs("EPSG:4326", "EPSG:32633", always_xy=True).transform(12.3, 45.0))
    segments: list[NDArray[np.float64]] = []
    classes: list[str] = []
    for _ in range(150):
        seg = center + rng.random((int(rng.integers(2, 6)), 2)) * 1000 - 500
        road_class = cmp.ROAD_CLASSES[int(rng.integers(0, len(cmp.ROAD_CLASSES)))]
        segments.append(seg)
        classes.append(road_class)
        if rng.random() < 0.5:
            segments.append(seg[::-1].copy())
            classes.append(road_class)
    return segments, classes


def test_prepared_v4_bundle_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cmp, "CACHE_DIR", tmp_path)
    prepared = _prepared(*_random_network(5))
    cmp.cache_set("prepared_v4_test", prepared)
    loaded = cmp.cache_get("prepared_v4_test")
    assert isinstance(loaded, dict) and loaded.keys() == prepared.keys()
    for key in ("road_coords", "road_offsets", "road_classes", "road_twins"):
        assert loaded[key].dtype == prepared[key].dtype and np.array_equal(loaded[key], prepared[key]), key
    assert cmp.PREPARED_CACHE_VERSION == "prepared_v4"
    assert cmp._prepared_key((1.0, 2.0), 3.0, "h", False).startswith("prepared_v4_")


@pytest.mark.parametrize("road_render", cmp.ROAD_RENDER_MODES)
def test_v4_twin_flags_render_like_removing_the_twins(tmp_path: Path, road_render: cmp.RoadRender) -> None:
    """drop on the full bundle = the edge list with the twins removed (the render-time removal it replaces)."""
    segments, classes = _random_network(9)
    full = _prepared(segments, classes)
    assert 0 < int(full["road_twins"].sum()) < len(segments)
    kept = [i for i, twin in enumerate(full["road_twins"].tolist()) if not twin]
    without = _prepared([segments[i] for i in kept], [classes[i] for i in kept])
    assert not without["road_twins"].any()
    theme = cmp.load_theme("noir")
    outputs = []
    cases: tuple[tuple[str, cmp.PreparedData, cmp.RoadTwins], ...] = (
        ("drop", full, "drop"), ("removed", without, "drop"), ("keep", full, "keep")
    )
    for name, data, twins in cases:
        out = tmp_path / f"{name}.png"
        cmp.render_poster(data, theme, (45.0, 12.3), 500.0, str(out), "png", cmp.DEFAULT_LAYERS_CONFIG,
                          width=2, height=2, road_render=road_render, road_twins=twins)
        outputs.append(out.read_bytes())
    assert outputs[0] == outputs[1]
    assert outputs[0] != outputs[2]


@pytest.mark.parametrize("road_render", cmp.ROAD_RENDER_MODES)
def test_drop_scales_widths_and_keep_does_not(road_render: cmp.RoadRender) -> None:
    order = list(cmp._COMBINED_ROAD_ORDER)
    prepared = _prepared([_seg((i, 0), (i, 1)) for i in range(len(order))], order)
    widths: dict[str, list[float]] = {}
    for twins in cmp.ROAD_TWIN_MODES:
        fig = Figure()
        ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
        cmp._add_road_artists(ax, prepared, cmp.load_theme("noir"), 2.0, road_render, twins)
        widths[twins] = [w for c in ax.collections for w in np.asarray(c.get_linewidth()).tolist()]
    # Both modes list the classes in _COMBINED_ROAD_ORDER here (separate: edge order).
    assert widths["keep"] == [cmp._BASE_ROAD_WIDTHS[c] * 2.0 for c in order]
    assert widths["drop"] == pytest.approx([cmp._BASE_ROAD_WIDTHS[c] * cmp._TWIN_DROP_WIDTH_SCALE[c] * 2.0 for c in order])
    assert cmp._TWIN_DROP_WIDTH_SCALE.keys() == cmp._BASE_ROAD_WIDTHS.keys()
    assert [cmp._TWIN_DROP_WIDTH_SCALE[c] for c in order] == [1.18, 1.18, 1.04, 1.04, 1.0, 1.0]
