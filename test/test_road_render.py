"""Offline tests for --road-render: the compound path builder and the road artists."""

import io
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib.colors as mcolors
import numpy as np
import pytest
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.figure import Figure
from matplotlib.path import Path as MplPath
from numpy.typing import NDArray
from pyproj import Transformer

from maptoposter import bundle, config, parallel, prepare, road_classes
from maptoposter import cache as pickle_cache
from maptoposter import layers as layers_lib
from maptoposter import themes as theme_lib
from maptoposter.options import RenderOptions
from maptoposter.render import poster, roads
from maptoposter.render import svg as render_svg

M, L = int(MplPath.MOVETO), int(MplPath.LINETO)


def _seg(*points: tuple[float, float]) -> NDArray[np.float64]:
    return np.array(points, dtype=float).reshape(-1, 2)


def _prepared(segments: list[NDArray[np.float64]], classes: list[str]) -> prepare.PreparedData:
    coords, offsets, codes = prepare._flat_roads(segments, classes)
    return {
        "road_coords": coords,
        "road_offsets": offsets,
        "road_classes": codes,
        "road_twins": prepare._road_twin_flags(coords, offsets, codes),
        "polygons": {},
        "lines": {},
        "crs": "EPSG:32633",
    }


def _paths(
    segments: list[NDArray[np.float64]], classes: list[str], edges: list[bool] | None = None
) -> list[tuple[str, MplPath]]:
    """_combined_road_paths of these segments (all edges drawn unless edges is given)."""
    coords, offsets, codes = prepare._flat_roads(segments, classes)
    draw = np.ones(len(segments), dtype=bool) if edges is None else np.array(edges, dtype=bool)
    return roads._combined_road_paths(coords, offsets, codes, draw)


def _codes(path: MplPath) -> list[int]:
    """Path codes as a list (matplotlib types Path.codes as ArrayLike)."""
    codes: list[int] = np.asarray(path.codes).tolist()
    return codes


def _vertices(path: MplPath) -> NDArray[np.float64]:
    return np.asarray(path.vertices, dtype=np.float64)


def _render_roads(
    prepared: prepare.PreparedData, road_render: road_classes.RoadRender, road_twins: road_classes.RoadTwins = "keep"
) -> NDArray[np.uint8]:
    """RGBA pixels of only the road layer on a small Agg canvas."""
    fig = Figure(figsize=(2, 2), dpi=100, facecolor="black")
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_axis_off()
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    roads._add_road_artists(ax, prepared, theme_lib.load_theme("noir"), 2.0, road_render, road_twins)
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
    order = list(road_classes._COMBINED_ROAD_ORDER)
    segments = [_seg((i, 0), (i, 1)) for i in range(len(order))]
    paths = _paths(segments, list(reversed(order)))
    assert [name for name, _ in paths] == order
    assert order[0] == "default" and order[-1] == "motorway"
    assert set(order) == set(road_classes._BASE_ROAD_WIDTHS)


def test_combined_paths_vertex_total_matches_segments() -> None:
    rng = np.random.default_rng(7)
    classes = list(road_classes._COMBINED_ROAD_ORDER)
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
    coords, offsets, codes = prepare._flat_roads(segments, classes)
    assert coords.dtype == np.float64 and coords.shape == (6, 2) and coords.flags.c_contiguous
    assert offsets.dtype == np.int64 and offsets.tolist() == [0, 3, 3, 4, 6]
    assert codes.dtype == np.uint8 and [road_classes.ROAD_CLASSES[c] for c in codes] == classes
    prepared = _prepared(segments, classes)
    got = roads._road_segments(prepared)
    assert len(got) == 4 and all(np.array_equal(g, s) and g.shape == s.shape for g, s in zip(got, segments))
    assert [g.tolist() for g in roads._road_segments(prepared, np.array([3, 0]))] == [segments[3].tolist(), segments[0].tolist()]


def test_flat_roads_empty_and_unknown_class() -> None:
    coords, offsets, codes = prepare._flat_roads([], [])
    assert coords.shape == (0, 2) and offsets.tolist() == [0] and codes.size == 0
    assert _paths([], []) == []
    assert not prepare._road_twin_flags(coords, offsets, codes).any()
    with pytest.raises(KeyError):
        prepare._flat_roads([_seg((0, 0), (1, 1))], ["footway"])


# --- _add_road_artists ---


def test_road_artists_per_mode() -> None:
    prepared = _prepared([_seg((1, 1), (2, 2)), _seg((3, 3), (4, 4))], ["primary", "default"])
    fig = Figure()
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    roads._add_road_artists(ax, prepared, theme_lib.load_theme("noir"), 1.5, "separate", "keep")
    assert [type(c) for c in ax.collections] == [LineCollection]

    ax2 = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    theme = theme_lib.load_theme("noir")
    roads._add_road_artists(ax2, prepared, theme, 1.5, "combined", "keep")
    collections = ax2.collections
    assert [type(c) for c in collections] == [PathCollection, PathCollection]
    for collection, road_class in zip(collections, ["default", "primary"]):
        assert collection.get_zorder() == 1
        assert np.asarray(collection.get_facecolor()).size == 0
        assert np.array_equal(collection.get_linewidth(), [road_classes._BASE_ROAD_WIDTHS[road_class] * 1.5])
        edge = collection.get_edgecolor()
        assert np.array_equal(edge, mcolors.to_rgba_array(roads._theme_road_colors(theme)[road_class]))
        assert collection.get_joinstyle() is None and collection.get_capstyle() is None


@pytest.mark.parametrize("road_twins", ["keep", "drop"])
def test_separate_colors_and_widths_per_edge(road_twins: road_classes.RoadTwins) -> None:
    """One color, width and solid dash pattern per drawn edge, from its class, in edge order."""
    classes = ["primary", "default", "motorway", "residential", "secondary", "tertiary", "primary", "residential"]
    segments = [_seg((i, 0), (i, 1)) for i in range(len(classes))]
    segments.append(_seg((3, 1), (3, 0)))  # reverse twin of the residential edge 3
    classes.append("residential")
    prepared = _prepared(segments, classes)
    assert prepared["road_twins"].tolist() == [False] * 8 + [True]
    theme = theme_lib.load_theme("noir")
    fig = Figure()
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    roads._add_road_artists(ax, prepared, theme, 1.5, "separate", road_twins)

    (collection,) = ax.collections
    drawn = classes if road_twins == "keep" else classes[:-1]
    scale = roads._TWIN_DROP_WIDTH_SCALE if road_twins == "drop" else dict.fromkeys(road_classes.ROAD_CLASSES, 1.0)
    colors = roads._theme_road_colors(theme)
    assert isinstance(collection, LineCollection) and collection.get_zorder() == 1
    assert len(collection.get_paths()) == len(drawn)
    assert np.array_equal(collection.get_colors(), np.array([mcolors.to_rgba(colors[c]) for c in drawn]))
    expected_widths = [road_classes._BASE_ROAD_WIDTHS[c] * scale[c] * 1.5 for c in drawn]
    assert np.array_equal(collection.get_linewidth(), expected_widths)
    # Matplotlib types get_linestyle as a style name; a collection returns (offset, dashes) pairs.
    assert np.asarray(collection.get_linestyle(), dtype=object).tolist() == [[0.0, None]] * len(drawn)
    assert np.asarray(collection.get_facecolor()).size == 0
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
    classes = list(road_classes._COMBINED_ROAD_ORDER)
    center = np.array(Transformer.from_crs("EPSG:4326", "EPSG:32633", always_xy=True).transform(12.3, 45.0))
    segments = [center + rng.random((4, 2)) * 1000 - 500 for _ in range(300)]
    seg_classes = [classes[i % len(classes)] for i in range(300)]
    prepared = _prepared(segments, seg_classes)
    outputs = []
    for name, data in (("a.png", prepared), ("b.png", prepared), ("empty.png", _prepared([], []))):
        out = tmp_path / name
        poster.render_poster(data, theme_lib.load_theme("noir"), str(out), RenderOptions(
            (45.0, 12.3), 500.0, "png", layers_lib.DEFAULT_LAYERS_CONFIG, width=2, height=2, road_render="combined"
        ))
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
    theme = theme_lib.load_theme("noir")

    def render(options: tuple[road_classes.RoadRender, road_classes.RoadTwins] | None) -> bytes:
        out = tmp_path / f"{options}.png"
        args = ((45.0, 12.3), 500.0, "png", layers_lib.DEFAULT_LAYERS_CONFIG)
        if options is None:
            poster.render_poster(prepared, theme, str(out), RenderOptions(*args, width=2, height=2))
        else:
            poster.render_poster(
                prepared, theme, str(out), RenderOptions(*args, width=2, height=2, road_render=options[0], road_twins=options[1])
            )
        return out.read_bytes()

    default = render(None)
    assert default == render(("combined", "drop"))
    for other in (("separate", "keep"), ("separate", "drop"), ("combined", "keep")):
        assert default != render(other), other


def test_render_worker_passes_road_options(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[object] = []

    def fake_render(_prepared: object, _theme: object, _output_file: object, options: RenderOptions) -> None:
        seen.append((options.road_render, options.road_twins, options.no_text))

    monkeypatch.setattr(parallel, "render_poster", fake_render)
    monkeypatch.setitem(parallel._PREPARED_CACHE_MEMO, "key", _prepared([], []))
    theme = theme_lib.load_theme("noir")
    out = parallel._render_worker(theme, "key", "x.png", RenderOptions(
        (45.0, 12.3), 500.0, "png", layers_lib.DEFAULT_LAYERS_CONFIG, width=2, height=2, city="c", country="C",
        road_render="combined", road_twins="drop", no_text=True,
    ))
    assert out == "x.png"
    assert seen == [("combined", "drop", True)]


# --- --road-twins ---


def _keep(segments: list[NDArray[np.float64]], classes: list[str] | None = None) -> list[bool]:
    """Not-a-twin flag of each segment (what --road-twins drop draws)."""
    coords, offsets, codes = prepare._flat_roads(segments, classes or ["residential"] * len(segments))
    keep: list[bool] = (~prepare._road_twin_flags(coords, offsets, codes)).tolist()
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
        road_class = road_classes._COMBINED_ROAD_ORDER[int(rng.integers(0, 2))]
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
    roads._add_road_artists(ax, prepared, theme_lib.load_theme("noir"), 1.0, "separate", "drop")
    (collection,) = ax.collections
    assert [np.asarray(p.vertices).tolist() for p in collection.get_paths()] == [A.tolist(), other.tolist()]
    assert np.asarray(collection.get_linewidth()).tolist() == pytest.approx([0.4 * 1.18, 1.2])


def test_render_poster_road_twins(tmp_path: Path) -> None:
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:32633", always_xy=True).transform(12.3, 45.0)
    street = _seg((x - 100, y - 100), (x + 100, y + 100))
    oneway = _seg((x - 100, y + 100), (x + 100, y - 100))
    theme = theme_lib.load_theme("noir")

    def render(name: str, segments: list[NDArray[np.float64]], road_twins: road_classes.RoadTwins | None) -> bytes:
        out = tmp_path / f"{name}.png"
        prepared = _prepared(segments, ["primary"] * len(segments))
        args = ((45.0, 12.3), 500.0, "png", layers_lib.DEFAULT_LAYERS_CONFIG)
        if road_twins is None:
            poster.render_poster(prepared, theme, str(out), RenderOptions(*args, width=2, height=2))
        else:
            poster.render_poster(prepared, theme, str(out), RenderOptions(*args, width=2, height=2, road_twins=road_twins))
        return out.read_bytes()

    two_way = [street, oneway, street[::-1].copy()]
    dropped = render("drop", two_way, "drop")
    assert dropped == render("default", two_way, None)
    assert dropped != render("keep", two_way, "keep")
    assert dropped == render("drop_again", two_way, "drop")
    assert dropped == render("no_twins", [street, oneway], "drop")


# --- prepared_v5 bundle ---


def _random_network(seed: int) -> tuple[list[NDArray[np.float64]], list[str]]:
    """Random edges around the EPSG:32633 point of (45.0, 12.3); about half two-way (reversed twin added)."""
    rng = np.random.default_rng(seed)
    center = np.array(Transformer.from_crs("EPSG:4326", "EPSG:32633", always_xy=True).transform(12.3, 45.0))
    segments: list[NDArray[np.float64]] = []
    classes: list[str] = []
    for _ in range(150):
        seg = center + rng.random((int(rng.integers(2, 6)), 2)) * 1000 - 500
        road_class = road_classes.ROAD_CLASSES[int(rng.integers(0, len(road_classes.ROAD_CLASSES)))]
        segments.append(seg)
        classes.append(road_class)
        if rng.random() < 0.5:
            segments.append(seg[::-1].copy())
            classes.append(road_class)
    return segments, classes


def test_prepared_v5_bundle_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    prepared = _prepared(*_random_network(5))
    path = bundle.store_prepared("prepared_v5_test", prepared)
    loaded = bundle.load_prepared("prepared_v5_test")
    # The loaded data also names its file (bundle_path).
    assert isinstance(loaded, dict) and loaded.keys() - {"center_xy"} == {*prepared.keys(), "bundle_path"} - {"center_xy"}
    assert loaded.get("bundle_path") == path == str(tmp_path / "prepared_v5_test.mtpb")
    for key in ("road_coords", "road_offsets", "road_classes", "road_twins"):
        assert loaded[key].dtype == prepared[key].dtype and np.array_equal(loaded[key], prepared[key]), key
    assert pickle_cache.PREPARED_CACHE_VERSION == "prepared_v5"
    assert pickle_cache._prepared_key((1.0, 2.0), 3.0, "h", False).startswith("prepared_v5_")


@pytest.mark.parametrize("road_render", road_classes.ROAD_RENDER_MODES)
def test_v4_twin_flags_render_like_removing_the_twins(tmp_path: Path, road_render: road_classes.RoadRender) -> None:
    """drop on the full bundle = the edge list with the twins removed (the render-time removal it replaces)."""
    segments, classes = _random_network(9)
    full = _prepared(segments, classes)
    assert 0 < int(full["road_twins"].sum()) < len(segments)
    kept = [i for i, twin in enumerate(full["road_twins"].tolist()) if not twin]
    without = _prepared([segments[i] for i in kept], [classes[i] for i in kept])
    assert not without["road_twins"].any()
    theme = theme_lib.load_theme("noir")
    outputs = []
    cases: tuple[tuple[str, prepare.PreparedData, road_classes.RoadTwins], ...] = (
        ("drop", full, "drop"), ("removed", without, "drop"), ("keep", full, "keep")
    )
    for name, data, twins in cases:
        out = tmp_path / f"{name}.png"
        poster.render_poster(data, theme, str(out), RenderOptions(
            (45.0, 12.3), 500.0, "png", layers_lib.DEFAULT_LAYERS_CONFIG, width=2, height=2, road_render=road_render, road_twins=twins
        ))
        outputs.append(out.read_bytes())
    assert outputs[0] == outputs[1]
    assert outputs[0] != outputs[2]


@pytest.mark.parametrize("road_render", road_classes.ROAD_RENDER_MODES)
def test_drop_scales_widths_and_keep_does_not(road_render: road_classes.RoadRender) -> None:
    order = list(road_classes._COMBINED_ROAD_ORDER)
    prepared = _prepared([_seg((i, 0), (i, 1)) for i in range(len(order))], order)
    widths: dict[str, list[float]] = {}
    for twins in road_classes.ROAD_TWIN_MODES:
        fig = Figure()
        ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
        roads._add_road_artists(ax, prepared, theme_lib.load_theme("noir"), 2.0, road_render, twins)
        widths[twins] = [w for c in ax.collections for w in np.asarray(c.get_linewidth()).tolist()]
    # Both modes list the classes in _COMBINED_ROAD_ORDER here (separate: edge order).
    assert widths["keep"] == [road_classes._BASE_ROAD_WIDTHS[c] * 2.0 for c in order]
    assert widths["drop"] == pytest.approx([road_classes._BASE_ROAD_WIDTHS[c] * roads._TWIN_DROP_WIDTH_SCALE[c] * 2.0 for c in order])
    assert roads._TWIN_DROP_WIDTH_SCALE.keys() == road_classes._BASE_ROAD_WIDTHS.keys()
    assert [roads._TWIN_DROP_WIDTH_SCALE[c] for c in order] == [1.18, 1.18, 1.04, 1.04, 1.0, 1.0]


# --- --svg-layers ---

SVG_NS = "{http://www.w3.org/2000/svg}"
INKSCAPE_NS = "{http://www.inkscape.org/namespaces/inkscape}"


def _svg_poster(tmp_path: Path, road_render: road_classes.RoadRender, svg_layers: bool) -> Path:
    """SVG poster of a small network (every edge drawn: road_twins keep), with water and a two-stroke rail."""
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:32633", always_xy=True).transform(12.3, 45.0)
    classes = ["primary", "motorway", "primary", "residential", "primary", "motorway"]
    segments = [_seg((x - 100 + 10 * i, y - 100), (x + 100, y + 100 - 10 * i)) for i in range(len(classes))]
    prepared = _prepared(segments, classes)
    prepared["polygons"] = {"water": bundle.PolygonLayer.from_paths([MplPath([[x, y], [x + 50, y], [x, y + 50]])])}
    prepared["lines"] = {"rail": [_seg((x, y), (x + 200, y + 10))]}
    theme: theme_lib.Theme = {**theme_lib.load_theme("noir"), "rail_core": "#ff0000"}
    out = tmp_path / f"{road_render}_{svg_layers}.svg"
    poster.render_poster(prepared, theme, str(out), RenderOptions(
        (45.0, 12.3), 500.0, "svg", layers_lib.DEFAULT_LAYERS_CONFIG, width=2, height=2, city="Venice", country="Italy",
        road_render=road_render, road_twins="keep", svg_layers=svg_layers,
    ))
    return out


@pytest.mark.parametrize("road_render", road_classes.ROAD_RENDER_MODES)
def test_svg_layers_one_inkscape_layer_per_drawn_layer(tmp_path: Path, road_render: road_classes.RoadRender) -> None:
    text = _svg_poster(tmp_path, road_render, svg_layers=True).read_text(encoding="utf-8")
    assert text.startswith('<?xml version="1.0" encoding="utf-8" standalone="no"?>\n<!DOCTYPE svg')
    svg_start = text.index("<svg")
    assert 'xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape"' in text[svg_start:text.index(">", svg_start)]
    root = ET.fromstring(text)
    layers = [g for g in root.iter(f"{SVG_NS}g") if g.get(f"{INKSCAPE_NS}groupmode") == "layer"]
    assert [(g.get("id"), g.get(f"{INKSCAPE_NS}label")) for g in layers] == [
        ("poster", "Poster"),
        ("background", "Background"),
        ("map", "Map"),
        ("map-background", "Map background"),
        ("water", "Water"),
        ("roads-residential", "Roads: residential"),
        ("roads-primary", "Roads: primary"),
        ("roads-motorway", "Roads: motorway"),
        ("rail", "Rail"),
        ("rail-core", "Rail: core"),
        ("fade-bottom", "Fade: bottom"),
        ("fade-top", "Fade: top"),
        ("text-city", "Text: city"),
        ("text-country", "Text: country"),
        ("text-coordinates", "Text: coordinates"),
        ("text-divider", "Text: divider"),
        ("text-attribution", "Text: attribution"),
    ]
    ids = [e.get("id") for e in root.iter() if e.get("id")]
    assert len(ids) == len(set(ids)), "ids are unique"
    # Every drawn element is inside a layer: the poster and map layers hold only layers.
    assert [child.get("id") for child in layers[0]] == ["background", "map"]
    assert all(child.get(f"{INKSCAPE_NS}groupmode") == "layer" for child in layers[2])
    for fade in ("fade-bottom", "fade-top"):
        (image,) = next(g for g in layers if g.get("id") == fade)
        assert image.tag == f"{SVG_NS}image" and image.get("id") == f"{fade}-image"
    # One path per drawn edge in separate mode, one compound path per class in combined mode.
    edges = {"residential": 1, "primary": 3, "motorway": 2}
    expected = edges if road_render == "separate" else dict.fromkeys(edges, 1)
    paths = {g.get("id"): len(g.findall(f"{SVG_NS}path")) for g in layers}
    assert {c: paths[roads._road_layer_id(c)] for c in edges} == expected


def test_add_svg_layers_wraps_an_unclipped_image(tmp_path: Path) -> None:
    out = tmp_path / "x.svg"
    out.write_text(
        '<?xml version="1.0"?>\n<svg xmlns="http://www.w3.org/2000/svg">\n <g id="map">\n'
        '  <image id="fade"/>\n  <g clip-path="url(#c)">\n   <image id="clipped"/>\n  </g>\n </g>\n</svg>\n',
        encoding="utf-8",
    )
    render_svg._add_svg_layers(str(out), {"map": "Map", "fade": "Fade", "clipped": "Clipped"})
    text = out.read_text(encoding="utf-8")
    assert text.startswith('<?xml version="1.0"?>\n<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape=')
    root = ET.fromstring(text)
    (map_layer,) = root
    assert [(g.get("id"), g.get(f"{INKSCAPE_NS}label"), g.get("clip-path")) for g in map_layer] == [
        ("fade", "Fade", None), ("clipped", "Clipped", "url(#c)")
    ]
    assert [g[0].get("id") for g in map_layer] == ["fade-image", "clipped-image"]
    assert map_layer.get(f"{INKSCAPE_NS}groupmode") == "layer"
    assert not list(tmp_path.glob(".*.tmp"))


def test_svg_without_layers_has_no_inkscape_attributes(tmp_path: Path) -> None:
    for road_render in road_classes.ROAD_RENDER_MODES:
        text = _svg_poster(tmp_path, road_render, svg_layers=False).read_text(encoding="utf-8")
        assert "inkscape" not in text
        assert 'id="roads-' not in text


def test_separate_svg_layers_draws_one_collection_per_class() -> None:
    prepared = _prepared([A, _seg((5, 5), (6, 6)), A[::-1].copy(), _seg((1, 1), (2, 2))],
                         ["residential", "motorway", "residential", "residential"])
    fig = Figure()
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    roads._add_road_artists(ax, prepared, theme_lib.load_theme("noir"), 1.0, "separate", "drop", svg_layers=True)
    assert [c.get_gid() for c in ax.collections] == ["roads-residential", "roads-motorway"]
    residential, motorway = ax.collections
    assert isinstance(residential, LineCollection) and residential.get_zorder() == 1
    assert [np.asarray(p.vertices).tolist() for p in residential.get_paths()] == [A.tolist(), [[1, 1], [2, 2]]]
    assert np.asarray(residential.get_linewidth()).tolist() == pytest.approx([0.4 * 1.18])
    assert len(motorway.get_paths()) == 1


@pytest.mark.parametrize("road_render", road_classes.ROAD_RENDER_MODES)
def test_svg_layers_does_not_change_png(tmp_path: Path, road_render: road_classes.RoadRender) -> None:
    prepared = _prepared(*_random_network(4))
    outputs = []
    for svg_layers in (False, True):
        out = tmp_path / f"{svg_layers}.png"
        poster.render_poster(prepared, theme_lib.load_theme("noir"), str(out), RenderOptions(
            (45.0, 12.3), 500.0, "png", layers_lib.DEFAULT_LAYERS_CONFIG, width=2, height=2, road_render=road_render, svg_layers=svg_layers
        ))
        outputs.append(out.read_bytes())
    assert outputs[0] == outputs[1]


def test_render_worker_passes_svg_layers(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[object] = []

    def fake_render(_prepared: object, _theme: object, _output_file: object, options: RenderOptions) -> None:
        seen.append(options.svg_layers)

    monkeypatch.setattr(parallel, "render_poster", fake_render)
    monkeypatch.setitem(parallel._PREPARED_CACHE_MEMO, "key", _prepared([], []))
    parallel._render_worker(theme_lib.load_theme("noir"), "key", "x.svg", RenderOptions(
        (45.0, 12.3), 500.0, "svg", layers_lib.DEFAULT_LAYERS_CONFIG, width=2, height=2, city="c", country="C",
        road_render="combined", road_twins="drop", no_text=False, svg_layers=True,
    ))
    assert seen == [True]
