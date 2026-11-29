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
    return {
        "segments": segments,
        "classes": classes,
        "base_widths": np.array([cmp._BASE_ROAD_WIDTHS[c] for c in classes], dtype=float),
        "polygons": {},
        "lines": {},
        "crs": "EPSG:32633",
    }


def _codes(path: MplPath) -> list[int]:
    """Path codes as a list (matplotlib types Path.codes as ArrayLike)."""
    codes: list[int] = np.asarray(path.codes).tolist()
    return codes


def _vertices(path: MplPath) -> NDArray[np.float64]:
    return np.asarray(path.vertices, dtype=np.float64)


def _render_roads(prepared: cmp.PreparedData, road_render: cmp.RoadRender) -> NDArray[np.uint8]:
    """RGBA pixels of only the road layer on a small Agg canvas."""
    fig = Figure(figsize=(2, 2), dpi=100, facecolor="black")
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_axis_off()
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    cmp._add_road_artists(ax, prepared, cmp.load_theme("noir"), 2.0, road_render)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="raw", dpi=100)
    return np.frombuffer(buffer.getvalue(), dtype=np.uint8).reshape(200, 200, 4)


# --- _combined_road_paths ---


def test_combined_paths_codes_and_vertices_per_class() -> None:
    a = _seg((0, 0), (1, 0), (1, 1))
    b = _seg((5, 5), (6, 6))
    c = _seg((2, 2), (3, 3))
    paths = cmp._combined_road_paths([a, b, c], ["residential", "motorway", "residential"])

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
    paths = cmp._combined_road_paths(segments, list(reversed(order)))
    assert [name for name, _ in paths] == order
    assert order[0] == "default" and order[-1] == "motorway"
    assert set(order) == set(cmp._BASE_ROAD_WIDTHS)


def test_combined_paths_vertex_total_matches_segments() -> None:
    rng = np.random.default_rng(7)
    classes = list(cmp._COMBINED_ROAD_ORDER)
    segments = [rng.random((int(rng.integers(2, 9)), 2)) for _ in range(200)]
    seg_classes = [classes[int(i)] for i in rng.integers(0, len(classes), 200)]
    paths = cmp._combined_road_paths(segments, seg_classes)

    assert sum(len(_vertices(p)) for _, p in paths) == sum(len(s) for s in segments)
    for name, path in paths:
        own = [s for s, c in zip(segments, seg_classes) if c == name]
        assert _codes(path).count(M) == len(own)
        assert np.array_equal(_vertices(path), np.concatenate(own))


def test_combined_paths_empty_input() -> None:
    assert cmp._combined_road_paths([], []) == []


def test_combined_paths_skip_empty_classes_and_empty_segments() -> None:
    paths = cmp._combined_road_paths([_seg(), _seg((0, 0), (1, 1))], ["motorway", "primary"])
    assert [name for name, _ in paths] == ["primary"]
    assert _codes(paths[0][1]) == [M, L]


def test_combined_paths_single_point_segment_is_a_lone_moveto() -> None:
    paths = cmp._combined_road_paths([_seg((4, 4)), _seg((0, 0), (1, 1))], ["primary", "primary"])
    path = paths[0][1]
    assert _codes(path) == [M, M, L]
    assert np.array_equal(_vertices(path), [[4, 4], [0, 0], [1, 1]])


def test_combined_paths_keep_nan_vertices() -> None:
    seg = _seg((0, 0), (np.nan, np.nan), (2, 2), (3, 2))
    path = cmp._combined_road_paths([seg], ["primary"])[0][1]
    assert np.array_equal(_vertices(path), seg, equal_nan=True)
    assert _codes(path) == [M, L, L, L]


def test_combined_paths_unknown_class_raises() -> None:
    with pytest.raises(KeyError):
        cmp._combined_road_paths([_seg((0, 0), (1, 1))], ["footway"])


# --- _add_road_artists ---


def test_road_artists_per_mode() -> None:
    prepared = _prepared([_seg((1, 1), (2, 2)), _seg((3, 3), (4, 4))], ["primary", "default"])
    fig = Figure()
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    cmp._add_road_artists(ax, prepared, cmp.load_theme("noir"), 1.5, "separate")
    assert [type(c) for c in ax.collections] == [LineCollection]

    ax2 = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    theme = cmp.load_theme("noir")
    cmp._add_road_artists(ax2, prepared, theme, 1.5, "combined")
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


def test_render_poster_default_is_separate(tmp_path: Path) -> None:
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:32633", always_xy=True).transform(12.3, 45.0)
    # Two crossing edges of one class around the map center.
    prepared = _prepared(
        [_seg((x - 100, y - 100), (x + 100, y + 100)), _seg((x - 100, y + 100), (x + 100, y - 100))], ["primary", "primary"]
    )
    theme = cmp.load_theme("noir")

    def render(road_render: cmp.RoadRender | None) -> bytes:
        out = tmp_path / f"{road_render}.png"
        args = (prepared, theme, (45.0, 12.3), 500.0, str(out), "png", cmp.DEFAULT_LAYERS_CONFIG)
        if road_render is None:
            cmp.render_poster(*args, width=2, height=2)
        else:
            cmp.render_poster(*args, width=2, height=2, road_render=road_render)
        return out.read_bytes()

    files = {"default": render(None), "separate": render("separate"), "combined": render("combined")}
    assert files["default"] == files["separate"]
    assert files["combined"] != files["separate"]


def test_render_worker_passes_road_options(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[object] = []

    def fake_render(*_args: object, **kwargs: object) -> None:
        seen.append((kwargs.get("road_render"), kwargs.get("road_twins")))

    monkeypatch.setattr(cmp, "render_poster", fake_render)
    monkeypatch.setitem(cmp._PREPARED_CACHE_MEMO, "key", _prepared([], []))
    theme = cmp.load_theme("noir")
    out = cmp._render_worker(theme, "key", (45.0, 12.3), 500.0, "x.png", "png", cmp.DEFAULT_LAYERS_CONFIG,
                             2, 2, "c", "C", None, None, None, None, "combined", "drop")
    assert out == "x.png"
    assert seen == [("combined", "drop")]


# --- --road-twins ---


def _keep(segments: list[NDArray[np.float64]], classes: list[str] | None = None) -> list[bool]:
    mask: list[bool] = cmp._road_twin_keep_mask(segments, classes or ["residential"] * len(segments)).tolist()
    return mask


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


def test_drop_road_twins_filters_every_field() -> None:
    other = _seg((5, 5), (6, 6))
    prepared = _prepared([A, other, A[::-1].copy()], ["residential", "motorway", "residential"])
    dropped = cmp._drop_road_twins(prepared)
    assert dropped["classes"] == ["residential", "motorway"]
    assert [s.tolist() for s in dropped["segments"]] == [A.tolist(), other.tolist()]
    assert dropped["base_widths"].tolist() == [0.4, 1.2]
    assert len(prepared["segments"]) == 3, "input bundle unchanged"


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
    default = render("default", two_way, None)
    assert default == render("keep", two_way, "keep")
    dropped = render("drop", two_way, "drop")
    assert dropped != default
    assert dropped == render("drop_again", two_way, "drop")
    assert dropped == render("no_twins", [street, oneway], "keep")
