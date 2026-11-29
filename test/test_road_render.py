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


def test_render_worker_passes_road_render(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[object] = []

    def fake_render(*_args: object, **kwargs: object) -> None:
        seen.append(kwargs.get("road_render"))

    monkeypatch.setattr(cmp, "render_poster", fake_render)
    monkeypatch.setitem(cmp._PREPARED_CACHE_MEMO, "key", _prepared([], []))
    theme = cmp.load_theme("noir")
    out = cmp._render_worker(theme, "key", (45.0, 12.3), 500.0, "x.png", "png", cmp.DEFAULT_LAYERS_CONFIG,
                             2, 2, "c", "C", None, None, None, None, "combined")
    assert out == "x.png"
    assert seen == ["combined"]
