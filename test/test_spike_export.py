"""Tests for the display list recorder of the Rust renderer spike (maptoposter-rs/).

A small figure with each kind of record (path, path collection, markers, fade,
text) is recorded while it is saved, then replayed with matplotlib's Agg
primitives: the replay must give the saved pixels. Unknown draw calls raise.
"""

import io
from collections.abc import Callable

import numpy as np
import pytest
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.backend_bases import RendererBase
from matplotlib.backends.backend_agg import FigureCanvasAgg, RendererAgg
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle
from matplotlib.path import Path as MplPath
from numpy.typing import NDArray

from maptoposter.render.fades import create_gradient_fade
# maptoposter-rs/ is on the pytest pythonpath (pyproject.toml).
from recorder import SceneRecorder, UnrecordedDrawError
from replay_check import replay
from scene_format import FadeRecord, ImageRecord, PathRecord, Scene, TextRecord, parse_scene, write_scene

DPI = 100


def _figure() -> tuple[Figure, Axes]:
    fig = Figure(figsize=(2.4, 3.2), facecolor="#101010")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    ax.set_position((0.0, 0.0, 1.0, 1.0))
    ax.set_facecolor("#101010")
    ax.set_axis_off()
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    return fig, ax


def _poster_like(ax: Axes) -> None:
    """A filled polygon collection, a compound road path, a line collection, a curved patch, a divider, a fade and text."""
    squares = [
        MplPath(np.array([[1, 1], [4, 1.5], [3.5, 4], [1, 3], [1, 1]]), closed=True),
        MplPath(np.array([[6, 6], [9, 6], [9, 9], [6, 6]], dtype=float), closed=True),
    ]
    ax.add_collection(PathCollection(squares, facecolor="#2a4060", edgecolor="none", zorder=0.5), autolim=False)
    road = MplPath(np.array([[0, 5], [5, 5.3], [10, 4.7], [np.nan, np.nan], [2, 0], [2.2, 10]]), [1, 2, 2, 2, 1, 2])
    ax.add_collection(PathCollection([road], facecolors="none", edgecolors="#e0e0e0", linewidths=1.5, antialiaseds=True, zorder=1), autolim=False)
    ax.add_collection(LineCollection([[[0, 0], [10, 10]], [[0, 10], [10, 0]]], colors=["#808080", "#a0a0a0"], linewidths=[0.5, 2.0], zorder=2), autolim=False)
    ax.add_patch(Circle((5, 5), 1.3, facecolor="#405020", edgecolor="#c0c0c0", linewidth=1.0, zorder=3))
    ax.plot([2, 8], [2.5, 2.5], color="white", linewidth=1, dashes=(3, 2), zorder=11)
    create_gradient_fade(ax, "#101010", location="bottom", zorder=10)
    font = FontProperties(fname="fonts/Roboto-Bold.ttf", size=14)
    ax.text(0.5, 0.14, "T  E  S  T", transform=ax.transAxes, color="white", ha="center", fontproperties=font, zorder=11)
    ax.text(0.5, 0.05, "0.7 alpha", transform=ax.transAxes, color="white", alpha=0.7, ha="center",
            fontproperties=FontProperties(fname="fonts/Roboto-Light.ttf", size=8), zorder=11)


def _record(fig: Figure) -> tuple[Scene, NDArray[np.uint8]]:
    """Save the figure as raw RGBA while recording: (scene, saved pixels)."""
    buf = io.BytesIO()
    with SceneRecorder() as recorder:
        fig.savefig(buf, format="raw", dpi=DPI, facecolor=fig.get_facecolor())
    scene = recorder.scene()
    pixels = np.frombuffer(buf.getvalue(), dtype=np.uint8).reshape(scene.height, scene.width, 4)
    return scene, pixels


def _roundtrip(scene: Scene, coord_bytes: int) -> Scene:
    """The scene written to bytes and read back."""
    out = io.BytesIO()
    write_scene(scene, out, coord_bytes)
    return parse_scene(out.getvalue())


def test_poster_like_figure_replays_identically() -> None:
    fig, ax = _figure()
    _poster_like(ax)
    scene, saved = _record(fig)
    kinds = {type(r) for r in scene.records}
    assert {PathRecord, FadeRecord, TextRecord} <= kinds
    assert ImageRecord not in kinds  # The fade took the fast path.
    assert np.array_equal(replay(scene), saved)
    # The file with float64 coordinates holds the same scene.
    assert np.array_equal(replay(_roundtrip(scene, 8)), saved)


def test_float32_file_differs_only_by_coordinate_rounding() -> None:
    fig, ax = _figure()
    _poster_like(ax)
    scene, saved = _record(fig)
    replayed = replay(_roundtrip(scene, 4))
    assert np.abs(replayed.astype(int) - saved.astype(int)).max() <= 2


def test_records_are_in_pixel_coordinates_y_down() -> None:
    fig, ax = _figure()
    ax.add_collection(LineCollection([[[0, 9], [10, 9]]], colors="white", linewidths=1), autolim=False)
    scene, _ = _record(fig)
    line = [r for r in scene.records if isinstance(r, PathRecord) and r.stroke is not None][-1]
    # Data y 9 of 0..10 is 10% from the top of a 320 px canvas.
    assert np.allclose(line.vertices[:, 1], 32.0, atol=0.5)
    assert scene.width == 240 and scene.height == 320


def test_text_record_holds_string_font_and_glyphs() -> None:
    fig, ax = _figure()
    ax.text(0.5, 0.5, "AB", transform=ax.transAxes, color="white", fontproperties=FontProperties(fname="fonts/Roboto-Bold.ttf", size=20))
    scene, saved = _record(fig)
    (text,) = [r for r in scene.records if isinstance(r, TextRecord)]
    assert text.text == "AB"
    assert text.font_path.endswith("Roboto-Bold.ttf")
    assert text.size_px == pytest.approx(20 * DPI / 72)
    assert len(text.glyphs) == 2
    # Baseline anchor: glyph bottoms sit on it (y down).
    assert text.y == pytest.approx(160, abs=1)
    assert all(g.y + g.mask.shape[0] == pytest.approx(text.y, abs=1) for g in text.glyphs)
    assert np.array_equal(replay(scene), saved)


def test_markers_replay_identically() -> None:
    fig, ax = _figure()
    # Positions at many pixel fractions (0.24 px per data step of 0.01).
    xs = np.linspace(0.5, 9.5, 23)
    ax.plot(xs, np.linspace(1.03, 8.91, 23), linestyle="none", marker="o", markersize=6, color="#d0d0d0", markeredgecolor="#606060")
    ax.plot(xs, np.linspace(8.07, 1.4, 23), linestyle="none", marker="s", markersize=4, color="#a0a0a0")
    scene, saved = _record(fig)
    assert sum(1 for r in scene.records if isinstance(r, PathRecord) and r.source == 2) == 46
    assert np.array_equal(replay(scene), saved)


def _fails(fig: Figure, match: str) -> None:
    with pytest.raises(UnrecordedDrawError, match=match):
        _record(fig)


def test_quad_mesh_raises() -> None:
    fig, ax = _figure()
    ax.pcolormesh(np.arange(12).reshape(3, 4))
    _fails(fig, "draw_quad_mesh")


def test_hatch_raises() -> None:
    fig, ax = _figure()
    ax.add_patch(Circle((5, 5), 2, hatch="//"))
    _fails(fig, "hatch")


def test_mathtext_raises() -> None:
    fig, ax = _figure()
    ax.text(0.5, 0.5, r"$x^2$")
    _fails(fig, "mathtext")


class _DirectWrite(Artist):
    """An artist that writes into the Agg buffer, as the --topo hillshade fast path does."""

    def draw(self, renderer: RendererBase) -> None:
        buffer_rgba: Callable[[], memoryview] = getattr(renderer, "buffer_rgba")
        np.asarray(buffer_rgba())[0, 0] = 255


def test_direct_buffer_write_raises() -> None:
    fig, ax = _figure()
    ax.add_artist(_DirectWrite())
    _fails(fig, "direct pixel buffer access")


def test_recorder_restores_matplotlib() -> None:
    fig, ax = _figure()
    _poster_like(ax)
    _record(fig)
    plain = io.BytesIO()
    fig.savefig(plain, format="raw", dpi=DPI, facecolor=fig.get_facecolor())  # No recorder: no proxy left behind.
    get_renderer: Callable[[], RendererAgg] = getattr(fig.canvas, "get_renderer")  # No type hints.
    assert type(get_renderer()._renderer).__name__ == "RendererAgg"
