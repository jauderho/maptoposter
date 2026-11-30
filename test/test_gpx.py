"""Offline tests for --gpx: the GPX parser and the route artists."""

import time
from pathlib import Path

import matplotlib.colors as mcolors
import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.collections import Collection, LineCollection
from matplotlib.figure import Figure
from numpy.typing import NDArray
from pyproj import Transformer

from maptoposter import gpx as gpx_lib
from maptoposter import layers as layers_lib
from maptoposter.options import RenderOptions
from maptoposter import parallel
from maptoposter import prepare
from maptoposter import themes as theme_lib
from maptoposter.render import poster
from maptoposter.render import routes as render_routes

GPX11 = "http://www.topografix.com/GPX/1/1"
GPX10 = "http://www.topografix.com/GPX/1/0"
CRS = "EPSG:32633"
CENTER = (45.0, 12.3)


def _gpx(tmp_path: Path, body: str, ns: str | None = GPX11, name: str = "route.gpx") -> str:
    xmlns = f' xmlns="{ns}"' if ns else ""
    path = tmp_path / name
    path.write_text(f'<?xml version="1.0" encoding="UTF-8"?>\n<gpx version="1.1" creator="test"{xmlns}>{body}</gpx>', encoding="utf-8")
    return str(path)


def _pts(tag: str, *points: tuple[float, float]) -> str:
    return "".join(f'<{tag} lat="{lat}" lon="{lon}"><ele>1</ele></{tag}>' for lat, lon in points)


def _trk(*segments: list[tuple[float, float]]) -> str:
    return "<trk><name>t</name>" + "".join(f"<trkseg>{_pts('trkpt', *seg)}</trkseg>" for seg in segments) + "</trk>"


def _as_lists(routes: list[NDArray[np.float64]]) -> list[list[list[float]]]:
    return [route.tolist() for route in routes]


# --- load_gpx ---


@pytest.mark.parametrize("ns", [GPX11, GPX10, None])
def test_track_segments_in_every_namespace(tmp_path: Path, ns: str | None) -> None:
    path = _gpx(tmp_path, _trk([(45.0, 12.3), (45.1, 12.4)], [(45.2, 12.5), (45.3, 12.6), (45.4, 12.7)]), ns)
    routes = gpx_lib.load_gpx(path)
    assert all(route.dtype == np.float64 and route.shape[1] == 2 for route in routes)
    assert _as_lists(routes) == [[[45.0, 12.3], [45.1, 12.4]], [[45.2, 12.5], [45.3, 12.6], [45.4, 12.7]]]


def test_routes_and_tracks_waypoints_ignored(tmp_path: Path) -> None:
    body = (
        _pts("wpt", (10.0, 10.0))
        + f"<rte><name>r</name>{_pts('rtept', (1.0, 2.0), (3.0, 4.0))}</rte>"
        + _trk([(5.0, 6.0), (7.0, 8.0)])
    )
    routes = gpx_lib.load_gpx(_gpx(tmp_path, body))
    assert _as_lists(routes) == [[[5.0, 6.0], [7.0, 8.0]], [[1.0, 2.0], [3.0, 4.0]]]


def test_one_point_segment_is_skipped(tmp_path: Path) -> None:
    routes = gpx_lib.load_gpx(_gpx(tmp_path, _trk([(1.0, 1.0)], [(2.0, 2.0), (3.0, 3.0)])))
    assert _as_lists(routes) == [[[2.0, 2.0], [3.0, 3.0]]]


def test_points_in_another_namespace_are_ignored(tmp_path: Path) -> None:
    points = '<x:trkpt lat="1" lon="1"/><x:trkpt lat="2" lon="2"/>'
    other = f'<x:trk xmlns:x="urn:other"><x:trkseg>{points}</x:trkseg></x:trk>'
    with pytest.raises(gpx_lib.GpxError, match="no track or route points"):
        gpx_lib.load_gpx(_gpx(tmp_path, other))
    # A GPX 1.0 point in a GPX 1.1 file is not a GPX 1.1 point either.
    with pytest.raises(gpx_lib.GpxError, match="no track or route points"):
        gpx_lib.load_gpx(_gpx(tmp_path, _trk([(1.0, 1.0), (2.0, 2.0)]).replace("<trk>", f'<trk xmlns="{GPX10}">'), GPX11))


@pytest.mark.parametrize(
    ("body", "ns", "message"),
    [
        (_pts("wpt", (1.0, 1.0), (2.0, 2.0)), GPX11, "no track or route points"),
        ("<trk><trkseg></trkseg></trk>", GPX11, "no track or route points"),
        (_trk([(1.0, 1.0)], [(2.0, 2.0)]), GPX11, "no track segment or route with two or more points"),
        (_trk([(1.0, 1.0), (2.0, 2.0)]), "http://www.topografix.com/GPX/2/0", "not a GPX 1.0 or 1.1 file"),
        ('<trk><trkseg><trkpt lon="1"/><trkpt lat="2" lon="2"/></trkseg></trk>', GPX11, "a point has no lat attribute"),
        ('<trk><trkseg><trkpt lat="1"/><trkpt lat="2" lon="2"/></trkseg></trk>', GPX11, "a point has no lon attribute"),
        ('<trk><trkseg><trkpt lat="north" lon="1"/></trkseg></trk>', GPX11, "lat 'north' is not a number"),
        ('<trk><trkseg><trkpt lat="1" lon=""/></trkseg></trk>', GPX11, "lon '' is not a number"),
        ('<trk><trkseg><trkpt lat="nan" lon="1"/></trkseg></trk>', GPX11, "lat 'nan' is out of range"),
        ('<trk><trkseg><trkpt lat="1" lon="inf"/></trkseg></trk>', GPX11, "lon 'inf' is out of range"),
        ('<trk><trkseg><trkpt lat="90.5" lon="1"/></trkseg></trk>', GPX11, "lat '90.5' is out of range"),
        ('<trk><trkseg><trkpt lat="1" lon="-180.1"/></trkseg></trk>', GPX11, "lon '-180.1' is out of range"),
    ],
)
def test_bad_content_is_a_gpx_error_naming_the_file(tmp_path: Path, body: str, ns: str, message: str) -> None:
    path = _gpx(tmp_path, body, ns)
    with pytest.raises(gpx_lib.GpxError, match=message) as info:
        gpx_lib.load_gpx(path)
    assert str(info.value).startswith(f"GPX file '{path}': ")
    assert "\n" not in str(info.value)


def test_boundary_coordinates_are_accepted(tmp_path: Path) -> None:
    routes = gpx_lib.load_gpx(_gpx(tmp_path, _trk([(-90.0, -180.0), (90.0, 180.0)])))
    assert _as_lists(routes) == [[[-90.0, -180.0], [90.0, 180.0]]]


def test_missing_file_and_not_xml(tmp_path: Path) -> None:
    missing = str(tmp_path / "missing.gpx")
    with pytest.raises(gpx_lib.GpxError, match=r"^GPX file '.*missing\.gpx': cannot read it: "):
        gpx_lib.load_gpx(missing)
    with pytest.raises(gpx_lib.GpxError, match="cannot read it"):
        gpx_lib.load_gpx(str(tmp_path))
    (tmp_path / "bad.gpx").write_text("not xml at all", encoding="utf-8")
    with pytest.raises(gpx_lib.GpxError, match=r"bad\.gpx': not valid XML: syntax error"):
        gpx_lib.load_gpx(str(tmp_path / "bad.gpx"))
    (tmp_path / "cut.gpx").write_text(f'<gpx xmlns="{GPX11}"><trk>', encoding="utf-8")
    with pytest.raises(gpx_lib.GpxError, match="not valid XML"):
        gpx_lib.load_gpx(str(tmp_path / "cut.gpx"))
    (tmp_path / "other.gpx").write_text("<kml><trk/></kml>", encoding="utf-8")
    with pytest.raises(gpx_lib.GpxError, match=r"not a GPX 1.0 or 1.1 file \(root element 'kml'\)"):
        gpx_lib.load_gpx(str(tmp_path / "other.gpx"))


def test_billion_laughs_is_rejected_fast(tmp_path: Path) -> None:
    entities = '<!ENTITY lol0 "lol">' + "".join(
        f'<!ENTITY lol{i} "{f"&lol{i - 1};" * 10}">' for i in range(1, 10)
    )
    path = tmp_path / "bomb.gpx"
    path.write_text(
        f'<?xml version="1.0"?><!DOCTYPE gpx [{entities}]><gpx xmlns="{GPX11}"><trk><name>&lol9;</name></trk></gpx>',
        encoding="utf-8",
    )
    start = time.perf_counter()
    with pytest.raises(gpx_lib.GpxError, match=r"bomb\.gpx': DOCTYPE declarations are not allowed"):
        gpx_lib.load_gpx(str(path))
    assert time.perf_counter() - start < 1.0


def test_external_entity_doctype_is_rejected(tmp_path: Path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("SECRET", encoding="utf-8")
    path = tmp_path / "xxe.gpx"
    path.write_text(
        f'<!DOCTYPE gpx SYSTEM "{secret.as_uri()}"><gpx xmlns="{GPX11}"><trk><trkseg>'
        f'<trkpt lat="1" lon="1"/><trkpt lat="2" lon="2"/></trkseg></trk></gpx>',
        encoding="utf-8",
    )
    with pytest.raises(gpx_lib.GpxError, match="DOCTYPE declarations are not allowed"):
        gpx_lib.load_gpx(str(path))


def test_undeclared_entity_is_not_valid_xml(tmp_path: Path) -> None:
    with pytest.raises(gpx_lib.GpxError, match="not valid XML: undefined entity"):
        gpx_lib.load_gpx(_gpx(tmp_path, "<trk><name>&lol;</name></trk>"))


# --- _add_route_artists / render_poster ---


def _route_near_center() -> NDArray[np.float64]:
    return np.array([[CENTER[0] - 0.001, CENTER[1] - 0.001], [CENTER[0], CENTER[1]], [CENTER[0] + 0.001, CENTER[1]]])


def _limits() -> tuple[tuple[float, float], tuple[float, float]]:
    x, y = Transformer.from_crs("EPSG:4326", CRS, always_xy=True).transform(CENTER[1], CENTER[0])
    return (x - 500, x + 500), (y - 500, y + 500)


def test_route_artists_color_width_zorder_and_projection(caplog: pytest.LogCaptureFixture) -> None:
    route = _route_near_center()
    ax = Figure().add_subplot()
    xlim, ylim = _limits()
    theme = theme_lib.load_theme("noir")
    with caplog.at_level("WARNING", logger=render_routes.logger.name):
        render_routes._add_route_artists(ax, [route, route[:2]], CRS, {**theme, "route": "#FF0000"}, 1.5, xlim, ylim)
    assert "No GPX route point" not in caplog.text
    (collection,) = ax.collections
    assert isinstance(collection, LineCollection)
    assert collection.get_zorder() == render_routes.ROUTE_ZORDER
    assert 1.05 < render_routes.ROUTE_ZORDER < 10
    assert np.array_equal(collection.get_color(), mcolors.to_rgba_array("#FF0000"))
    assert np.array_equal(collection.get_linewidth(), [render_routes.ROUTE_LINEWIDTH * 1.5])
    assert collection.get_capstyle() == "round" and collection.get_joinstyle() == "round"
    segments = collection.get_segments()
    assert [len(s) for s in segments] == [3, 2]
    x, y = Transformer.from_crs("EPSG:4326", CRS, always_xy=True).transform(route[:, 1], route[:, 0])
    assert np.allclose(segments[0], np.column_stack((x, y)))


def test_route_color_falls_back_to_text() -> None:
    ax = Figure().add_subplot()
    theme = theme_lib.load_theme("noir")
    assert "route" not in theme
    render_routes._add_route_artists(ax, [_route_near_center()], CRS, theme, 1.0, *_limits())
    assert np.array_equal(ax.collections[0].get_edgecolor(), mcolors.to_rgba_array(theme["text"]))


def test_route_outside_the_map_warns_and_is_drawn(caplog: pytest.LogCaptureFixture) -> None:
    ax = Figure().add_subplot()
    far = np.array([[CENTER[0] + 1.0, CENTER[1]], [CENTER[0] + 1.1, CENTER[1]]])
    with caplog.at_level("WARNING", logger=render_routes.logger.name):
        render_routes._add_route_artists(ax, [far], CRS, theme_lib.load_theme("noir"), 1.0, *_limits())
    assert "No GPX route point is inside the map area" in caplog.text
    assert len(ax.collections) == 1


def _prepared() -> prepare.PreparedData:
    """One residential road through the map center, in CRS."""
    x, y = Transformer.from_crs("EPSG:4326", CRS, always_xy=True).transform(CENTER[1], CENTER[0])
    coords, offsets, codes = prepare._flat_roads([np.array([[x - 100, y], [x + 100, y]])], ["residential"])
    return {
        "road_coords": coords,
        "road_offsets": offsets,
        "road_classes": codes,
        "road_twins": prepare._road_twin_flags(coords, offsets, codes),
        "polygons": {},
        "lines": {},
        "crs": CRS,
    }


def _rendered_collections(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, routes: list[NDArray[np.float64]] | None
) -> list[tuple[str, float]]:
    """(type name, zorder) of every collection render_poster adds, in order."""
    seen: list[tuple[str, float]] = []
    add_collection = Axes.add_collection

    def spy(self: Axes, collection: Collection, autolim: bool = True) -> Collection:
        seen.append((type(collection).__name__, collection.get_zorder()))
        return add_collection(self, collection, autolim=autolim)

    out = tmp_path / f"{routes is None}.png"
    with monkeypatch.context() as patch:
        patch.setattr(Axes, "add_collection", spy)
        poster.render_poster(_prepared(), theme_lib.load_theme("noir"), str(out), RenderOptions(
            CENTER, 500.0, "png", layers_lib.DEFAULT_LAYERS_CONFIG, width=2, height=2, routes=routes
        ))
    assert out.exists()
    return seen


def test_render_poster_adds_routes_only_when_given(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    without = _rendered_collections(monkeypatch, tmp_path, None)
    assert without == [("PathCollection", 1)]
    assert ("LineCollection", render_routes.ROUTE_ZORDER) not in without
    assert _rendered_collections(monkeypatch, tmp_path, []) == without
    with_routes = _rendered_collections(monkeypatch, tmp_path, [_route_near_center()])
    assert with_routes == [*without, ("LineCollection", render_routes.ROUTE_ZORDER)]


def test_render_poster_route_changes_the_poster(tmp_path: Path) -> None:
    outputs = []
    for name, routes in (("none.png", None), ("route.png", [_route_near_center()])):
        out = tmp_path / name
        poster.render_poster(_prepared(), theme_lib.load_theme("noir"), str(out), RenderOptions(
            CENTER, 500.0, "png", layers_lib.DEFAULT_LAYERS_CONFIG, width=2, height=2, routes=routes
        ))
        outputs.append(out.read_bytes())
    assert outputs[0] != outputs[1]


def test_render_worker_passes_routes(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[object] = []

    def fake_render(_prepared: object, _theme: object, _output_file: object, options: RenderOptions) -> None:
        seen.append(options.routes)

    monkeypatch.setattr(parallel, "render_poster", fake_render)
    monkeypatch.setitem(parallel._PREPARED_CACHE_MEMO, "key", _prepared())
    routes = [_route_near_center()]
    theme = theme_lib.load_theme("noir")
    for given in (routes, None):
        parallel._render_worker(theme, "key", "x.png", RenderOptions(
            CENTER, 500.0, "png", layers_lib.DEFAULT_LAYERS_CONFIG, width=2, height=2, city="c", country="C", routes=given
        ))
    parallel._render_worker(theme, "key", "x.png", RenderOptions(
        CENTER, 500.0, "png", layers_lib.DEFAULT_LAYERS_CONFIG, width=2, height=2, city="c", country="C"
    ))
    assert seen == [routes, None, None]
