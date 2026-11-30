"""Offline tests for model3d.py (--format stl): heights, rasterising, mesh and STL writer."""

import os
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from matplotlib.path import Path as MplPath
from numpy.typing import NDArray

from maptoposter import model3d
from maptoposter import road_classes
from maptoposter import terrain


def _directed_edges(faces: NDArray[np.intp]) -> list[tuple[int, int]]:
    return [(int(a), int(b)) for f in faces for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0]))]


def _signed_volume(triangles: NDArray[np.float64]) -> float:
    v0, v1, v2 = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    return float(np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum() / 6.0)


# --- mesh ---


@pytest.mark.parametrize(("nx", "ny"), [(2, 2), (3, 2), (5, 7), (9, 4)])
def test_mesh_is_watertight_and_consistently_oriented(nx: int, ny: int) -> None:
    heights = np.random.default_rng(nx * ny).uniform(2.0, 9.0, (ny, nx))
    vertices, faces = model3d.mesh(heights, 10.0, 20.0)
    assert len(faces) == model3d.triangle_count(nx, ny)

    directed = _directed_edges(faces)
    assert len(set(directed)) == len(directed), "each directed edge once: consistent winding"
    assert all((b, a) in set(directed) for a, b in directed), "every edge has its reverse"
    undirected = Counter(tuple(sorted(e)) for e in directed)
    assert set(undirected.values()) == {2}, "every edge is shared by exactly two faces"
    assert set(np.unique(faces).tolist()) == set(range(len(vertices))), "no unused vertex"

    triangles = vertices[faces]
    lengths = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
    assert lengths.min() > 0, "no degenerate face"


def test_mesh_of_a_flat_field_is_a_box_with_outward_normals() -> None:
    vertices, faces = model3d.mesh(np.full((6, 4), 3.0), 10.0, 20.0)
    triangles = vertices[faces]
    assert _signed_volume(triangles) == pytest.approx(10.0 * 20.0 * 3.0)
    normals = model3d.facet_normals(triangles)
    centroid = triangles.mean(axis=1) - np.array([5.0, 10.0, 1.5])
    assert (np.einsum("ij,ij->i", normals, centroid) > 0).all(), "every normal points away from the box centre"
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0)


def test_mesh_bounding_box_and_bottom() -> None:
    heights = np.random.default_rng(1).uniform(2.0, 9.0, (8, 5))
    vertices, faces = model3d.mesh(heights, 30.0, 45.0)
    np.testing.assert_allclose(vertices.min(axis=0), (0.0, 0.0, 0.0))
    np.testing.assert_allclose(vertices.max(axis=0), (30.0, 45.0, heights.max()))
    triangles = vertices[faces]
    normals = model3d.facet_normals(triangles)
    bottom = (triangles[:, :, 2] == 0.0).all(axis=1)
    np.testing.assert_allclose(normals[bottom], np.broadcast_to((0.0, 0.0, -1.0), normals[bottom].shape))
    assert int(bottom.sum()) == 2 * (5 - 1) + 2 * (8 - 1)
    assert _signed_volume(triangles) > 0
    # Top: vertex (j, i) at (i * dx, j * dy, heights[j, i]); row 0 is y = 0.
    np.testing.assert_allclose(vertices[: heights.size, 2], heights.ravel())
    np.testing.assert_allclose(vertices[5 * 3 + 2, :2], (2 * 30.0 / 4, 3 * 45.0 / 7))


# --- heights ---


def test_flat_terrain_is_base_only() -> None:
    heights = model3d.terrain_heights(np.full((3, 4), 250.0), 0.05, 3.0, 1.5)
    np.testing.assert_array_equal(heights, np.full((3, 4), 3.0))


def test_slope_gives_the_expected_height_and_exaggeration_scales() -> None:
    # 100 m rise; 100 mm model of a 1000 m map: 0.1 mm per metre.
    elevation = np.tile(np.linspace(20.0, 120.0, 11), (3, 1))
    heights = model3d.terrain_heights(elevation, 100.0 / 1000.0, 3.0, 1.5)
    assert heights.min() == pytest.approx(3.0)
    assert heights.max() == pytest.approx(3.0 + 100.0 * 0.1 * 1.5)
    np.testing.assert_allclose(np.diff(heights[0]), 10.0 * 0.1 * 1.5)
    doubled = model3d.terrain_heights(elevation, 0.1, 3.0, 3.0)
    np.testing.assert_allclose(doubled - 3.0, 2.0 * (heights - 3.0))


def test_sea_counts_as_zero_metres() -> None:
    heights = model3d.terrain_heights(np.array([[-40.0, -5.0, 0.0, 10.0]]), 1.0, 3.0, 1.0)
    np.testing.assert_allclose(heights, [[3.0, 3.0, 3.0, 13.0]])


def test_roads_raised_water_lowered_routes_on_top() -> None:
    surface = np.array([[3.0, 3.0, 1.8, 1.2, 5.0, 5.0, 5.0]])
    roads = np.array([[True, False, False, False, True, True, False]])
    water = np.array([[False, True, True, True, True, False, False]])
    routes = np.array([[False, False, False, False, False, True, True]])
    heights = model3d.feature_heights(surface, roads, water, routes)
    expected = [
        3.0 + model3d.ROAD_HEIGHT_MM,
        3.0 - model3d.WATER_DEPTH_MM,
        model3d.WATER_FLOOR_MM,  # 1.8 - 0.6 is below the floor
        1.2,  # already below the floor: never raised to it
        5.0 + model3d.ROAD_HEIGHT_MM,  # road over water: a bridge
        5.0 + model3d.ROUTE_HEIGHT_MM,  # route over road
        5.0 + model3d.ROUTE_HEIGHT_MM,
    ]
    np.testing.assert_allclose(heights, [expected])
    np.testing.assert_array_equal(model3d.feature_heights(surface), surface)


def test_road_widths_cover_every_class_and_are_printable() -> None:
    assert set(model3d.ROAD_WIDTHS_MM) == set(road_classes.ROAD_CLASSES)
    assert min(model3d.ROAD_WIDTHS_MM.values()) >= model3d.MIN_FEATURE_WIDTH_MM == 0.4
    assert model3d.ROUTE_WIDTH_MM >= model3d.MIN_FEATURE_WIDTH_MM


def test_resample_terrain_is_bilinear_and_clamps() -> None:
    gx = np.linspace(5.0, 95.0, 10)
    gy = np.linspace(5.0, 195.0, 20)
    elevation = (2.0 * gx[None, :] + 3.0 * gy[:, None]).astype(np.float32)
    grid = terrain.TerrainGrid(elevation, gx, gy, 12)
    model = model3d.model_grid((0.0, 100.0), (0.0, 200.0), 50.0, 2.5)
    result = model3d.resample_terrain(grid, model)
    assert result.shape == (model.ny, model.nx)
    x = np.clip(model.x, 5.0, 95.0)
    y = np.clip(model.y, 5.0, 195.0)
    np.testing.assert_allclose(result, 2.0 * x[None, :] + 3.0 * y[:, None], rtol=1e-6)


def test_model_grid_size_and_scale() -> None:
    model = model3d.model_grid((1000.0, 4000.0), (0.0, 4000.0), 150.0, 0.25)
    assert (model.nx, model.ny) == (601, 801)
    assert model.depth_mm == pytest.approx(200.0)
    assert model.cell_mm == pytest.approx(0.25)
    assert model.mm_per_m == pytest.approx(0.05)
    np.testing.assert_allclose(model.x[[0, -1]], (1000.0, 4000.0))
    assert model.triangle_count == 2 * 600 * 800 + 3 * (2 * 600 + 2 * 800)


# --- rasterising ---


def _crossing_width_cells(mask: NDArray[np.bool_], axis: int) -> int:
    """Covered cells across a straight road, in the middle of the grid."""
    middle = mask.shape[1 - axis] // 2
    line = mask[:, middle] if axis == 0 else mask[middle, :]
    return int(line.sum())


@pytest.mark.parametrize("resolution", [0.1, 0.2, 0.25, 0.35, 0.5])
def test_thinnest_road_is_at_least_the_minimum_width(resolution: float) -> None:
    model = model3d.model_grid((0.0, 100.0), (0.0, 100.0), 20.0, resolution)
    width = model3d.ROAD_WIDTHS_MM["residential"]
    across = MplPath(np.array([[0.0, 50.3], [100.0, 50.3]]))
    down = MplPath(np.array([[50.3, 0.0], [50.3, 100.0]]))
    for path, axis in ((across, 0), (down, 1)):
        mask = model3d.line_mask(model, [path], [width])
        cells = _crossing_width_cells(mask, axis)
        assert cells * model.cell_mm >= model3d.MIN_FEATURE_WIDTH_MM - 1e-9, (resolution, cells)
        assert cells <= model3d.line_pixels(width, model.cell_mm) + 1


def test_line_widths_follow_the_road_class() -> None:
    model = model3d.model_grid((0.0, 100.0), (0.0, 100.0), 20.0, 0.1)
    path = MplPath(np.array([[0.0, 50.3], [100.0, 50.3]]))
    narrow = _crossing_width_cells(model3d.line_mask(model, [path], [model3d.ROAD_WIDTHS_MM["residential"]]), 0)
    wide = _crossing_width_cells(model3d.line_mask(model, [path], [model3d.ROAD_WIDTHS_MM["motorway"]]), 0)
    assert narrow < wide
    assert abs(wide * model.cell_mm - model3d.ROAD_WIDTHS_MM["motorway"]) <= model.cell_mm


def test_polygon_mask_rows_start_south() -> None:
    model = model3d.model_grid((0.0, 100.0), (0.0, 200.0), 10.0, 0.5)
    south_half = MplPath(np.array([[-10.0, -10.0], [110.0, -10.0], [110.0, 100.0], [-10.0, 100.0], [-10.0, -10.0]]), closed=True)
    mask = model3d.polygon_mask(model, [south_half])
    assert mask.shape == (model.ny, model.nx)
    assert mask[0].all() and not mask[-1].any()
    assert mask.mean() == pytest.approx(0.5, abs=2.0 / model.ny)
    assert not model3d.polygon_mask(model, []).any()
    assert not model3d.line_mask(model, [], []).any()


# --- STL ---


def test_stl_round_trip(tmp_path: Path) -> None:
    vertices, faces = model3d.mesh(np.random.default_rng(2).uniform(2.0, 5.0, (4, 6)), 12.0, 8.0)
    triangles = vertices[faces]
    path = tmp_path / "out" / "model.stl"
    size = model3d.write_stl(path, vertices, faces)
    data = path.read_bytes()
    assert size == len(data) == 84 + 50 * len(faces)
    assert data[:80] == model3d.STL_HEADER and len(model3d.STL_HEADER) == 80
    assert data[:80].rstrip() == b"maptoposter terrain model"
    assert int.from_bytes(data[80:84], "little") == len(faces)
    header, records = model3d.read_stl(path)
    assert header == model3d.STL_HEADER
    np.testing.assert_array_equal(records["vertices"], triangles.astype(np.float32))
    np.testing.assert_allclose(records["normal"], model3d.facet_normals(triangles), atol=1e-6)
    assert (records["attr"] == 0).all()
    assert list(tmp_path.joinpath("out").iterdir()) == [path]


def test_stl_chunks_match_one_chunk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    vertices, faces = model3d.mesh(np.random.default_rng(3).uniform(2.0, 5.0, (5, 7)), 12.0, 8.0)
    one = tmp_path / "one.stl"
    model3d.write_stl(one, vertices, faces)
    chunk = 7
    assert len(faces) % chunk != 0, "the last chunk is partial"
    monkeypatch.setattr(model3d, "STL_CHUNK_FACES", chunk)
    many = tmp_path / "many.stl"
    size = model3d.write_stl(many, vertices, faces)
    assert many.read_bytes() == one.read_bytes()
    assert size == 84 + 50 * len(faces)
    _, records = model3d.read_stl(many)
    assert len(records) == len(faces)
    np.testing.assert_allclose(records["normal"], model3d.facet_normals(vertices[faces]), atol=1e-6)


def test_failed_stl_write_leaves_no_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken_replace(*_args: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", broken_replace)
    vertices, faces = model3d.mesh(np.full((2, 2), 3.0), 1.0, 1.0)
    with pytest.raises(OSError, match="disk full"):
        model3d.write_stl(tmp_path / "model.stl", vertices, faces)
    assert list(tmp_path.iterdir()) == []


def test_build_model_end_to_end(tmp_path: Path) -> None:
    model = model3d.model_grid((0.0, 1000.0), (0.0, 500.0), 40.0, 0.5)
    gx, gy = np.meshgrid(model.x, model.y)
    elevation = 50.0 * gx / 1000.0
    road = MplPath(np.array([[0.0, 250.0], [1000.0, 250.0]]))
    river = MplPath(np.array([[400.0, 0.0], [600.0, 0.0], [600.0, 500.0], [400.0, 500.0], [400.0, 0.0]]), closed=True)
    route = np.array([[100.0, 100.0], [900.0, 400.0]])
    result = model3d.build_model(tmp_path / "m.stl", model, elevation, [("motorway", road)], [river], [route], 3.0, 1.5)
    assert (result.width_mm, result.depth_mm) == (40.0, 20.0)
    assert result.triangles == model.triangle_count
    relief = 50.0 * model.mm_per_m * 1.5
    assert 3.0 + relief + model3d.ROAD_HEIGHT_MM <= result.height_mm <= 3.0 + relief + model3d.ROUTE_HEIGHT_MM
    _, records = model3d.read_stl(tmp_path / "m.stl")
    assert len(records) == result.triangles and result.file_bytes == 84 + 50 * result.triangles
    points = records["vertices"].reshape(-1, 3)
    np.testing.assert_allclose(points.min(axis=0), (0.0, 0.0, 0.0), atol=1e-5)
    np.testing.assert_allclose(points.max(axis=0), (40.0, 20.0, result.height_mm), rtol=1e-5)
    assert _signed_volume(records["vertices"].astype(np.float64)) > 40.0 * 20.0 * 3.0 * 0.9
