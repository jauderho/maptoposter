"""
3D-printable terrain model (--format stl): one watertight binary STL.

The model covers exactly the poster's map crop (no text, fades or margins):
terrain relief on a solid base, roads and --gpx routes raised above the
terrain and water lowered into it, printable in one colour.

Pipeline (maptoposter.cli builds the inputs; this module does not import it):
  1. model_grid()      - a regular vertex grid over the crop limits: width
                         width_mm, depth from the crop aspect (= poster aspect),
                         about resolution_mm between vertices.
  2. resample_terrain() - bilinear elevation (terrain.TerrainGrid) at the vertices.
  3. terrain_heights() - base_mm + (elevation - lowest elevation in view)
                         x mm-per-metre x z_exaggeration; sea (< 0 m) is 0 m.
  4. line_mask() / polygon_mask()
                       - roads, routes and water rasterised on the grid with
                         matplotlib Agg (1 pixel = 1 vertex, no antialiasing).
  5. feature_heights() - roads +ROAD_HEIGHT_MM, routes +ROUTE_HEIGHT_MM, water
                         -WATER_DEPTH_MM (floor at least WATER_FLOOR_MM).
                         Routes win over roads, roads over water (bridges).
  6. mesh()            - top surface (2 triangles per cell), four side walls and
                         a flat bottom at z = 0 (a fan from its centre).
                         Watertight and manifold, outward (right-hand) winding.
  7. write_stl()       - binary STL with facet normals, atomic write.

All steps are vectorised numpy; no Python loop over cells or triangles.

Usage (library module; no command line switches):
  grid = model3d.model_grid(xlim, ylim, 150.0, 0.25)
  surface = model3d.terrain_heights(model3d.resample_terrain(terrain_grid, grid), grid.mm_per_m, 3.0, 1.5)
  heights = model3d.feature_heights(surface, roads, water, routes)
  vertices, faces = model3d.mesh(heights, grid.width_mm, grid.depth_mm)
  model3d.write_stl(Path("model.stl"), vertices[faces])
"""

from maptoposter.render import matplotlib_docs  # noqa: F401, I001 - before the matplotlib modules
import io
import os
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import Collection, PathCollection
from matplotlib.figure import Figure
from matplotlib.path import Path as MplPath
from numpy.typing import NDArray

if TYPE_CHECKING:
    from maptoposter.terrain import TerrainGrid

# Printable road widths per road class (road_classes.ROAD_CLASSES), in mm.
MIN_FEATURE_WIDTH_MM: Final = 0.4
ROAD_WIDTHS_MM: Final[frozendict[str, float]] = frozendict({
    "motorway": 1.2,
    "primary": 1.0,
    "secondary": 0.8,
    "tertiary": 0.6,
    "residential": 0.45,
    "default": 0.45,
})
ROAD_HEIGHT_MM: Final = 0.6
ROUTE_WIDTH_MM: Final = 1.0
ROUTE_HEIGHT_MM: Final = 1.0
WATER_DEPTH_MM: Final = 0.6
# Water is never lowered below this height above z = 0 (nor raised to it).
WATER_FLOOR_MM: Final = 1.5

# 80-byte STL header: no personal data (no place, no coordinates).
STL_HEADER: Final = b"maptoposter terrain model".ljust(80, b" ")
# Faces per write_stl chunk: bounds the float64 triangle and normal temporaries (about 150 B per face).
STL_CHUNK_FACES: Final = 1 << 14
STL_DTYPE: Final = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attr", "<u2")])

# Raster DPI: 1 point = 1 pixel, so line widths in points are pixel counts.
_RASTER_DPI: Final = 72


@dataclass(slots=True, frozen=True)
class ModelGrid:
    """Regular vertex grid of the model over the map crop: vertex (j, i) is at map (x[i], y[j]); row 0 is south."""

    nx: int
    ny: int
    xlim: tuple[float, float]
    ylim: tuple[float, float]
    width_mm: float
    depth_mm: float

    @property
    def x(self) -> NDArray[np.float64]:
        """Map x of the vertex columns, (nx,), from xlim[0] to xlim[1]."""
        return np.linspace(self.xlim[0], self.xlim[1], self.nx)

    @property
    def y(self) -> NDArray[np.float64]:
        """Map y of the vertex rows, (ny,), from ylim[0] (south) to ylim[1]."""
        return np.linspace(self.ylim[0], self.ylim[1], self.ny)

    @property
    def cell_mm(self) -> float:
        """Vertex spacing along x, in mm (along y it differs by under one part in ny)."""
        return self.width_mm / (self.nx - 1)

    @property
    def mm_per_m(self) -> float:
        """Model millimetres per map metre."""
        return self.width_mm / (self.xlim[1] - self.xlim[0])

    @property
    def triangle_count(self) -> int:
        return triangle_count(self.nx, self.ny)


def model_grid(
    xlim: tuple[float, float], ylim: tuple[float, float], width_mm: float, resolution_mm: float
) -> ModelGrid:
    """Grid over the crop limits: width_mm wide, depth from the crop aspect, about resolution_mm per cell (>= 2 vertices per side)."""
    depth_mm = width_mm * (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])
    nx = max(2, round(width_mm / resolution_mm) + 1)
    ny = max(2, round(depth_mm / resolution_mm) + 1)
    return ModelGrid(nx, ny, xlim, ylim, width_mm, depth_mm)


def triangle_count(nx: int, ny: int) -> int:
    """Triangles of the mesh of an nx x ny height field: top, walls and bottom fan."""
    perimeter = 2 * (nx - 1) + 2 * (ny - 1)
    return 2 * (nx - 1) * (ny - 1) + 3 * perimeter


# --- heights ---


def _axis_weights(points: NDArray[np.float64], centres: NDArray[np.float64]) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    """Lower index and weight of the upper neighbour of each point on an ascending regular axis (clamped at the ends)."""
    n = len(centres)
    position = np.clip((points - centres[0]) / (centres[-1] - centres[0]) * (n - 1), 0.0, n - 1.0)
    lower = np.minimum(np.floor(position).astype(np.intp), n - 2)
    return lower, position - lower


def resample_terrain(grid: TerrainGrid, model: ModelGrid) -> NDArray[np.float64]:
    """Bilinear elevation (m) of a terrain grid at the model vertices, (ny, nx). Outside the grid: the nearest edge value."""
    i, fx = _axis_weights(model.x, grid.x)
    j, fy = _axis_weights(model.y, grid.y)
    e = grid.elevation.astype(np.float64)
    fx_row, fy_col = fx[None, :], fy[:, None]
    south = e[j][:, i] * (1 - fx_row) + e[j][:, i + 1] * fx_row
    north = e[j + 1][:, i] * (1 - fx_row) + e[j + 1][:, i + 1] * fx_row
    result: NDArray[np.float64] = south * (1 - fy_col) + north * fy_col
    return result


def terrain_heights(
    elevation: NDArray[np.floating], mm_per_m: float, base_mm: float, z_exaggeration: float
) -> NDArray[np.float64]:
    """Surface height in mm: base_mm at the lowest point in view; sea and elevations below 0 m count as 0 m."""
    land = np.maximum(np.asarray(elevation, dtype=np.float64), 0.0)
    heights: NDArray[np.float64] = base_mm + (land - land.min()) * mm_per_m * z_exaggeration
    return heights


def feature_heights(
    surface: NDArray[np.float64],
    roads: NDArray[np.bool_] | None = None,
    water: NDArray[np.bool_] | None = None,
    routes: NDArray[np.bool_] | None = None,
) -> NDArray[np.float64]:
    """
    Heights with the features: water lowered, then roads and routes raised (later ones win).

    Water: WATER_DEPTH_MM below the surface, but not below WATER_FLOOR_MM
    (and never above the surface). Roads: ROAD_HEIGHT_MM above the surface,
    also over water (bridges). Routes: ROUTE_HEIGHT_MM above the surface.
    """
    heights = surface.copy()
    if water is not None:
        floor = np.minimum(surface, WATER_FLOOR_MM)
        heights[water] = np.maximum(surface[water] - WATER_DEPTH_MM, floor[water])
    if roads is not None:
        heights[roads] = surface[roads] + ROAD_HEIGHT_MM
    if routes is not None:
        heights[routes] = surface[routes] + ROUTE_HEIGHT_MM
    return heights


# --- rasterising ---


def line_pixels(width_mm: float, cell_mm: float) -> int:
    """Line width in whole raster pixels: at least width_mm and at least one pixel (Agg rounds non-antialiased widths)."""
    return max(1, int(np.ceil(width_mm / cell_mm - 1e-9)))


def _rasterize(model: ModelGrid, collection: Collection) -> NDArray[np.bool_]:
    """
    (ny, nx) mask of the pixels a collection covers; row 0 is south.

    The canvas has one pixel per vertex, centred on it: it spans the crop
    limits plus half a cell on each side.
    """
    fig = Figure(figsize=(model.nx / _RASTER_DPI, model.ny / _RASTER_DPI), dpi=_RASTER_DPI, facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_axis_off()
    half_x = (model.xlim[1] - model.xlim[0]) / (model.nx - 1) / 2
    half_y = (model.ylim[1] - model.ylim[0]) / (model.ny - 1) / 2
    ax.set_xlim(model.xlim[0] - half_x, model.xlim[1] + half_x)
    ax.set_ylim(model.ylim[0] - half_y, model.ylim[1] + half_y)
    ax.add_collection(collection, autolim=False)
    buf = io.BytesIO()
    fig.savefig(buf, format="raw", dpi=_RASTER_DPI)
    raw = buf.getbuffer()
    if len(raw) != model.nx * model.ny * 4:
        raise RuntimeError(f"raster is {len(raw)} bytes, expected {model.nx}x{model.ny} RGBA")
    # Raster rows run north to south.
    rgba = np.frombuffer(raw, dtype=np.uint8).reshape(model.ny, model.nx, 4)
    mask: NDArray[np.bool_] = rgba[::-1, :, 0] < 128
    return mask


def line_mask(model: ModelGrid, paths: Sequence[MplPath], widths_mm: Sequence[float]) -> NDArray[np.bool_]:
    """(ny, nx) mask of polylines (map coordinates) stroked at the given widths in mm (see line_pixels); round caps and joins."""
    if not paths:
        return np.zeros((model.ny, model.nx), dtype=bool)
    points = [line_pixels(w, model.cell_mm) * 72 / _RASTER_DPI for w in widths_mm]
    collection = PathCollection(
        list(paths), facecolors="none", edgecolors="black", linewidths=points, antialiaseds=False,
        capstyle="round", joinstyle="round",
    )
    return _rasterize(model, collection)


def polygon_mask(model: ModelGrid, paths: Sequence[MplPath]) -> NDArray[np.bool_]:
    """(ny, nx) mask of filled polygon paths (map coordinates; holes as in the prepared bundle)."""
    if not paths:
        return np.zeros((model.ny, model.nx), dtype=bool)
    collection = PathCollection(list(paths), facecolors="black", edgecolors="none", antialiaseds=False)
    return _rasterize(model, collection)


# --- mesh and STL ---


def _perimeter(nx: int, ny: int) -> NDArray[np.intp]:
    """Indices of the border vertices of an (ny, nx) grid, counter-clockwise seen from above (x east, y north), from (0, 0)."""
    idx = np.arange(nx * ny).reshape(ny, nx)
    ring: NDArray[np.intp] = np.concatenate([idx[0, :-1], idx[:-1, -1], idx[-1, :0:-1], idx[:0:-1, 0]])
    return ring


def mesh(heights: NDArray[np.floating], width_mm: float, depth_mm: float) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
    """
    Watertight solid of a height field (ny, nx), heights in mm > 0.

    Returns (vertices (V, 3) in mm, faces (T, 3) vertex indices). Vertex
    (j, i) of the top is at (i * dx, j * dy, heights[j, i]); x spans
    0..width_mm, y 0..depth_mm, the bottom is the plane z = 0. Each face is
    counter-clockwise seen from outside (right-hand rule: outward normal), and
    every edge is shared by exactly two faces in opposite directions.
    Faces: 2 per cell (top), 2 per border edge (walls), 1 per border edge
    (bottom fan from its centre, so no face is degenerate).
    """
    ny, nx = heights.shape
    gx, gy = np.meshgrid(np.linspace(0.0, width_mm, nx), np.linspace(0.0, depth_mm, ny))
    top = np.column_stack([gx.ravel(), gy.ravel(), np.asarray(heights, dtype=np.float64).ravel()])
    ring = _perimeter(nx, ny)
    bottom = top[ring].copy()
    bottom[:, 2] = 0.0
    centre = np.array([[width_mm / 2, depth_mm / 2, 0.0]])
    vertices = np.concatenate([top, bottom, centre])

    idx = np.arange(nx * ny).reshape(ny, nx)
    a, b = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel()
    c, d = idx[1:, 1:].ravel(), idx[1:, :-1].ravel()
    top_faces = np.stack([np.column_stack([a, b, c]), np.column_stack([a, c, d])], axis=1).reshape(-1, 3)

    k = np.arange(len(ring))
    k1 = np.roll(k, -1)
    upper_k, upper_k1 = ring[k], ring[k1]
    lower_k, lower_k1 = nx * ny + k, nx * ny + k1
    walls = np.stack(
        [np.column_stack([lower_k, lower_k1, upper_k1]), np.column_stack([lower_k, upper_k1, upper_k])], axis=1
    ).reshape(-1, 3)
    fan = np.column_stack([np.full(len(ring), nx * ny + len(ring)), lower_k1, lower_k])
    faces: NDArray[np.intp] = np.concatenate([top_faces, walls, fan]).astype(np.intp)
    return vertices, faces


def facet_normals(triangles: NDArray[np.floating]) -> NDArray[np.float64]:
    """Unit normals (T, 3) of triangles (T, 3, 3) by the right-hand rule; (0, 0, 0) for a degenerate triangle."""
    t = np.asarray(triangles, dtype=np.float64)
    normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    length = np.linalg.norm(normal, axis=1, keepdims=True)
    result: NDArray[np.float64] = np.divide(normal, length, out=np.zeros_like(normal), where=length > 0)
    return result


def write_stl(path: Path, vertices: NDArray[np.floating], faces: NDArray[np.intp]) -> int:
    """
    Write the binary STL of vertices[faces] atomically (temporary file + os.replace; no file on failure).

    Faces go to the file STL_CHUNK_FACES at a time, so peak memory does not grow with the triangle count.
    Returns the file size in bytes.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with tmp.open("wb") as out:
            out.write(STL_HEADER)
            out.write(len(faces).to_bytes(4, "little"))
            for start in range(0, len(faces), STL_CHUNK_FACES):
                triangles = vertices[faces[start : start + STL_CHUNK_FACES]]
                records = np.zeros(len(triangles), dtype=STL_DTYPE)
                records["normal"] = facet_normals(triangles)
                records["vertices"] = triangles
                out.write(records)
            size = out.tell()
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return size


def read_stl(path: Path) -> tuple[bytes, NDArray[np.void]]:
    """(header, facet records with STL_DTYPE) of a binary STL; for checks and tests."""
    data = path.read_bytes()
    count = int(np.frombuffer(data, dtype="<u4", count=1, offset=80)[0])
    if len(data) != 84 + count * STL_DTYPE.itemsize:
        raise ValueError(f"{path}: {len(data)} bytes, expected {84 + count * STL_DTYPE.itemsize} for {count} facets")
    return data[:80], np.frombuffer(data, dtype=STL_DTYPE, count=count, offset=84)


# --- whole model ---


@dataclass(slots=True, frozen=True)
class ModelResult:
    """Summary of a written model."""

    width_mm: float
    depth_mm: float
    height_mm: float
    triangles: int
    file_bytes: int


def build_model(
    path: Path,
    model: ModelGrid,
    elevation: NDArray[np.floating],
    roads: Sequence[tuple[str, MplPath]],
    water: Sequence[MplPath],
    routes: Sequence[NDArray[np.float64]],
    base_mm: float,
    z_exaggeration: float,
) -> ModelResult:
    """
    Build the model and write it as a binary STL.

    elevation: (ny, nx) metres at the model vertices (resample_terrain).
    roads: (road class, path) pairs in map coordinates, width by ROAD_WIDTHS_MM.
    water: filled polygon paths in map coordinates.
    routes: (N, 2) polylines in map coordinates.
    """
    surface = terrain_heights(elevation, model.mm_per_m, base_mm, z_exaggeration)
    road_mask = line_mask(model, [p for _, p in roads], [ROAD_WIDTHS_MM[c] for c, _ in roads]) if roads else None
    water_mask = polygon_mask(model, water) if water else None
    route_mask = line_mask(model, [MplPath(r) for r in routes], [ROUTE_WIDTH_MM] * len(routes)) if routes else None
    heights = feature_heights(surface, road_mask, water_mask, route_mask)
    vertices, faces = mesh(heights, model.width_mm, model.depth_mm)
    size = write_stl(path, vertices, faces)
    return ModelResult(model.width_mm, model.depth_mm, float(heights.max()), len(faces), size)
