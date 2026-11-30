"""Synthetic Terrarium tiles for offline --topo tests (no network)."""

import io
from collections.abc import Callable
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from maptoposter import terrain

type ElevationFn = Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]]
"""Elevation in metres of world pixel coordinates (px, py) at the tile's zoom."""


def tile_png(tile: terrain.Tile, elevation: ElevationFn) -> bytes:
    """PNG bytes of one Terrarium tile: elevation() sampled at each pixel centre."""
    _z, x, y = tile
    offsets = np.arange(terrain.TILE_SIZE, dtype=np.float64) + 0.5
    px: NDArray[np.float64] = np.tile(x * terrain.TILE_SIZE + offsets, (terrain.TILE_SIZE, 1))
    py: NDArray[np.float64] = np.tile((y * terrain.TILE_SIZE + offsets)[:, None], (1, terrain.TILE_SIZE))
    rgb = terrain.encode_terrarium(elevation(px, py))
    buffer = io.BytesIO()
    Image.fromarray(rgb, "RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def seed_tiles(cache_dir: Path, tiles: list[terrain.Tile], elevation: ElevationFn) -> None:
    """Write synthetic tiles into a terrain cache directory."""
    for tile in tiles:
        path = terrain.tile_path(cache_dir, tile)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(tile_png(tile, elevation))


def world_pixel(lon: float, lat: float, zoom: int) -> tuple[float, float]:
    """World pixel coordinates (px, py) of a point at a zoom."""
    tx, ty = terrain.lonlat_to_tile(lon, lat, zoom)
    return tx * terrain.TILE_SIZE, ty * terrain.TILE_SIZE


def cone(center_px: float, center_py: float, height: float, radius_px: float) -> ElevationFn:
    """A cone of `height` metres above a -20 m sea floor, around a world pixel."""

    def fn(px: NDArray[np.float64], py: NDArray[np.float64]) -> NDArray[np.float64]:
        r = np.hypot(px - center_px, py - center_py)
        result: NDArray[np.float64] = np.maximum(height * (1 - r / radius_px), -20.0)
        return result

    return fn
