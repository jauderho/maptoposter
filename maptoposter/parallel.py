"""
--all-themes worker: renders one theme in a process-pool worker.

maptoposter.cli submits _render_worker to a ProcessPoolExecutor, with
maptoposter.log._init_worker_logging as the initializer. The "spawn" start
method (macOS, Windows) pickles the worker by reference, so it stays a
module-level function of this importable module.
"""

from typing import TYPE_CHECKING, cast

import matplotlib
import numpy as np
from numpy.typing import NDArray

from maptoposter.cache import cache_get
from maptoposter.layers import LayersConfig
from maptoposter.prepare import PreparedData
from maptoposter.render.poster import render_poster
from maptoposter.render.roads import RoadRender, RoadTwins
from maptoposter.themes import Theme

if TYPE_CHECKING:
    # Only used for type hints.
    from maptoposter.terrain import TerrainGrid

# As in maptoposter.cli: a spawned worker of python -m maptoposter does not
# import the cli module, so set the backend here too.
matplotlib.use("Agg")


# Per-worker-process memo of the prepared bundle, keyed by prepared_key. A
# ProcessPoolExecutor reuses each worker process across multiple submitted
# tasks, so without this a worker handling several themes would re-unpickle
# the ~5.7MB prepared bundle (~0.2s) from disk on every single theme.
_PREPARED_CACHE_MEMO: dict[str, PreparedData] = {}


def _render_worker(
    theme: Theme,
    prepared_key: str,
    point: tuple[float, float],
    dist: float,
    output_file: str,
    output_format: str,
    layers_config: LayersConfig,
    width: float,
    height: float,
    city: str,
    country: str,
    country_label: str | None,
    display_city: str | None,
    display_country: str | None,
    fonts: dict[str, str] | None,
    road_render: RoadRender,
    road_twins: RoadTwins,
    no_text: bool,
    svg_layers: bool = False,
    routes: list[NDArray[np.float64]] | None = None,
    terrain_grid: TerrainGrid | None = None,
    contour_interval: float | None = None,
    dpi: int = 300,
) -> str:
    """
    Module-level worker for ProcessPoolExecutor (--all-themes).

    Must be a top-level function (not a closure) so it can be pickled by reference
    under macOS's "spawn" start method. It loads the prepared bundle from the cache
    file itself rather than having it pickled into every submit() call, and memoizes
    it in-process so a reused worker only unpickles it once across all the themes
    it ends up rendering.

    `theme` is the already-loaded theme dict (not a name): the parent process loads
    every theme JSON once up front, so workers skip that file I/O and the
    "✓ Loaded theme: ..." print entirely. `layers_config` is likewise the already-
    parsed layers.json, passed through instead of re-read per worker.
    `terrain_grid` (--topo) is small (about 1 MB) and pickled into each task.
    """
    prepared = _PREPARED_CACHE_MEMO.get(prepared_key)
    if prepared is None:
        loaded = cache_get(prepared_key)
        if loaded is None:
            raise RuntimeError(f"Prepared render cache '{prepared_key}' not found in worker process")
        prepared = cast(PreparedData, loaded)
        _PREPARED_CACHE_MEMO[prepared_key] = prepared

    render_poster(
        prepared,
        theme,
        point,
        dist,
        output_file,
        output_format,
        layers_config,
        width=width,
        height=height,
        city=city,
        country=country,
        country_label=country_label,
        display_city=display_city,
        display_country=display_country,
        fonts=fonts,
        road_render=road_render,
        road_twins=road_twins,
        no_text=no_text,
        svg_layers=svg_layers,
        routes=routes,
        terrain_grid=terrain_grid,
        contour_interval=contour_interval,
        dpi=dpi,
    )
    return output_file
