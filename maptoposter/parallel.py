"""
--all-themes worker: renders one theme in a process-pool worker.

maptoposter.cli submits _render_worker to a ProcessPoolExecutor, with
maptoposter.log._init_worker_logging as the initializer. The "spawn" start
method (macOS, Windows) pickles the worker by reference, so it stays a
module-level function of this importable module.
"""

import matplotlib

from maptoposter.bundle import load_prepared
from maptoposter.options import RenderOptions
from maptoposter.prepare import PreparedData
from maptoposter.render.poster import render_poster
from maptoposter.themes import Theme

# As in maptoposter.cli: a spawned worker of python -m maptoposter does not
# import the cli module, so set the backend here too.
matplotlib.use("Agg")


# Per-worker-process memo of the prepared bundle, keyed by prepared_key. A
# ProcessPoolExecutor reuses each worker process across multiple submitted
# tasks, so without this a worker handling several themes would map and
# rebuild the prepared bundle (Path objects, line views) on every theme.
_PREPARED_CACHE_MEMO: dict[str, PreparedData] = {}


def _render_worker(theme: Theme, prepared_key: str, output_file: str, options: RenderOptions) -> str:
    """
    Module-level worker for ProcessPoolExecutor (--all-themes).

    Must be a top-level function (not a closure) so it can be pickled by reference
    under macOS's "spawn" start method. It loads the prepared bundle from the cache
    file itself rather than having it pickled into every submit() call, and memoizes
    it in-process so a reused worker only loads it once across all the themes
    it ends up rendering. The bundle file is memory-mapped, so the workers
    share its pages.

    `theme` is the already-loaded theme dict (not a name): the parent process loads
    every theme JSON once up front, so workers skip that file I/O and the
    "✓ Loaded theme: ..." print entirely. `options` (RenderOptions) holds the
    already-parsed layers.json, passed through instead of re-read per worker.
    `options.terrain_grid` (--topo) is small (about 1 MB) and pickled into each task.
    """
    prepared = _PREPARED_CACHE_MEMO.get(prepared_key)
    if prepared is None:
        prepared = load_prepared(prepared_key)
        if prepared is None:
            raise RuntimeError(f"Prepared render cache '{prepared_key}' not found in worker process")
        _PREPARED_CACHE_MEMO[prepared_key] = prepared

    render_poster(prepared, theme, output_file, options)
    return output_file
