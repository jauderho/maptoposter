"""
--all-themes: one poster per theme, rendered in parallel (render_all_themes).

The posters that the native renderer draws (render.native_poster: PNG, an
opaque background, the extension installed) are rendered in this process:
the main thread builds and captures each figure (matplotlib, which holds the
GIL), and a thread pool runs the native renders (the extension releases the
GIL), so the captures of the next themes overlap the renders. The figure
build and capture take about 15 ms per Boston poster, the render about
210 ms on one thread, so the renders set the pace.

The other posters (SVG, PDF, a non-opaque background, no extension,
MAPTOPOSTER_NATIVE_RENDER=0) are rendered by _render_worker in a process
pool, as matplotlib draws them on one core. The process pool gets
maptoposter.log._init_worker_logging as its initializer. The "spawn" start
method (macOS, Windows) pickles the worker by reference, so it stays a
module-level function of this importable module.

When the capture of every poster is cached (render.capture_cache),
render_cached_themes renders them on the same thread pool, with no capture
and no matplotlib import: the matplotlib modules here are lazy imports.

The native posters of a run differ in colors only, so both compute the
map (paths, strokes, Agg coverage) once, from the first poster, on all CPUs
(capture_cache.shared_render_function), and each render blends its own
colors. Measured on an Apple M2, Tokyo (-d 18000 -W 12 -H 16), one thread:
about 380 ms per poster without it, 165 ms with it, after about 80 ms for
the shared map.
"""

import dataclasses
from collections.abc import Callable, Generator, Iterator, Sequence
from concurrent.futures import (
    FIRST_COMPLETED,
    Executor,
    Future,
    ThreadPoolExecutor,
    wait,
)
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

# Not for render_cached_themes or a single poster: the process pool
# (multiprocessing). render_all_themes uses it on the calling thread only.
lazy from concurrent.futures import ProcessPoolExecutor

from maptoposter.log import _init_worker_logging
from maptoposter.options import RenderOptions
from maptoposter.render import bands
from maptoposter.render.capture_cache import (
    CapturedPoster,
    NativeJob,
    RenderPosterPng,
    cached_job,
    shared_render_function,
    shared_render_function_later,
)
from maptoposter.themes import Theme

# matplotlib: not for render_cached_themes. render.poster sets the Agg
# backend (a spawned worker of python -m maptoposter does not import the cli).
lazy from maptoposter.bundle import load_prepared
lazy from maptoposter.render import native_poster
lazy from maptoposter.render.poster import render_poster

if TYPE_CHECKING:
    # Only used for type hints.
    from maptoposter.prepare import PreparedData

# Render and PNG threads of each native render of --all-themes, and one
# render per NATIVE_THREADS_PER_POSTER CPUs at a time. With the shared map,
# the PNG encode is most of a render. Measured on an Apple M2 (8 CPUs, 4 of
# them efficiency cores), Tokyo -d 18000, warm capture cache, 7 rounds:
# 8 renders of 1 thread and 1 PNG thread take 0.80 s wall and 1042 MiB peak
# RSS, 8 of 1 and 4 PNG threads 0.73 s and 1068 MiB, 4 of 2 and 4 PNG
# threads 0.70 s and 708 MiB. The pixels do not depend on it. The native
# renderer now renders and compresses a poster chunk by chunk on one pool of
# the larger of the two counts (4 threads), with no full RGBA canvas: the
# same Tokyo run peaks at about 300 MiB RSS.
NATIVE_THREADS_PER_POSTER = 2
NATIVE_PNG_THREADS_PER_POSTER = 4


def _render_workers(cpus: int) -> int:
    """Native renders at the same time on cpus CPUs: one per NATIVE_THREADS_PER_POSTER CPUs, at least one."""
    return max(1, cpus // NATIVE_THREADS_PER_POSTER)


# Captures waiting for a render thread at most: the main thread stops
# capturing while this many wait, so at most (threads + this) captured
# figures are held in memory.
QUEUED_CAPTURES = 2


# Per-process memo of the prepared bundle, keyed by prepared_key. A
# ProcessPoolExecutor reuses each worker process across multiple submitted
# tasks, so without this a worker handling several themes would map and
# rebuild the prepared bundle (Path objects, line views) on every theme.
_PREPARED_CACHE_MEMO: dict[str, PreparedData] = {}


def _prepared(prepared_key: str) -> PreparedData:
    """The prepared bundle of prepared_key, loaded from its cache file once per process."""
    prepared = _PREPARED_CACHE_MEMO.get(prepared_key)
    if prepared is None:
        prepared = load_prepared(prepared_key)
        if prepared is None:
            raise RuntimeError(f"Prepared render cache '{prepared_key}' not found in worker process")
        _PREPARED_CACHE_MEMO[prepared_key] = prepared
    return prepared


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
    render_poster(_prepared(prepared_key), theme, output_file, options)
    return output_file


@dataclass(frozen=True, slots=True)
class ThemeJob:
    """One poster of --all-themes: the loaded theme and its output file."""

    theme: Theme
    output_file: str


@contextmanager
def _shut_down_after[E: Executor](executor: E) -> Generator[E]:
    """The executor, shut down on exit: waits for its work, or cancels the queued work first on an error."""
    try:
        yield executor
    except BaseException:
        executor.shutdown(wait=True, cancel_futures=True)
        raise
    executor.shutdown(wait=True)


def _completed(pending: dict[Future[str], NativeJob | None], block: bool) -> Iterator[str]:
    """
    The output files of the done futures of pending (removed from it); with block, waits for at least one.

    A process-pool error is raised again here. A native render error is not:
    NativeJob.finish logs it and draws that poster with matplotlib.
    """
    done, _ = wait(pending, timeout=None if block else 0, return_when=FIRST_COMPLETED)
    for future in done:
        native_job = pending.pop(future)
        if native_job is None:
            yield future.result()
            continue
        error = future.exception()
        if error is not None and not isinstance(error, Exception):
            raise error
        native_job.finish(error)
        yield native_job.output_file


def render_all_themes(prepared_key: str, jobs: Sequence[ThemeJob], options: RenderOptions, verbose: bool) -> Generator[str]:
    """
    Render the posters of jobs from the cached prepared bundle of prepared_key; yields each output file when it is saved.

    See the module docstring: native posters on a thread pool of this process
    (at most QUEUED_CAPTURES captures waiting), the others in a process pool,
    both at the same time. On an error (or when the caller stops the
    iteration), the queued work is cancelled and the running work is waited
    for before the error is raised again.
    """
    prepared = _prepared(prepared_key)
    native = [native_poster.ineligible_reason(prepared, job.theme, options) is None for job in jobs]
    native_jobs = [job for job, eligible in zip(jobs, native, strict=True) if eligible]
    pool_jobs = [job for job, eligible in zip(jobs, native, strict=True) if not eligible]
    cpus = bands.thread_count()
    workers = _render_workers(cpus)
    # Each future maps to its NativeJob, or None for a process-pool worker.
    pending: dict[Future[str], NativeJob | None] = {}
    shared: RenderPosterPng | None = None
    with ExitStack() as executors:
        if pool_jobs:
            processes = executors.enter_context(_shut_down_after(ProcessPoolExecutor(
                max_workers=min(len(pool_jobs), cpus), initializer=_init_worker_logging, initargs=(verbose,)
            )))
            for job in pool_jobs:
                pending[processes.submit(_render_worker, job.theme, prepared_key, job.output_file, options)] = None
        if native_jobs:
            renders = executors.enter_context(_shut_down_after(
                ThreadPoolExecutor(max_workers=workers, thread_name_prefix="maptoposter-render")
            ))
            for job in native_jobs:
                yield from _completed(pending, block=False)
                while sum(native_job is not None for native_job in pending.values()) >= workers + QUEUED_CAPTURES:
                    yield from _completed(pending, block=True)
                native_job = render_poster(prepared, job.theme, job.output_file, options, defer_native=True)
                if native_job is None:
                    # Drawn and saved by matplotlib here (a drawing the native renderer does not draw).
                    yield job.output_file
                    continue
                if len(native_jobs) > 1:
                    # The map of the first native poster, computed once for all of them, on a
                    # thread of its own: this thread makes the capture template meanwhile.
                    render = native_job.native_render
                    if shared is None:
                        shared = shared_render_function_later(
                            render.render_png, render.bundle_path, render.poster.layout_json, cpus
                        )
                    native_job.native_render = dataclasses.replace(render, render_png=shared)
                pending[renders.submit(native_job.render, NATIVE_THREADS_PER_POSTER, NATIVE_PNG_THREADS_PER_POSTER)] = native_job
                if native_job.after_capture is not None:
                    native_job.after_capture()
        while pending:
            yield from _completed(pending, block=True)


def render_cached_themes(
    render_png: RenderPosterPng, bundle_path: str, jobs: Sequence[ThemeJob], posters: Sequence[CapturedPoster],
    options: RenderOptions, fallback: Callable[[ThemeJob], None], *, map_shared: bool = False,
) -> Generator[str]:
    """
    Render the posters of jobs from their cached captures (posters, in job order); yields each output file when it is saved.

    The renders run on the render threads, as the native posters of
    render_all_themes, with no capture and no matplotlib import. A failed
    render logs the warning and calls fallback(job) on this thread to draw
    that poster (NativeJob.finish). map_shared: render_png already computes
    the shared map (the caller started shared_render_function_later); else
    it is computed here, before the first render.
    """
    cpus = bands.thread_count()
    if len(posters) > 1 and not map_shared:
        render_png = shared_render_function(render_png, bundle_path, posters[0].layout_json, cpus)
    with _shut_down_after(
        ThreadPoolExecutor(max_workers=_render_workers(cpus), thread_name_prefix="maptoposter-render")
    ) as renders:
        pending: dict[Future[str], NativeJob | None] = {}
        for job, poster in zip(jobs, posters, strict=True):
            native_job = cached_job(
                render_png, bundle_path, job.theme, job.output_file, options, poster, partial(fallback, job)
            )
            pending[renders.submit(native_job.render, NATIVE_THREADS_PER_POSTER, NATIVE_PNG_THREADS_PER_POSTER)] = native_job
            yield from _completed(pending, block=False)
        while pending:
            yield from _completed(pending, block=True)
