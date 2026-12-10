"""
Row bands of an Agg buffer blend (render.terrain, render.fades), run in order
or on a shared thread pool.

numpy releases the GIL in the per-band array work, so on a large buffer the
bands of one blend run in parallel. Each band writes only its own rows, so the
pixels are the same in both modes.
"""

import os
import sys
from collections.abc import Callable
lazy from concurrent.futures import ThreadPoolExecutor, wait

# Canvases of fewer pixels blend in order. Measured on an Apple M2 (8 threads):
# threads add more CPU time than they save in wall time, for example on the
# default 12x16 in, 300 dpi canvas (17.3 Mpx) the hillshade blend takes 66 ms
# in order, 31 ms wall and 124 ms CPU on threads. At 600 dpi (69 Mpx) the
# hillshade goes from 262 ms to 114 ms wall and the fades from 92 ms to 33 ms.
BANDS_PARALLEL_MIN_PIXELS = 24_000_000
# Threads of the pool at most.
BANDS_MAX_THREADS = 8

_executor: ThreadPoolExecutor | None = None


def _in_child_process() -> bool:
    """
    Whether this process is a multiprocessing child (an --all-themes process-pool worker).

    A child imports multiprocessing to start. So with no multiprocessing
    import this is no child, and multiprocessing (about 1 ms to import) is
    not imported to tell it.
    """
    multiprocessing = sys.modules.get("multiprocessing")
    return multiprocessing is not None and multiprocessing.parent_process() is not None


def thread_count() -> int:
    """
    Threads for parallel work in this process: the CPUs, at most BANDS_MAX_THREADS.

    1 in a child process (an --all-themes process-pool worker): the process
    pool already uses every core.
    """
    if _in_child_process():
        return 1
    return min(os.process_cpu_count() or 1, BANDS_MAX_THREADS)


def _thread_pool() -> ThreadPoolExecutor:
    """The shared thread pool, created on first use."""
    global _executor
    if _executor is None:
        workers = thread_count()
        _executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="maptoposter-bands")
    return _executor


def map_row_bands(band: Callable[[slice], None], rows: int, band_rows: int, canvas_pixels: int) -> None:
    """
    Call band(slice) for each run of band_rows rows in 0..rows (the last run can be shorter).

    The bands run on the shared thread pool when the canvas (the full Agg
    buffer) has at least BANDS_PARALLEL_MIN_PIXELS pixels, else in order.
    Also in order in a child process (an --all-themes process-pool worker):
    the process pool already uses every core. All bands are complete before
    the first exception of a band is raised again here.
    """
    bands = [slice(start, start + band_rows) for start in range(0, rows, band_rows)]
    if canvas_pixels < BANDS_PARALLEL_MIN_PIXELS or len(bands) < 2 or _in_child_process():
        for rows_slice in bands:
            band(rows_slice)
        return
    futures = [_thread_pool().submit(band, rows_slice) for rows_slice in bands]
    wait(futures)
    for future in futures:
        future.result()
