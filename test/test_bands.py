"""render.bands: row bands of a blend, in order or on the shared thread pool."""

import multiprocessing
import subprocess
import sys
import threading
from concurrent.futures import ProcessPoolExecutor

import pytest

from maptoposter.render import bands


def _band_threads(rows: int, band_rows: int) -> list[tuple[int, int, str]]:
    """(start, stop, thread name) of each band of map_row_bands on a large canvas, in band order."""
    done: list[tuple[int, int, str]] = []
    lock = threading.Lock()

    def band(rows_slice: slice) -> None:
        with lock:
            done.append((rows_slice.start, rows_slice.stop, threading.current_thread().name))

    bands.map_row_bands(band, rows, band_rows, bands.BANDS_PARALLEL_MIN_PIXELS)
    return sorted(done)


def test_bands_cover_the_rows_on_the_thread_pool() -> None:
    done = _band_threads(10, 3)
    assert [(start, stop) for start, stop, _ in done] == [(0, 3), (3, 6), (6, 9), (9, 12)]
    assert all(name.startswith("maptoposter-bands") for _, _, name in done)


def test_small_canvas_runs_bands_in_order() -> None:
    done: list[tuple[int, str]] = []
    bands.map_row_bands(lambda s: done.append((s.start, threading.current_thread().name)), 10, 3, bands.BANDS_PARALLEL_MIN_PIXELS - 1)
    assert done == [(0, "MainThread"), (3, "MainThread"), (6, "MainThread"), (9, "MainThread")]


def test_one_band_runs_in_order() -> None:
    assert _band_threads(3, 3) == [(0, 3, "MainThread")]


def test_child_process_runs_bands_in_order(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(multiprocessing, "parent_process", lambda: object())
    assert {name for _, _, name in _band_threads(10, 3)} == {"MainThread"}


def test_process_pool_worker_runs_bands_in_order() -> None:
    """A real --all-themes style worker (spawned process) does not use the thread pool."""
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
        done = pool.submit(_band_threads, 10, 3).result()
    assert {name for _, _, name in done} == {"MainThread"}


def test_band_exception_is_raised_after_all_bands() -> None:
    done: list[int] = []
    lock = threading.Lock()

    def band(rows_slice: slice) -> None:
        if rows_slice.start == 3:
            raise ValueError("band 3")
        with lock:
            done.append(rows_slice.start)

    with pytest.raises(ValueError, match="band 3"):
        bands.map_row_bands(band, 12, 3, bands.BANDS_PARALLEL_MIN_PIXELS)
    assert sorted(done) == [0, 6, 9]


def test_thread_count_does_not_import_multiprocessing() -> None:
    """A process with no multiprocessing import is no child: thread_count does not import it to tell."""
    code = "import sys; from maptoposter.render import bands; assert bands.thread_count() >= 1; print('multiprocessing' in sys.modules)"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=60)
    assert result.stdout.strip() == "False"
