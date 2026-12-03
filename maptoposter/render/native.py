"""
The optional native extension (maptoposter_native, native/ in the repository).

render.png (the PNG encoder) and render.native_poster (the poster renderer)
use it when it is installed, else their pure Python code. They look it up
through native_module.

No matplotlib import: the warm run from the capture cache
(render.capture_cache) uses the switches and thread counts here too.
"""

import os
from types import ModuleType
lazy import importlib

from maptoposter.render import bands

# Set to "0" to use the Python code when the native extension is installed.
NATIVE_ENV = "MAPTOPOSTER_NATIVE"
# Set to "0" to draw PNG posters with matplotlib when the native extension is
# installed; the native PNG encoder stays on.
# MAPTOPOSTER_NATIVE=0 turns off all of them.
NATIVE_RENDER_ENV = "MAPTOPOSTER_NATIVE_RENDER"
# Threads of the native render at most (bands.thread_count() is the other
# limit; the pixels do not depend on it). Measured on an Apple M2 (4
# performance and 4 efficiency cores), render and encode of the Boston
# poster (-d 8000, noir): 230 ms wall and 224 ms CPU on 1 thread, 85 ms and
# 260 ms on 4, 67 ms and 323 ms on 8; Tokyo -d 18000: 403/396, 158/456,
# 115/539 ms. More than 4 threads run on the efficiency cores and add CPU time.
RENDER_MAX_THREADS = 4


def native_module() -> ModuleType | None:
    """
    The maptoposter_native module, or None for the pure Python code.

    None if the extension is not installed or MAPTOPOSTER_NATIVE is "0". The
    module is imported on the first call, not at import time.
    """
    if os.environ.get(NATIVE_ENV) == "0":
        return None
    try:
        return importlib.import_module("maptoposter_native")
    except ImportError:
        return None


def render_threads() -> int:
    """Threads of the native render: bands.thread_count(), at most RENDER_MAX_THREADS (1 in --all-themes workers)."""
    return min(bands.thread_count(), RENDER_MAX_THREADS)
