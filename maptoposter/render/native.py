"""
The optional native extension (maptoposter_native, native/ in the repository).

render.png, render.terrain and render.fades use its kernels when it is
installed, else their pure Python code. Each of them looks up its kernel once
(functools.cache) through native_module.
"""

import os
from types import ModuleType

lazy import importlib

# Set to "0" to use the Python code when the native extension is installed.
NATIVE_ENV = "MAPTOPOSTER_NATIVE"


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
