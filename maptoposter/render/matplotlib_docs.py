"""
Import matplotlib's figure and Agg modules without their generated property docs.

matplotlib builds the "Properties" text of each Artist class (matplotlib.artist.kwdoc)
while its modules are imported, for the docstrings only. That is about 20% of the
import time (45 ms of 220 ms on an Apple M2) in each run that draws with
matplotlib. This module makes that text empty for the time of the import. The
drawing code does not read docstrings. kwdoc itself is put back after the import.

Import this module before any other matplotlib module. If matplotlib.figure is
already imported or matplotlib has no kwdoc, it changes nothing.
"""

import importlib
import sys

import matplotlib.artist


def _import_without_docs() -> None:
    kwdoc = getattr(matplotlib.artist, "kwdoc", None)
    if kwdoc is None or "matplotlib.figure" in sys.modules:
        return
    # setattr: mypy does not permit an assignment to a function of a module.
    setattr(matplotlib.artist, "kwdoc", lambda _artist: "")  # noqa: B010 - see above
    try:
        importlib.import_module("matplotlib.figure")
        importlib.import_module("matplotlib.backends.backend_agg")
    finally:
        setattr(matplotlib.artist, "kwdoc", kwdoc)  # noqa: B010 - see above


_import_without_docs()
