"""
Program logging: bare log messages to stdout.

Importing this module configures nothing. An entry point calls
configure_logging (maptoposter.cli.main, a test fixture); a process pool gets
_init_worker_logging as its initializer, by reference, because spawned
workers do not inherit the logging configuration.
"""

import logging
import sys
from typing import override

_LOG_HANDLER_NAME = "maptoposter-stdout"

# The program loggers, by name: getting terrain's or a fetch module's logger
# through the module would import it (terrain is --topo only).
_PROGRAM_LOGGERS: tuple[str, ...] = (
    "maptoposter.cli",
    "maptoposter.fonts",
    "maptoposter.fetch.overpass",
    "maptoposter.fetch.postpass",
    "maptoposter.terrain",
    "maptoposter.cache",
    "maptoposter.bundle",
    "maptoposter.themes",
    "maptoposter.layers",
    "maptoposter.geocode",
    "maptoposter.fetch.osm",
    "maptoposter.fetch.ocean",
    "maptoposter.prepare",
    "maptoposter.render.capture_cache",
    "maptoposter.render.capture_template",
    "maptoposter.render.cross_template",
    "maptoposter.render.native_poster",
    "maptoposter.render.poster",
    "maptoposter.render.roads",
    "maptoposter.render.routes",
)


class _StdoutHandler(logging.Handler):
    """
    Log handler that writes the bare message to the *current* sys.stdout.

    sys.stdout is looked up on every emit (not captured at construction), so it
    keeps working when a caller (pytest capsys, contextlib.redirect_stdout)
    swaps sys.stdout after logging was configured.
    """

    @override
    def emit(self, record: logging.LogRecord) -> None:
        try:
            sys.stdout.write(self.format(record) + "\n")
            sys.stdout.flush()
        except Exception:  # noqa: BLE001 - logging.Handler.emit convention
            self.handleError(record)


def configure_logging(verbose: bool = False) -> None:
    """
    Send this program's log records (the loggers in _PROGRAM_LOGGERS) to stdout.

    Call only from an entry point (maptoposter.cli.main, a worker-process
    initializer, a test fixture); importing a program module never configures logging.
    Attaches one "%(message)s" handler to the program loggers only, never to
    the root logger, so third-party libraries (matplotlib, urllib3, osmnx) stay
    quiet even with verbose=True. Idempotent: replaces a previous handler.

    Args:
        verbose: DEBUG level when True, INFO otherwise.
    """
    for name in _PROGRAM_LOGGERS:
        log = logging.getLogger(name)
        # Match by name, not isinstance: a handler class from an earlier
        # import of this module (importlib.reload) is another class.
        for old in [h for h in log.handlers if h.get_name() == _LOG_HANDLER_NAME]:
            log.removeHandler(old)
        handler = _StdoutHandler()
        handler.set_name(_LOG_HANDLER_NAME)
        handler.setFormatter(logging.Formatter("%(message)s"))
        log.addHandler(handler)
        log.setLevel(logging.DEBUG if verbose else logging.INFO)


def _init_worker_logging(verbose: bool) -> None:
    """ProcessPoolExecutor initializer: spawned workers do not inherit logging config."""
    configure_logging(verbose)
