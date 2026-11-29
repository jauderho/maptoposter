"""Shared pytest setup for create_map_poster unit tests.

create_map_poster reads CACHE_DIR at import time and resolves themes/fonts/layers
relative to the CWD, so both are fixed here before the module is imported.
"""

import atexit
import os
import shutil
import socket
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import NoReturn

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

# Must happen before create_map_poster is imported by any test module.
_CACHE_TMP = tempfile.mkdtemp(prefix="maptoposter-test-cache-")
os.environ["CACHE_DIR"] = _CACHE_TMP
atexit.register(shutil.rmtree, _CACHE_TMP, ignore_errors=True)
os.chdir(REPO_ROOT)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@pytest.fixture(autouse=True)
def _repo_cwd(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Run every test with CWD = repo root."""
    monkeypatch.chdir(REPO_ROOT)
    yield


def _refuse_network(*_args: object, **_kwargs: object) -> NoReturn:
    raise OSError("network access is disabled in tests")


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Safety net: no test may reach the network or osmnx's response cache in ./cache.

    A test that forgets to fake a download fails at once instead of querying
    Overpass. Tests that need their own socket patch still apply it on top.
    """
    import osmnx as ox

    monkeypatch.setattr(socket, "getaddrinfo", _refuse_network)
    monkeypatch.setattr(socket, "create_connection", _refuse_network)
    monkeypatch.setattr(ox.settings, "cache_folder", str(tmp_path_factory.mktemp("osmnx-cache")))
    yield


@pytest.fixture(autouse=True)
def _stdout_logging() -> Iterator[None]:
    """Route the program's log records to stdout, as the __main__ block does.

    The library never configures logging on import, so tests that assert on
    printed messages (capsys) configure it here, like the CLI entry point.
    """
    import logging

    import create_map_poster
    import font_management
    import overpass_fallback

    create_map_poster.configure_logging()
    yield
    # "__main__" is the logger of the script re-run through runpy in CLI tests.
    for log in (create_map_poster.logger, font_management.logger, overpass_fallback.logger, logging.getLogger("__main__")):
        for handler in list(log.handlers):
            log.removeHandler(handler)
        log.setLevel(logging.NOTSET)
