"""Shared pytest setup for maptoposter unit tests.

maptoposter.config reads CACHE_DIR at import time and resolves themes/fonts/layers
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

# Must happen before maptoposter is imported by any test module.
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


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "real_version_gate: keep street_network's verified version series as shipped")


@pytest.fixture(autouse=True)
def _open_version_gate(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Let the street builder and fetch.overpass run on the installed osmnx/networkx, whatever their series.

    fetch.overpass reads fetch.street_network.VERIFIED_SERIES["osmnx"] too, so
    opening that series opens both gates. Tests of the builder and fallback
    paths then still run on a new minor release. Only
    tests marked real_version_gate see the shipped series:
    test_installed_versions_are_in_the_verified_series is the one test that
    must fail on a new minor (widen the series once the parity tests pass).
    """
    if request.node.get_closest_marker("real_version_gate") is None:
        import importlib.metadata

        from maptoposter.fetch import street_network

        for package in list(street_network.VERIFIED_SERIES):
            series = street_network._series(importlib.metadata.version(package))
            if series is not None:
                monkeypatch.setitem(street_network.VERIFIED_SERIES, package, series)
    yield


@pytest.fixture(autouse=True)
def _fresh_capture_templates(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """
    No capture template or x-template read, tried or derived by another test in this process
    (render.capture_template and render.cross_template keep them per process).
    """
    from maptoposter.render import capture_template, cross_template

    monkeypatch.setattr(capture_template, "_TEMPLATES", {})
    monkeypatch.setattr(capture_template, "_ATTEMPTED", set())
    monkeypatch.setattr(cross_template, "_XTEMPLATES", {})
    monkeypatch.setattr(cross_template, "_ATTEMPTED", set())
    monkeypatch.setattr(cross_template, "_FIRST_DERIVED", {})
    yield


@pytest.fixture(autouse=True)
def _stdout_logging() -> Iterator[None]:
    """Route the program's log records to stdout, as maptoposter.cli.main does.

    The library never configures logging on import, so tests that assert on
    printed messages (capsys) configure it here, like the CLI entry point.
    """
    import logging

    from maptoposter import cache as pickle_cache
    from maptoposter import cli
    from maptoposter import fonts as font_management
    from maptoposter.fetch import overpass as overpass_fallback
    from maptoposter.fetch import postpass
    from maptoposter.log import configure_logging

    configure_logging()
    yield
    loggers = (
        cli.logger, font_management.logger, overpass_fallback.logger, postpass.logger,
        logging.getLogger("maptoposter.terrain"), pickle_cache.logger, logging.getLogger("maptoposter.themes"),
        logging.getLogger("maptoposter.layers"), logging.getLogger("maptoposter.geocode"),
        logging.getLogger("maptoposter.fetch.osm"), logging.getLogger("maptoposter.fetch.ocean"),
        logging.getLogger("maptoposter.prepare"), logging.getLogger("maptoposter.render.roads"),
        logging.getLogger("maptoposter.render.routes"), logging.getLogger("maptoposter.render.poster"),
        logging.getLogger("maptoposter.render.native_poster"), logging.getLogger("maptoposter.render.capture_template"),
        logging.getLogger("maptoposter.render.cross_template"),
    )
    for log in loggers:
        for handler in list(log.handlers):
            log.removeHandler(handler)
        log.setLevel(logging.NOTSET)
