"""Cache compatibility: pickles written by the code before the package move still load.

test/fixtures/cache_pre_refactor/ holds cache entries written by cache_set
(scripts/make_cache_fixture.py) while the modules were still flat top-level
files, so the pickles reference `street_network.StreetNetwork` and the like.
A later refactor moves those modules; cache_get must keep reading these files
(through an unpickler remap) and give the same values. Offline: the expected
values come from the committed Venice Overpass fixture.
"""

import dataclasses
import importlib.util
import shutil
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from maptoposter import cache as pickle_cache
from maptoposter import config
from maptoposter.fetch import street_network

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_DIR = REPO_ROOT / "test" / "fixtures" / "cache_pre_refactor"
GENERATOR = REPO_ROOT / "scripts" / "make_cache_fixture.py"


def _load_generator() -> ModuleType:
    spec = importlib.util.spec_from_file_location("make_cache_fixture", GENERATOR)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def expected() -> dict[str, object]:
    entries: dict[str, object] = _load_generator().build_entries()
    return entries


@pytest.fixture
def fixture_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """A tmp copy of the fixture dir as the cache dir."""
    cache = tmp_path / "cache"
    shutil.copytree(FIXTURE_DIR, cache)
    monkeypatch.setattr(config, "CACHE_DIR", cache)
    return cache


def _assert_equal(got: object, want: object, where: str) -> None:
    """Deep equality for the cached value types (numpy arrays, dicts, dataclasses, lists of arrays, CRS)."""
    assert type(got) is type(want), where
    if isinstance(want, np.ndarray):
        assert isinstance(got, np.ndarray)
        assert got.dtype == want.dtype, where
        assert got.shape == want.shape, where
        if want.dtype.kind == "f":
            # Projected coordinates differ by a few ULPs between platforms (PROJ builds).
            np.testing.assert_allclose(got, want, rtol=1e-9, atol=0, err_msg=where)
        else:
            assert np.array_equal(got, want), where
    elif dataclasses.is_dataclass(want) and not isinstance(want, type):
        for field in dataclasses.fields(want):
            _assert_equal(getattr(got, field.name), getattr(want, field.name), f"{where}.{field.name}")
    elif isinstance(want, dict):
        assert isinstance(got, dict)
        assert got.keys() == want.keys(), where
        for k, v in want.items():
            _assert_equal(got[k], v, f"{where}[{k!r}]")
    elif isinstance(want, (list, tuple)):
        assert isinstance(got, (list, tuple))
        assert len(got) == len(want), where
        for i, (g, w) in enumerate(zip(got, want, strict=True)):
            _assert_equal(g, w, f"{where}[{i}]")
    else:
        assert got == want, where


def test_fixture_has_every_entry(fixture_cache: Path, expected: dict[str, object]) -> None:
    assert sorted(p.name for p in fixture_cache.glob("*.pkl")) == sorted(Path(pickle_cache._cache_path(k)).name for k in expected)


def test_every_entry_loads_and_matches(fixture_cache: Path, expected: dict[str, object]) -> None:
    for key, want in expected.items():
        got = pickle_cache.cache_get(key)
        assert got is not None, key
        _assert_equal(got, want, pickle_cache._cache_kind(key))


def test_coordinates_entry(fixture_cache: Path) -> None:
    got = pickle_cache.cache_get(pickle_cache._coords_key("Venice", "Italy"))
    assert got == (45.4371908, 12.3345898)


def test_street_network_entry(fixture_cache: Path, expected: dict[str, object]) -> None:
    key = next(k for k, v in expected.items() if isinstance(v, street_network.StreetNetwork))
    got: Any = pickle_cache.cache_get(key)
    assert isinstance(got, street_network.StreetNetwork)
    assert got.n_nodes > 0
    assert got.n_edges > 0
    assert int(got.edge_offsets[-1]) == len(got.edge_coords)


def test_prepared_entry(fixture_cache: Path, expected: dict[str, object]) -> None:
    key = next(k for k in expected if k.startswith(pickle_cache.PREPARED_CACHE_VERSION))
    got: Any = pickle_cache.cache_get(key)
    assert set(got) == {"road_coords", "road_offsets", "road_classes", "road_twins", "polygons", "lines", "crs"}
    assert len(got["road_classes"]) > 0
    assert int(got["road_offsets"][-1]) == len(got["road_coords"])
    assert all(v is None for v in got["polygons"].values())
    assert all(v is None for v in got["lines"].values())


def test_fixture_stays_small() -> None:
    assert sum(p.stat().st_size for p in FIXTURE_DIR.iterdir()) < 200_000
