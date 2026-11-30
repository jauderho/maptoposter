"""make_cache_fixture.py - write the pre-refactor cache compatibility fixture.

Intended usage
--------------
Project script: run it inside the project env (it imports `create_map_poster`
and the test helper `test/street_fixture.py`):

    uv run python scripts/make_cache_fixture.py test/fixtures/cache_pre_refactor
    uv run python scripts/make_cache_fixture.py /tmp/out --dryrun --verbose

It writes cache entries through the program's own `cache_set`, so the pickles
reference the module paths of the code as it is now (for example
`street_network.StreetNetwork`). test/test_cache_compat.py loads them with
`cache_get` and compares them with `build_entries()` from this file. Run it
only to refresh the fixture on purpose: the point of the fixture is to keep
pickles written BEFORE the module move.

Entries: one geocoded center (coords key), one StreetNetwork built from the
offline Venice Overpass fixture (streets_v1 key), and one prepared render
bundle (prepared_v4 key) built from that network with no other layer data.
No network access. The program's cache dir is never touched.

CLI switches
------------
OUTPUT_DIR    Directory to write the .pkl entries into (positional, required).
--dryrun      Print what would be written; write nothing.
--verbose, -v Print step-level progress and the size of every entry.
"""

import argparse
import importlib.util
import sys
import tempfile
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest import mock

import geopandas as gpd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import create_map_poster as cmp  # noqa: E402
from maptoposter import cache as pickle_cache  # noqa: E402
from maptoposter import config  # noqa: E402
from maptoposter.fetch import street_network  # noqa: E402

STREET_FIXTURE = REPO_ROOT / "test" / "street_fixture.py"
VENICE_POINT: tuple[float, float] = (45.4371908, 12.3345898)
CITY = "Venice"
COUNTRY = "Italy"
COORDS_VALUE: tuple[float, float] = VENICE_POINT
# Small radius: the offline response covers 666 m, but only the inner part keeps the pickles small.
FIXTURE_DIST = 120.0
# Fixed, so an edit of layers.json does not rename the prepared entry.
FIXTURE_LAYERS_HASH = "fixture"


def _load_venice_overpass() -> dict[str, Any]:
    """The raw Venice Overpass response of test/street_fixture.py (loaded by path: test/ is no package)."""
    spec = importlib.util.spec_from_file_location("street_fixture", STREET_FIXTURE)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    response: dict[str, Any] = module.load_venice_overpass()
    return response


def _build_streets() -> street_network.StreetNetwork:
    from maptoposter import road_classes

    polygon, buffered = street_network.query_polygons(VENICE_POINT, FIXTURE_DIST)
    return street_network.build_street_network([_load_venice_overpass()], buffered, polygon, road_classes._highway_rank)


@contextmanager
def _cache_dir(path: Path) -> Generator[None]:
    """Point the program's cache at `path` for the block."""
    with mock.patch.object(config, "CACHE_DIR", path):
        yield


def _build_prepared(streets: street_network.StreetNetwork) -> tuple[str, Any]:
    """(cache key, bundle) of prepare_render_data on the Venice network, with empty layers."""
    from maptoposter import layers as layers_lib
    from maptoposter.fetch import osm

    layers = layers_lib.load_layers_config()

    def fake_streets(point: tuple[float, float], dist: float) -> street_network.StreetNetwork:
        return streets

    def fake_features(point: tuple[float, float], dist: float, tags: dict[str, Any], name: str) -> gpd.GeoDataFrame:
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")

    key = pickle_cache._prepared_key(VENICE_POINT, FIXTURE_DIST, FIXTURE_LAYERS_HASH, False)
    with tempfile.TemporaryDirectory(prefix="mtp-fixture-") as scratch, _cache_dir(Path(scratch)):
        with mock.patch.object(osm, "fetch_streets", fake_streets), mock.patch.object(osm, "fetch_features", fake_features):
            bundle = cmp.prepare_render_data(VENICE_POINT, FIXTURE_DIST, layers)
    return key, bundle


def build_entries() -> dict[str, object]:
    """Cache key -> value of every fixture entry, built from the committed inputs."""
    streets = _build_streets()
    prepared_key, bundle = _build_prepared(streets)
    return {
        pickle_cache._coords_key(CITY, COUNTRY): COORDS_VALUE,
        pickle_cache._streets_key(VENICE_POINT, FIXTURE_DIST): streets,
        prepared_key: bundle,
    }


def write_fixture(out_dir: Path, *, dryrun: bool, verbose: bool) -> list[Path]:
    """Write every entry into out_dir through pickle_cache.cache_set; return the paths."""
    entries = build_entries()
    written: list[Path] = []
    with _cache_dir(out_dir):
        for key, value in entries.items():
            path = Path(pickle_cache._cache_path(key))
            if dryrun:
                print(f"would write {path} ({type(value).__module__}.{type(value).__qualname__})")
            else:
                pickle_cache.cache_set(key, value)
                if verbose:
                    print(f"wrote {path} ({path.stat().st_size} bytes)")
            written.append(path)
    return written


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write the pre-refactor cache compatibility fixture.")
    parser.add_argument("output_dir", type=Path, help="directory for the .pkl entries")
    parser.add_argument("--dryrun", action="store_true", help="print what would be written; write nothing")
    parser.add_argument("--verbose", "-v", action="store_true", help="print step-level progress")
    args = parser.parse_args(argv)
    out_dir: Path = args.output_dir
    if args.verbose:
        print(f"output dir: {out_dir}")
    if not args.dryrun:
        out_dir.mkdir(parents=True, exist_ok=True)
    write_fixture(out_dir, dryrun=args.dryrun, verbose=args.verbose)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
