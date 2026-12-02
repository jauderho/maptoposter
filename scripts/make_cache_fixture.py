"""make_cache_fixture.py - write the pre-refactor cache compatibility fixture.

Intended usage
--------------
Project script: run it inside the project env (it imports the `maptoposter` package
and the test helper `test/street_fixture.py`):

    uv run python scripts/make_cache_fixture.py test/fixtures/cache_pre_refactor
    uv run python scripts/make_cache_fixture.py /tmp/out --dryrun --verbose

It writes cache entries through the program's own `cache_set`, so the pickles
reference the module paths of the code as it is now (for example
`street_network.StreetNetwork`). test/test_cache_compat.py loads them with
`cache_get` and compares them with `build_entries()` from this file. Run it
only to refresh the fixture on purpose: the point of the fixture is to keep
pickles written BEFORE the module move.

Entries: one geocoded center (coords key) and one StreetNetwork built from the
offline Venice Overpass fixture (streets_v1 key). The prepared render bundle is
not a pickle (maptoposter.bundle), so it is not part of this fixture.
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
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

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


def build_entries() -> dict[str, object]:
    """Cache key -> value of every fixture entry, built from the committed inputs."""
    return {
        pickle_cache._coords_key(CITY, COUNTRY): COORDS_VALUE,
        pickle_cache._streets_key(VENICE_POINT, FIXTURE_DIST): _build_streets(),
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
