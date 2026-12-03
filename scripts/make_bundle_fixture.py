"""make_bundle_fixture.py - write the small prepared bundle fixture for the Rust reader.

Intended usage
--------------
Project script: run it inside the project env (it imports the `maptoposter` package):

    uv run python scripts/make_bundle_fixture.py test/fixtures/bundle/small.mtpb
    uv run python scripts/make_bundle_fixture.py /tmp/small.mtpb --dryrun --verbose

It writes a small synthetic PreparedData (fixture_prepared()) with
maptoposter.bundle, byte for byte as the program writes a prepared_v5 cache
file. maptoposter-rs (src/bundle.rs) reads the committed file in its tests and
checks the values that fixture_prepared() sets; test/test_bundle.py checks
that the committed file is what this script writes now. Run it again only
when the bundle format changes on purpose. No network access.

CLI switches
------------
OUTPUT        File to write (positional, required).
--dryrun      Print what would be written; write nothing.
--verbose, -v Print the array table of the written file.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from matplotlib.path import Path as MplPath
from pyproj import CRS

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from maptoposter import bundle  # noqa: E402, RUF100 - flake8 E402; ruff does not enable it

if TYPE_CHECKING:
    from maptoposter.prepare import PreparedData


def fixture_prepared() -> PreparedData:
    """
    The fixture bundle. Values the Rust test checks:

    road_coords[i] = (i, i + 0.5) for 9 vertices; road_offsets
    [0, 2, 5, 9]; road_classes [0, 1, 5]; road_twins [F, T, F]; polygons
    "water": one square with a square hole (5 + 5 vertices, codes MOVETO,
    LINETO x3, CLOSEPOLY per ring), "parks": None; lines "rail": two lines of
    2 and 3 vertices; crs EPSG:32633.
    """
    coords = np.arange(18, dtype=np.float64).reshape(9, 2) * 0.5
    outer = MplPath(np.array([[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]], dtype=np.float64), closed=True)
    hole = MplPath(np.array([[2, 2], [2, 4], [4, 4], [4, 2], [2, 2]], dtype=np.float64), closed=True)
    return {
        "road_coords": coords,
        "road_offsets": np.array([0, 2, 5, 9], dtype=np.int64),
        "road_classes": np.array([0, 1, 5], dtype=np.uint8),
        "road_twins": np.array([False, True, False]),
        "polygons": {"water": [MplPath.make_compound_path(outer, hole)], "parks": None},
        "lines": {"rail": [np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([[5.0, 6.0], [7.0, 8.0], [9.0, 10.0]])]},
        "crs": CRS("EPSG:32633"),
    }


def write_fixture(out: Path, *, dryrun: bool, verbose: bool) -> None:
    arrays, meta = bundle.bundle_arrays(fixture_prepared())
    if dryrun:
        print(f"would write {out}: {len(arrays)} arrays ({', '.join(arrays)})")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        bundle.write_bundle(f, arrays, meta)
    if verbose:
        entries, _meta = bundle.read_table(out.read_bytes())
        print(f"wrote {out} ({out.stat().st_size} bytes)")
        for e in entries:
            print(f"  {e.name:28s} {e.dtype.str:4s} {e.shape!s:10s} offset {e.offset:6d} length {e.length:6d}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write the small prepared bundle fixture.")
    parser.add_argument("output", type=Path, help="bundle file to write")
    parser.add_argument("--dryrun", action="store_true", help="print what would be written; write nothing")
    parser.add_argument("--verbose", "-v", action="store_true", help="print the array table of the written file")
    args = parser.parse_args(argv)
    write_fixture(args.output, dryrun=args.dryrun, verbose=args.verbose)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
