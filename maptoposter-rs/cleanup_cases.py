"""cleanup_cases.py - write test cases of matplotlib's Agg path cleanup for the Rust port (src/cleanup.rs).

Intended usage
--------------
A PROJECT script (it imports matplotlib from the project environment):

    uv run --no-sync python maptoposter-rs/cleanup_cases.py -v

Each case is a random path (MOVETO, LINETO, CLOSEPOLY codes or no codes,
NaN vertices, lone and repeated MOVETOs, segments across the canvas border,
horizontal and vertical runs) with an affine transform, a canvas, a clip
flag, a snap mode and a stroke width. The expected output is what
matplotlib's C++ cleanup gives: Path.cleaned(transform, remove_nans=True,
clip=canvas or None, simplify=False, curves=True, stroke_width, snap), the
call recorder.py makes for every path Agg draws, without the STOP codes.
The cases are deterministic (fixed seed). NaN is written as null.

CLI switches
------------
--out PATH      Output JSON file (default: maptoposter-rs/tests/fixtures/cleanup_cases.json).
--cases N       Number of random cases (default: 240).
--seed N        Random seed (default: 20261201).
-v, --verbose   Print the case count and the size of the file.
--dryrun        Print what would be written and exit; writes nothing.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from matplotlib.path import Path as MplPath
from matplotlib.transforms import Affine2D

DEFAULT_OUT = Path(__file__).parent / "tests" / "fixtures" / "cleanup_cases.json"
MOVETO, LINETO, CLOSEPOLY = int(MplPath.MOVETO), int(MplPath.LINETO), int(MplPath.CLOSEPOLY)

type Case = dict[str, object]


def _num(v: float) -> float | None:
    """JSON value of a coordinate: null for NaN."""
    return None if math.isnan(v) else float(v)


def _subpath(rng: np.random.Generator, width: float, height: float, axis_aligned: bool) -> list[tuple[float, float]]:
    """Pixel points of one subpath: a random walk, axis-aligned steps or wide jumps across the border."""
    n = int(rng.integers(1, 8))
    x, y = rng.uniform(-40, width + 40), rng.uniform(-40, height + 40)
    points = [(x, y)]
    for _ in range(n - 1):
        if axis_aligned:
            step = rng.uniform(-30, 30)
            tiny = rng.choice([0.0, 0.0, 5e-5, -5e-5, 2e-4])
            if rng.random() < 0.5:
                x, y = x + step, y + tiny
            else:
                x, y = x + tiny, y + step
        elif rng.random() < 0.3:
            x, y = rng.uniform(-80, width + 80), rng.uniform(-80, height + 80)
        else:
            x, y = x + rng.uniform(-25, 25), y + rng.uniform(-25, 25)
        points.append((x, y))
    if rng.random() < 0.15:
        # A point exactly on the clip box (the canvas grown by 1 px) or on the canvas edge.
        points.append((float(rng.choice([-1.0, 0.0, width, width + 1.0])), float(rng.uniform(0, height))))
    return points


def make_case(rng: np.random.Generator, index: int) -> Case:
    """One random case and its expected cleanup."""
    width, height = 160, 120
    axis_aligned = rng.random() < 0.3
    has_codes = rng.random() < 0.7
    # Data coordinates map to pixels with the poster's kind of affine (y flipped), sometimes sheared.
    scale = float(rng.uniform(0.5, 3.0))
    shear = rng.random() < 0.2 and not axis_aligned
    a, d = scale, -scale * float(rng.uniform(0.8, 1.2))
    b, c = (float(rng.uniform(-0.3, 0.3)), float(rng.uniform(-0.3, 0.3))) if shear else (0.0, 0.0)
    e, f = float(rng.uniform(-50, 50)), float(height + rng.uniform(-50, 50))
    matrix = np.array([[a, c, e], [b, d, f], [0.0, 0.0, 1.0]])
    inverse = np.linalg.inv(matrix)

    pixels: list[tuple[float, float]] = []
    codes: list[int] = []
    for _ in range(int(rng.integers(1, 6))):
        sub = _subpath(rng, width, height, axis_aligned)
        for i, p in enumerate(sub):
            pixels.append(p)
            codes.append(MOVETO if i == 0 else LINETO)
        if has_codes and rng.random() < 0.4:
            pixels.append([(0.0, 0.0), sub[0], (math.nan, math.nan)][int(rng.integers(0, 3))])
            codes.append(CLOSEPOLY)
    data = [tuple(inverse @ np.array([x, y, 1.0]))[:2] if not math.isnan(x) else (x, y) for x, y in pixels]
    vertices = np.array(data, dtype=np.float64).reshape(-1, 2)
    # NaN vertices: x, y or both.
    for i in range(len(vertices)):
        if rng.random() < 0.08:
            which = int(rng.integers(0, 3))
            vertices[i, [[0], [1], [0, 1]][which]] = math.nan
    path = MplPath(vertices, np.array(codes, dtype=np.uint8) if has_codes else None)
    clip = bool(rng.random() < 0.6)
    snap = [None, None, True, False][int(rng.integers(0, 4))]
    stroke_width = float(rng.choice([0.0, 1.0, 1.4, 1.5, 2.6, 3.5, 4.1667]))
    cleaned = path.cleaned(Affine2D(matrix), remove_nans=True, clip=(0.0, 0.0, float(width), float(height)) if clip else None,
                           simplify=False, curves=True, stroke_width=stroke_width, snap=snap)
    out_codes = np.asarray(cleaned.codes, dtype=np.uint8)
    keep = out_codes != MplPath.STOP
    out_xy = np.asarray(cleaned.vertices, dtype=np.float64)[keep]
    return {
        "name": f"case {index}",
        "width": width,
        "height": height,
        "affine": [a, b, c, d, e, f],
        "has_codes": has_codes,
        "clip": clip,
        "snap": snap,
        "stroke_width": stroke_width,
        "xy": [[_num(x), _num(y)] for x, y in vertices],
        "codes": [int(v) for v in codes] if has_codes else None,
        "expect_xy": [[_num(x), _num(y)] for x, y in out_xy],
        "expect_codes": [int(v) for v in out_codes[keep]],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cases", type=int, default=240)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--dryrun", action="store_true")
    args = parser.parse_args()
    if args.cases < 1:
        parser.error("--cases must be at least 1")
    if args.dryrun:
        print(f"would write {args.cases} cases (seed {args.seed}) to {args.out}")
        return 0
    rng = np.random.default_rng(args.seed)
    cases = [make_case(rng, i) for i in range(args.cases)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"seed": args.seed, "cases": cases}, separators=(",", ":")) + "\n")
    if args.verbose:
        print(f"wrote {len(cases)} cases to {args.out} ({args.out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
