# /// script
# requires-python = ">=3.15"
# dependencies = [
#     "pillow",
#     "numpy",
# ]
# ///
"""compare_images.py - pixel-wise comparison of two PNGs.

Intended usage
--------------
Standalone PEP 723 script (run with `uv run`), also importable as a module
(`compare`, `max_channel_diff`, `write_diff_image`, `CompareResult`) with no import side effects:

    uv run scripts/compare_images.py A.png B.png [--diff-out DIFF.png] [--json]

Both images are converted to RGB before comparing. Metrics: percent of
pixels differing (any channel, and max channel diff > 8), mean/max absolute
difference, PSNR, a single global SSIM on grayscale (mean of RGB), and the
bounding box of differing pixels.

CLI switches
------------
A, B                  Paths of the two images (positional, required).
--diff-out PATH       Write a grayscale diff image (max channel abs diff x 8,
                      clipped) to PATH.
--json                Print the result as one JSON line instead of a summary.
-v, --verbose         Print step-level progress to stderr.
--dryrun              Compute and print, but do not write --diff-out.

Exit codes
----------
0  images identical
1  images differ
2  size mismatch, or an input could not be read
"""

import argparse
import dataclasses
import json
import math
import sys
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

type U8Array = NDArray[np.uint8]

_C1 = (0.01 * 255) ** 2
_C2 = (0.03 * 255) ** 2


@dataclasses.dataclass(slots=True, frozen=True)
class CompareResult:
    size_a: tuple[int, int]
    size_b: tuple[int, int]
    identical: bool
    pct_pixels_diff: float | None
    pct_pixels_diff_gt8: float | None
    mean_abs: float | None
    max_abs: int | None
    psnr_db: float | None
    ssim: float | None
    diff_bbox: tuple[int, int, int, int] | None


def _load(path: Path) -> U8Array:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _abs_diff(a: U8Array, b: U8Array) -> NDArray[np.int16]:
    return np.abs(a.astype(np.int16) - b.astype(np.int16))


def _ssim(a: U8Array, b: U8Array) -> float:
    x = a.astype(np.float64).mean(axis=2)
    y = b.astype(np.float64).mean(axis=2)
    mx, my = x.mean(), y.mean()
    vx, vy = x.var(), y.var()
    cov = ((x - mx) * (y - my)).mean()
    return float(((2 * mx * my + _C1) * (2 * cov + _C2)) / ((mx**2 + my**2 + _C1) * (vx + vy + _C2)))


def compare(a: Path, b: Path) -> CompareResult:
    """Compare two images pixel-wise (both converted to RGB)."""
    ia, ib = _load(a), _load(b)
    size_a = (ia.shape[1], ia.shape[0])
    size_b = (ib.shape[1], ib.shape[0])
    if size_a != size_b:
        return CompareResult(size_a, size_b, False, None, None, None, None, None, None, None)
    d = _abs_diff(ia, ib)
    per_pixel = d.max(axis=2)
    mask = per_pixel > 0
    if not mask.any():
        return CompareResult(size_a, size_b, True, 0.0, 0.0, 0.0, 0, math.inf, _ssim(ia, ib), None)
    ys, xs = np.nonzero(mask)
    mse = float((d.astype(np.float64) ** 2).mean())
    return CompareResult(
        size_a,
        size_b,
        False,
        float(mask.mean() * 100),
        float((per_pixel > 8).mean() * 100),
        float(d.mean()),
        int(d.max()),
        10 * math.log10(255**2 / mse),
        _ssim(ia, ib),
        (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())),
    )


def max_channel_diff(a: Path, b: Path) -> NDArray[np.int16]:
    """Per-pixel max absolute channel difference (HxW) of two same-size images."""
    return _abs_diff(_load(a), _load(b)).max(axis=2)


def write_diff_image(a: Path, b: Path, out: Path, gain: int = 8) -> None:
    """Write grayscale image of max-channel abs diff x gain (clipped) to `out`."""
    d = max_channel_diff(a, b) * gain
    Image.fromarray(np.clip(d, 0, 255).astype(np.uint8), mode="L").save(out)


def _log(verbose: bool, msg: str) -> None:
    if verbose:
        print(msg, file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Pixel-wise comparison of two PNGs.")
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    p.add_argument("--diff-out", type=Path, default=None, help="write grayscale diff image here")
    p.add_argument("--json", action="store_true", help="print result as one JSON line")
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--dryrun", action="store_true", help="do not write --diff-out")
    args = p.parse_args(argv)

    try:
        _log(args.verbose, f"comparing {args.a} and {args.b}")
        res = compare(args.a, args.b)
    except (OSError, ValueError) as e:
        print(f"error: cannot read input: {e}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(dataclasses.asdict(res)))
    elif res.pct_pixels_diff is None:
        print(f"size mismatch: {res.size_a} vs {res.size_b}")
    elif res.identical:
        print(f"identical ({res.size_a[0]}x{res.size_a[1]})")
    else:
        print(
            f"DIFFERENT: {res.pct_pixels_diff:.4f}% pixels differ "
            f"({res.pct_pixels_diff_gt8:.4f}% by >8), mean_abs={res.mean_abs:.4f}, "
            f"max_abs={res.max_abs}, psnr={res.psnr_db:.2f} dB, ssim={res.ssim:.6f}, bbox={res.diff_bbox}"
        )

    if res.pct_pixels_diff is None:
        return 2
    if args.diff_out is not None:
        if args.dryrun:
            _log(args.verbose, f"dryrun: would write {args.diff_out}")
        else:
            write_diff_image(args.a, args.b, args.diff_out)
            _log(args.verbose, f"wrote {args.diff_out}")
    return 0 if res.identical else 1


if __name__ == "__main__":
    sys.exit(main())
