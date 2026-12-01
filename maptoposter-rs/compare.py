"""
Compare a rendered poster PNG with the reference PNG (Phase 0 fidelity gate, PORT.md section 4).

Usage:
    uv run python maptoposter-rs/compare.py REFERENCE.png CANDIDATE.png [--out-dir DIR] [--name NAME] [--json] [--verbose]

Arguments:
    REFERENCE.png   the Python (matplotlib Agg) poster
    CANDIDATE.png   the poster to check, same size

Options:
    --out-dir DIR   write NAME-diff.png (heat map of the largest channel difference per pixel)
                    and NAME-crop.png (reference | candidate | difference, crop of the densest area)
    --name NAME     file name prefix for --out-dir (default: the candidate file stem)
    --json          print the metrics as one JSON object instead of text
    --verbose, -v   print progress to stderr

Metrics:
    ssim_y          mean SSIM on luminance Y = 0.299 R + 0.587 G + 0.114 B (Gaussian window 11,
                    sigma 1.5, K1 0.01, K2 0.03, L 255, valid window positions only)
    ssim_rgb_min    the smallest of the SSIMs of the R, G and B channels
    max_abs_diff    the largest channel difference (0-255)
    mean_abs_diff   mean channel difference (0-255)
    pct_gt8         % of pixels with any channel difference > 8
    gt64_off_edge   pixels with a channel difference > 64 that are not within 1 px of an edge of the reference

Only numpy and Pillow are used.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

type Gray = NDArray[np.float32]

WINDOW = 11
SIGMA = 1.5
K1 = 0.01
K2 = 0.03
DATA_RANGE = 255.0
CROP = 512  # Side of the side-by-side crop, pixels.
CROP_SCALE = 2  # Nearest-neighbour enlargement of the crop.
HEAT_GAIN = 4  # Heat map brightness: difference x gain, clipped to 255.

Image.MAX_IMAGE_PIXELS = None  # Posters are large but trusted local files.


def _log(verbose: bool, message: str) -> None:
    if verbose:
        print(message, file=sys.stderr)


def gaussian_kernel(size: int = WINDOW, sigma: float = SIGMA) -> NDArray[np.float64]:
    """The normalised 1-D Gaussian window."""
    x = np.arange(size, dtype=np.float64) - (size - 1) / 2
    k = np.exp(-(x * x) / (2 * sigma * sigma))
    result: NDArray[np.float64] = k / k.sum()
    return result


def _filter_valid(a: Gray, kernel: NDArray[np.float64]) -> Gray:
    """Separable 2-D filter, valid positions only (output shrinks by len(kernel) - 1 per axis)."""
    n = len(kernel)
    h, w = a.shape
    rows = np.zeros((h - n + 1, w), dtype=np.float32)
    for i, k in enumerate(kernel):
        rows += np.float32(k) * a[i:i + h - n + 1, :]
    out = np.zeros((h - n + 1, w - n + 1), dtype=np.float32)
    for i, k in enumerate(kernel):
        out += np.float32(k) * rows[:, i:i + w - n + 1]
    return out


def ssim(a: Gray, b: Gray) -> float:
    """Mean SSIM of two single-channel images (Wang et al. 2004, Gaussian window)."""
    kernel = gaussian_kernel()
    c1 = (K1 * DATA_RANGE) ** 2
    c2 = (K2 * DATA_RANGE) ** 2
    mu_a = _filter_valid(a, kernel)
    mu_b = _filter_valid(b, kernel)
    var_a = _filter_valid(a * a, kernel) - mu_a * mu_a
    var_b = _filter_valid(b * b, kernel) - mu_b * mu_b
    cov = _filter_valid(a * b, kernel) - mu_a * mu_b
    num = (2 * mu_a * mu_b + c1) * (2 * cov + c2)
    den = (mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2)
    return float(np.mean(num / den, dtype=np.float64))


def luminance(rgb: NDArray[np.uint8]) -> Gray:
    """Y = 0.299 R + 0.587 G + 0.114 B, float32."""
    f = rgb.astype(np.float32)
    y: Gray = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]
    return y


def edge_band(rgb: NDArray[np.uint8]) -> NDArray[np.bool_]:
    """Pixels within 1 px (3x3 neighbourhood) of a colour change in the image."""
    h, w, _ = rgb.shape
    padded = np.pad(rgb, ((1, 1), (1, 1), (0, 0)), mode="edge")
    centre = padded[1:h + 1, 1:w + 1]
    band = np.zeros((h, w), dtype=bool)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            if dy == 1 and dx == 1:
                continue
            band |= np.any(padded[dy:dy + h, dx:dx + w] != centre, axis=2)
    return band


def densest_window(gray: Gray, size: int) -> tuple[int, int]:
    """Top-left of the size x size window with the most detail (sum of absolute gradients)."""
    h, w = gray.shape
    detail = np.zeros((h, w), dtype=np.float64)
    detail[:, 1:] += np.abs(np.diff(gray, axis=1))
    detail[1:, :] += np.abs(np.diff(gray, axis=0))
    step = size // 4
    best, best_xy = -1.0, (0, 0)
    for y in range(0, max(1, h - size + 1), step):
        for x in range(0, max(1, w - size + 1), step):
            total = float(detail[y:y + size, x:x + size].sum())
            if total > best:
                best, best_xy = total, (x, y)
    return best_xy


def load_rgb(path: Path) -> NDArray[np.uint8]:
    with Image.open(path) as image:
        rgb: NDArray[np.uint8] = np.asarray(image.convert("RGB"))
    return rgb


def compare(reference: NDArray[np.uint8], candidate: NDArray[np.uint8], verbose: bool = False) -> dict[str, float | int]:
    """The fidelity metrics of the candidate against the reference (module docstring)."""
    if reference.shape != candidate.shape:
        raise ValueError(f"size differs: reference {reference.shape}, candidate {candidate.shape}")
    diff = np.abs(reference.astype(np.int16) - candidate.astype(np.int16)).astype(np.uint8)
    pixel_diff = diff.max(axis=2)
    _log(verbose, "SSIM on luminance")
    ssim_y = ssim(luminance(reference), luminance(candidate))
    channels = []
    for c in range(3):
        _log(verbose, f"SSIM on channel {'RGB'[c]}")
        channels.append(ssim(reference[..., c].astype(np.float32), candidate[..., c].astype(np.float32)))
    _log(verbose, "edge band")
    off_edge = (pixel_diff > 64) & ~edge_band(reference)
    return {
        "ssim_y": ssim_y,
        "ssim_r": channels[0],
        "ssim_g": channels[1],
        "ssim_b": channels[2],
        "ssim_rgb_min": min(channels),
        "max_abs_diff": int(diff.max()),
        "mean_abs_diff": float(diff.mean(dtype=np.float64)),
        "pct_gt8": float(np.mean(pixel_diff > 8, dtype=np.float64) * 100),
        "gt64_off_edge": int(off_edge.sum()),
    }


def write_images(reference: NDArray[np.uint8], candidate: NDArray[np.uint8], out_dir: Path, name: str) -> tuple[Path, Path]:
    """The heat map and the side-by-side crop (module docstring)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pixel_diff = np.abs(reference.astype(np.int16) - candidate.astype(np.int16)).max(axis=2)
    heat = np.clip(pixel_diff * HEAT_GAIN, 0, 255).astype(np.uint8)
    heat_path = out_dir / f"{name}-diff.png"
    Image.fromarray(heat, mode="L").save(heat_path)

    x, y = densest_window(luminance(reference), CROP)
    crops = [
        reference[y:y + CROP, x:x + CROP],
        candidate[y:y + CROP, x:x + CROP],
        np.repeat(heat[y:y + CROP, x:x + CROP, None], 3, axis=2),
    ]
    strip = np.concatenate(crops, axis=1)
    strip = np.repeat(np.repeat(strip, CROP_SCALE, axis=0), CROP_SCALE, axis=1)
    crop_path = out_dir / f"{name}-crop.png"
    Image.fromarray(strip, mode="RGB").save(crop_path)
    return heat_path, crop_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare a rendered poster PNG with the reference PNG.")
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--name")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args(argv)
    _log(args.verbose, f"reading {args.reference} and {args.candidate}")
    reference = load_rgb(args.reference)
    candidate = load_rgb(args.candidate)
    metrics = compare(reference, candidate, args.verbose)
    images: dict[str, str] = {}
    if args.out_dir is not None:
        heat_path, crop_path = write_images(reference, candidate, args.out_dir, args.name or args.candidate.stem)
        images = {"diff": str(heat_path), "crop": str(crop_path)}
        _log(args.verbose, f"wrote {heat_path} and {crop_path}")
    if args.json:
        print(json.dumps({**metrics, **images}))
    else:
        for key, value in {**metrics, **images}.items():
            print(f"{key:14} {value:.6f}" if isinstance(value, float) else f"{key:14} {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
