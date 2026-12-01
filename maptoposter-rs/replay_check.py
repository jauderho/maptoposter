"""replay_check.py - redraw a scene.bin with matplotlib's Agg primitives and compare it to reference.png.

Intended usage
--------------
A PROJECT script (no PEP 723 block, as scripts/bench.py): it imports
matplotlib and the recorder from the project environment.

    uv run --no-sync python maptoposter-rs/replay_check.py /tmp/spike/boston -v

Reads DIR/scene.bin, draws every record on a fresh Agg canvas of the recorded
size (draw_path, draw_image, draw_text_image of the recorded glyphs, and the
fade blend), and compares the RGB pixels to DIR/reference.png. Prints the
largest absolute channel difference and the number of pixels that differ;
with differences, the records whose pixel box holds the most of them.

CLI switches
------------
DIR                 Case directory (scene.bin, reference.png).
--save PATH         Also write the replayed image as a PNG.
--top N             Records to list when pixels differ (default 10).
-v, --verbose       Print the replay time and record counts.
--dryrun            Print the files that would be read and exit.

Exit codes: 0 identical, 1 pixels differ, 2 bad input.
"""

import argparse
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.path import Path as MplPath
from matplotlib.transforms import Affine2D, Bbox, TransformedPath
from numpy.typing import NDArray
from PIL import Image

from recorder import agg_buffer, apply_fade
from scene_format import CAPS, JOINS, FadeRecord, ImageRecord, PathRecord, Rect, Record, Scene, TextRecord, read_scene


def _clip_bbox(rect: Rect | None, height: int) -> Bbox | None:
    if rect is None:
        return None
    x0, y0, x1, y1 = rect
    return Bbox.from_extents(x0, height - y1, x1, height - y0)


def replay(scene: Scene) -> NDArray[np.uint8]:
    """The scene drawn on a fresh Agg canvas: (height, width, 4) RGBA, top row first."""
    # RendererAgg has no type hints: bound to a typed name.
    new_renderer: Callable[[int, int, float], RendererAgg] = RendererAgg
    renderer = new_renderer(scene.width, scene.height, scene.dpi)
    agg = renderer._renderer
    to_points = 72.0 / scene.dpi
    # Pixel rows (y down) to Agg's display coordinates (y up); Agg flips back.
    flip = Affine2D().scale(1.0, -1.0).translate(0.0, scene.height)
    for record in scene.records:
        gc = renderer.new_gc()
        gc.set_clip_rectangle(_clip_bbox(record.clip_rect, scene.height))
        match record:
            case PathRecord():
                # The vertices are already snapped and simplified: Agg must not do it again.
                path = MplPath(record.vertices, record.codes)
                path.should_simplify = False
                gc.set_snap(False)
                gc.set_antialiased(record.antialiased)
                gc.set_capstyle(CAPS[record.cap])
                gc.set_joinstyle(JOINS[record.join])
                if record.stroke is not None:
                    gc.set_foreground(record.stroke, isRGBA=True)
                    gc.set_linewidth(record.stroke_width * to_points)
                else:
                    gc.set_linewidth(0)
                if record.dashes:
                    gc.set_dashes(record.dash_offset * to_points, [d * to_points for d in record.dashes])
                if record.clip_path is not None:
                    gc.set_clip_path(TransformedPath(MplPath(*record.clip_path), flip))
                agg.draw_path(gc, path, flip, record.fill)
            case ImageRecord():
                gc.set_alpha(record.alpha)
                height = record.rgba.shape[0]
                agg.draw_image(gc, record.x, scene.height - record.y - height, np.ascontiguousarray(record.rgba[::-1]))
            case FadeRecord():
                apply_fade(agg_buffer(renderer), record)
            case TextRecord():
                gc.set_foreground(record.color, isRGBA=True)
                gc.set_antialiased(record.antialiased)
                for glyph in record.glyphs:
                    agg.draw_text_image(glyph.mask, glyph.x, glyph.y + glyph.mask.shape[0], 0.0, gc)
        gc.restore()
    return agg_buffer(renderer).copy()


def record_box(record: Record) -> tuple[int, int, int, int]:
    """Pixel box (x0, y0, x1, y1) a record can touch, for blaming differences."""
    match record:
        case PathRecord():
            if len(record.vertices) == 0:
                return (0, 0, 0, 0)
            pad = record.stroke_width + 2
            lo = np.nanmin(record.vertices, axis=0) - pad
            hi = np.nanmax(record.vertices, axis=0) + pad
            return (int(lo[0]), int(lo[1]), int(hi[0]) + 1, int(hi[1]) + 1)
        case ImageRecord():
            return (record.x, record.y, record.x + record.rgba.shape[1], record.y + record.rgba.shape[0])
        case FadeRecord():
            return (record.x0, record.y0, record.x1, record.y1)
        case TextRecord():
            if not record.glyphs:
                return (0, 0, 0, 0)
            return (
                min(g.x for g in record.glyphs), min(g.y for g in record.glyphs),
                max(g.x + g.mask.shape[1] for g in record.glyphs), max(g.y + g.mask.shape[0] for g in record.glyphs),
            )


def blame(scene: Scene, differs: NDArray[np.bool_], top: int) -> list[tuple[int, int, Record]]:
    """
    (differing pixels, record index, record) of the records that hold the most differing pixels.

    Each differing pixel goes to the last path record in draw order whose
    pixel box holds it (the topmost path that can have drawn it). Only paths:
    images, fades and glyphs carry their pixels in the file and replay bit for
    bit; a difference under them comes from a path below.
    """
    ys, xs = np.nonzero(differs)
    owner = np.full(len(xs), -1, dtype=np.int64)
    for index, record in enumerate(scene.records):
        if not isinstance(record, PathRecord):
            continue
        x0, y0, x1, y1 = record_box(record)
        owner[(xs >= x0) & (xs < x1) & (ys >= y0) & (ys < y1)] = index
    indices, counts = np.unique(owner[owner >= 0], return_counts=True)
    order = np.argsort(-counts, kind="stable")[:top]
    return [(int(counts[i]), int(indices[i]), scene.records[int(indices[i])]) for i in order]


def compare(replayed: NDArray[np.uint8], reference: NDArray[np.uint8]) -> tuple[int, int, NDArray[np.bool_]]:
    """(max abs channel difference, differing pixel count, differing pixel mask) of two same-size RGB images."""
    diff = np.abs(replayed.astype(np.int16) - reference.astype(np.int16)).max(axis=2)
    differs = diff > 0
    return int(diff.max()), int(differs.sum()), differs


def describe(record: Record, layers: list[str]) -> str:
    name = type(record).__name__
    extra = ""
    if isinstance(record, PathRecord):
        extra = f" vertices={len(record.codes)} fill={record.fill is not None} stroke={record.stroke_width:.3g}px"
    elif isinstance(record, TextRecord):
        extra = f" {record.text!r}"
    return f"{name} layer={layers[record.layer]!r}{extra}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dir", type=Path)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--dryrun", action="store_true")
    args = parser.parse_args()
    scene_path, reference_path = args.dir / "scene.bin", args.dir / "reference.png"
    if args.dryrun:
        print(f"reads {scene_path} and {reference_path}" + (f", writes {args.save}" if args.save else ""))
        return 0
    if not scene_path.is_file() or not reference_path.is_file():
        print(f"missing {scene_path} or {reference_path}", file=sys.stderr)
        return 2
    start = time.perf_counter()
    scene = read_scene(scene_path)
    read_s = time.perf_counter() - start
    start = time.perf_counter()
    replayed = replay(scene)
    replay_s = time.perf_counter() - start
    reference = np.asarray(Image.open(reference_path).convert("RGB"))
    if args.verbose:
        print(f"{len(scene.records)} records, {scene.width}x{scene.height}; read {read_s:.2f} s, replay {replay_s:.2f} s")
    if args.save:
        Image.fromarray(replayed).save(args.save)
    if reference.shape[:2] != replayed.shape[:2]:
        print(f"size differs: replay {replayed.shape[1]}x{replayed.shape[0]}, reference {reference.shape[1]}x{reference.shape[0]}")
        return 1
    max_diff, count, differs = compare(replayed[..., :3], reference)
    alpha_min = int(replayed[..., 3].min())
    print(f"{args.dir}: max abs pixel difference {max_diff}, differing pixels {count} of {differs.size}, replay alpha min {alpha_min}")
    if count:
        for pixels, index, record in blame(scene, differs, args.top):
            print(f"  record {index}: {pixels} differing pixels in its box: {describe(record, scene.layers)}")
    return 0 if count == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
