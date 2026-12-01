"""export_scene.py - record a poster's Agg display list (scene) and its reference PNG.

Intended usage
--------------
A PROJECT script, not a standalone PEP 723 script: it imports `maptoposter`
and runs its CLI in-process, so it runs in the project environment (a PEP 723
block would make `uv run` ignore that environment; see scripts/bench.py):

    uv run --no-sync python maptoposter-rs/export_scene.py --out /tmp/spike/boston -v -- \
        -c Boston -C USA -d 8000 -t noir

Everything after `--` goes to the maptoposter CLI unchanged (same arguments
as `maptoposter`). One theme, PNG output only. The script does not use the
network itself; for an offline run use a warm CACHE_DIR (and a network block).

Record mode (default) writes to --out:
  scene.bin      the display list (FORMAT.md)
  scene.json     metadata: canvas, crop, dpi, CLI arguments, rcParams, layers, statistics
  reference.png  the poster PNG of the same savefig that was recorded

Timing mode (--time-only) records nothing: it writes the poster PNG to --out
and the in-process timings (render_poster, Agg draw, PNG encode; wall and CPU
seconds) as JSON to --timings-json. bench_reference.py uses it.

CLI switches
------------
--out DIR             Output directory (created).
--f64                 float64 coordinates in scene.bin (default float32; FORMAT.md).
--time-only           Timing mode (see above); no recording.
--timings-json PATH   Timing mode: where to write the timings JSON.
-v, --verbose         Print record statistics (records by type, vertices, per-layer counts).
--dryrun              Print the plan (output files, CLI arguments) and exit; writes nothing.
-- ARGS...            The maptoposter CLI arguments.

Exit codes: 0 ok, 2 bad arguments, 1 CLI or recording failure.
"""

import argparse
import json
import os
import sys
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.artist import Artist
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from matplotlib.transforms import Bbox

from maptoposter import cli
from maptoposter.layers import LayersConfig
from maptoposter.options import RenderOptions
from maptoposter.prepare import PreparedData
from maptoposter.render import fades, png
from maptoposter.render.native import native_module
from maptoposter.themes import Theme
from recorder import SceneRecorder, default_label
from scene_format import SOURCE_NAMES, FadeRecord, ImageRecord, PathRecord, Scene, TextRecord, write_scene


def layer_labels(layers_config: LayersConfig) -> Callable[[Artist], str]:
    """Layer label function for the poster's artists (names from layers.json and the render modules)."""
    by_zorder: dict[float, str] = {}
    for layer in layers_config["polygon_layers"]:
        by_zorder[float(layer["zorder"])] = layer["name"]
    for layer in layers_config["line_layers"]:
        by_zorder[float(layer["zorder"])] = layer["name"]
        by_zorder[float(layer["zorder"]) + 0.01] = f"{layer['name']}-core"
    names: dict[int, str] = {}
    fade_names = iter(("fade-bottom", "fade-top"))
    road_count = 0

    def label(artist: Artist) -> str:
        nonlocal road_count
        if id(artist) in names:
            return names[id(artist)]
        zorder = float(artist.get_zorder())
        name: str
        if isinstance(artist, fades._FadeImage):
            name = next(fade_names, "fade")
        elif isinstance(artist, PathCollection) and zorder == 1:
            road_count += 1
            name = f"roads #{road_count} (lw {float(np.atleast_1d(artist.get_linewidth())[0]):.3g} pt)"
        elif isinstance(artist, (PathCollection, LineCollection)) and zorder in by_zorder:
            name = by_zorder[zorder]
        elif isinstance(artist, Text):
            name = f"text '{artist.get_text()[:24]}'"
        elif isinstance(artist, Line2D):
            name = "text divider"
        elif isinstance(artist, Rectangle):
            name = "axes background"
        else:
            name = default_label(artist)
        names[id(artist)] = name
        return name

    return label


def scene_stats(scene: Scene) -> dict[str, object]:
    """Records by type (paths by source), vertices and glyphs, and per-layer counts."""
    by_type: Counter[str] = Counter()
    layer_records: Counter[int] = Counter()
    layer_vertices: Counter[int] = Counter()
    vertices = source_vertices = simplified = glyphs = 0
    for record in scene.records:
        match record:
            case PathRecord():
                by_type[f"path/{SOURCE_NAMES[record.source]}"] += 1
                vertices += len(record.codes)
                source_vertices += record.source_vertices
                simplified += record.simplified
                layer_vertices[record.layer] += len(record.codes)
            case TextRecord():
                by_type["text"] += 1
                glyphs += len(record.glyphs)
            case ImageRecord():
                by_type["image"] += 1
            case FadeRecord():
                by_type["fade"] += 1
        layer_records[record.layer] += 1
    return {
        "records": len(scene.records),
        "by_type": dict(sorted(by_type.items())),
        "path_vertices": vertices,
        "path_source_vertices": source_vertices,
        "paths_simplified": simplified,
        "glyphs": glyphs,
        "layers": [
            {"name": name, "records": layer_records[i], "vertices": layer_vertices[i]}
            for i, name in enumerate(scene.layers) if layer_records[i]
        ],
    }


def print_stats(stats: dict[str, object]) -> None:
    print(f"records: {stats['records']}  path vertices: {stats['path_vertices']} (before cleanup {stats['path_source_vertices']}, "
          f"{stats['paths_simplified']} paths simplified)  glyphs: {stats['glyphs']}")
    print(f"by type: {stats['by_type']}")
    layers = stats["layers"]
    assert isinstance(layers, list)
    for layer in layers:
        print(f"  {layer['name']:<40} {layer['records']:>8} records {layer['vertices']:>10} vertices")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--f64", action="store_true")
    parser.add_argument("--time-only", action="store_true")
    parser.add_argument("--timings-json", type=Path)
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--dryrun", action="store_true")
    parser.add_argument("cli_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    cli_args: list[str] = args.cli_args[1:] if args.cli_args[:1] == ["--"] else args.cli_args
    if not cli_args:
        parser.error("give the maptoposter CLI arguments after --")
    if any(a in ("--all-themes", "-f", "--format") for a in cli_args):
        parser.error("one theme and PNG output only (no --all-themes, -f/--format)")
    if args.time_only and args.timings_json is None:
        parser.error("--time-only needs --timings-json")
    out: Path = args.out
    png_path = out / ("poster.png" if args.time_only else "reference.png")
    if args.dryrun:
        print(f"maptoposter {' '.join(cli_args)}")
        print(f"writes: {png_path}" + ("" if args.time_only else f", {out / 'scene.bin'}, {out / 'scene.json'}"))
        return 0
    out.mkdir(parents=True, exist_ok=True)

    recorder: SceneRecorder | None = None
    save: dict[str, object] = {}
    timings: dict[str, float] = {}
    # The functions wrapped below, bound to typed names (cli imports render_poster without re-exporting it).
    render_poster: Callable[[PreparedData, Theme, str, RenderOptions], None] = getattr(cli, "render_poster")
    save_png_rgb = png._save_png_rgb
    savefig: Callable[..., None] = getattr(Figure, "savefig")

    def timed_render_poster(prepared: PreparedData, theme: Theme, _output_file: str, options: RenderOptions) -> None:
        nonlocal recorder
        wall, cpu = time.perf_counter(), time.process_time()
        if args.time_only:
            render_poster(prepared, theme, str(png_path), options)
        else:
            with SceneRecorder(layer_labels(options.layers_config)) as recorder:
                render_poster(prepared, theme, str(png_path), options)
        timings["render_poster_wall"] = time.perf_counter() - wall
        timings["render_poster_cpu"] = time.process_time() - cpu

    def timed_save_png_rgb(fig: Figure, output_file: str, facecolor: str, bbox: Bbox, dpi: int) -> None:
        save.update(facecolor=facecolor, dpi=dpi, bbox_inches=[float(v) for v in bbox.extents])
        wall, cpu = time.perf_counter(), time.process_time()
        save_png_rgb(fig, output_file, facecolor, bbox, dpi)
        timings["save_wall"] = time.perf_counter() - wall
        timings["save_cpu"] = time.process_time() - cpu

    def timed_savefig(fig: Figure, fname: object, **kwargs: object) -> None:
        wall, cpu = time.perf_counter(), time.process_time()
        savefig(fig, fname, **kwargs)
        if kwargs.get("format") == "raw":
            timings["agg_draw_wall"] = time.perf_counter() - wall
            timings["agg_draw_cpu"] = time.process_time() - cpu

    setattr(cli, "render_poster", timed_render_poster)
    setattr(cli, "generate_output_filename", lambda *_a: str(png_path))
    setattr(png, "_save_png_rgb", timed_save_png_rgb)
    setattr(Figure, "savefig", timed_savefig)
    sys.argv = ["maptoposter", *cli_args]
    try:
        cli.main()
    except SystemExit as e:
        if e.code not in (0, None):
            print(f"maptoposter CLI failed (exit {e.code})", file=sys.stderr)
            return 1
    if "save_wall" not in timings:
        print("the poster was not saved through the RGB PNG writer (opaque theme background needed)", file=sys.stderr)
        return 1
    timings["png_encode_wall"] = timings["save_wall"] - timings["agg_draw_wall"]
    timings["png_encode_cpu"] = timings["save_cpu"] - timings["agg_draw_cpu"]
    native = native_module() is not None

    if args.time_only:
        args.timings_json.write_text(json.dumps({"timings": timings, "native": native}))
        return 0

    assert recorder is not None
    scene = recorder.scene()
    coord_bytes = 8 if args.f64 else 4
    with (out / "scene.bin").open("wb") as f:
        write_scene(scene, f, coord_bytes)
    stats = scene_stats(scene)
    meta = {
        "format": "FORMAT.md",
        "scene_version": 1,
        "coordinate_bytes": coord_bytes,
        "canvas": {"width": scene.width, "height": scene.height, "dpi": scene.dpi},
        "coordinates": "pixels of the cropped canvas, origin top-left, y down",
        "save": save,
        "cli_args": cli_args,
        "native_extension": native,
        "matplotlib": matplotlib.__version__,
        "rcParams": {
            k: matplotlib.rcParams[k]
            for k in ("path.simplify", "path.simplify_threshold", "agg.path.chunksize", "text.hinting", "text.hinting_factor",
                      "text.antialiased", "lines.antialiased", "patch.antialiased")
        },
        "cache_dir": os.environ.get("CACHE_DIR"),
        "layers": scene.layers,
        "stats": stats,
    }
    (out / "scene.json").write_text(json.dumps(meta, indent=2) + "\n")
    if args.verbose:
        print(f"canvas {scene.width}x{scene.height} at {scene.dpi:g} dpi; crop {save.get('bbox_inches')} in")
        print_stats(stats)
        print(f"wrote {out / 'scene.bin'} ({(out / 'scene.bin').stat().st_size} bytes), scene.json, reference.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
