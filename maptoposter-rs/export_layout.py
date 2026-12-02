"""export_layout.py - write the map layout of a poster (LAYOUT.md) for `mtp-render from-bundle`.

Intended usage
--------------
A PROJECT script, not a standalone PEP 723 script: it imports `maptoposter`
and runs its CLI in-process, so it runs in the project environment (as
export_scene.py):

    uv run --no-sync python maptoposter-rs/export_layout.py --out /tmp/boston.layout.json -v -- \
        -c Boston -C USA -d 8000 -t noir

Everything after `--` goes to the maptoposter CLI unchanged. One theme, PNG
output with an opaque background, --road-render combined only; --topo and
--gpx are refused. The script does not use the network itself; for an
offline run use a warm CACHE_DIR (and a network block). It writes no poster.

How it works: the CLI builds the figure as render_poster does. At the save,
the figure gets the same crop as savefig(bbox_inches=...) (adjust_bbox),
then the map artists (figure and axes backgrounds, the polygon, road and
line collections, in matplotlib's draw order) call their draw() on a capture
renderer. It rasterizes nothing: it keeps the arguments of each
draw_path / draw_path_collection call and expands them as recorder.py does
(transform + y flip, colors, widths in pixels, cap, join, antialiasing, clip
box, snap). Paths are not written: each layer names its bundle arrays, and
the Rust side rebuilds the paths (combined road paths as
render/roads.py's _combined_road_paths) and cleans them as Agg does.

CLI switches
------------
--out PATH            Output layout JSON file.
-v, --verbose         Print the layers (label, geometry, colors, width).
--dryrun              Print the plan (output file, CLI arguments) and exit; writes nothing.
-- ARGS...            The maptoposter CLI arguments.

Exit codes: 0 ok, 2 bad arguments, 1 CLI failure or an unsupported poster.
"""

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib import _tight_bbox, cbook
from matplotlib.artist import Artist
from matplotlib.backend_bases import GraphicsContextBase, RendererBase
from matplotlib.collections import Collection, LineCollection, PathCollection
from matplotlib.figure import Figure
from matplotlib.path import Path as MplPath
from matplotlib.text import Text
from matplotlib.transforms import Affine2D, Bbox, Transform
from numpy.typing import ArrayLike

from maptoposter import cache, cli
from maptoposter import prepare as prepare_mod
from maptoposter.bundle import load_prepared, store_prepared
from maptoposter.options import RenderOptions
from maptoposter.prepare import PreparedData
from maptoposter.render import png, roads
from maptoposter.road_classes import ROAD_CLASSES
from maptoposter.themes import Theme
from recorder import _face, _rgba
from scene_format import CAPS, JOINS

LAYOUT_FORMAT = "maptoposter-layout"
LAYOUT_VERSION = 1
# matplotlib._tight_bbox.adjust_bbox (no type hints), bound to a typed name.
adjust_bbox: Callable[[Figure, Bbox, None, float | None], Callable[[], None]] = getattr(_tight_bbox, "adjust_bbox")
# Artists at or above this zorder are not map layers (fades 10, text 11).
FIRST_NON_MAP_ZORDER = 10.0

type Json = dict[str, object]


class UnsupportedLayoutError(RuntimeError):
    """A poster (or artist) that the layout cannot describe."""


@dataclass(slots=True)
class _Run:
    """What the CLI run passes to the layout: its render inputs, bundle file and combined road paths."""

    prepared: PreparedData | None = None
    options: RenderOptions | None = None
    bundle: str | None = None
    road_paths: list[tuple[str, MplPath]] = field(default_factory=list)
    layout: Json | None = None


def _matrix(transform: Transform) -> list[float]:
    """matplotlib affine [a, b, c, d, e, f] of a transform's matrix [[a, c, e], [b, d, f], [0, 0, 1]]."""
    m = np.asarray(transform.get_matrix(), dtype=np.float64)
    return [float(m[0, 0]), float(m[1, 0]), float(m[0, 1]), float(m[1, 1]), float(m[0, 2]), float(m[1, 2])]


def _uniform(name: str, rows: ArrayLike) -> None:
    """Raise unless every row of a per-path property is the same (one style per layer)."""
    values = np.asarray(rows)
    if len(values) > 1 and not (values == values[:1]).all():
        raise UnsupportedLayoutError(f"per-path {name} differ inside one collection")


class _CaptureRenderer(RendererBase):
    """A renderer that draws nothing: it turns draw_path / draw_path_collection calls into layout styles."""

    def __init__(self, width: int, height: int, dpi: float) -> None:
        super().__init__()
        self.width, self.height, self.dpi = width, height, dpi
        self.calls: list[tuple[Json, MplPath | list[MplPath]]] = []

    def _px(self, points: float) -> float:
        """Points to pixels (recorder.py's _px)."""
        return points * self.dpi / 72.0

    def _flip(self) -> Affine2D:
        return Affine2D().scale(1.0, -1.0).translate(0.0, self.height)

    def _style(self, gc: GraphicsContextBase, transform: Transform, fill: tuple[float, ...] | None,
               stroke: tuple[float, ...], linewidth_pt: float, dashes: tuple[float | None, ArrayLike | None],
               antialiased: bool, source: str, simplify: bool) -> Json:
        if dashes[1] is not None:
            raise UnsupportedLayoutError("dashed strokes are not supported")
        if gc.get_hatch() is not None or gc.get_sketch_params() is not None:
            raise UnsupportedLayoutError("hatches and sketch params are not supported")
        if gc.get_clip_path()[0] is not None:
            raise UnsupportedLayoutError("clip paths are not supported")
        bbox = gc.get_clip_rectangle()
        clip = None
        if bbox is not None:
            x0, y0, x1, y1 = (float(v) for v in bbox.extents)
            clip = [x0, self.height - y1, x1, self.height - y0]
        return {
            "source": source,
            "affine": _matrix(transform + self._flip()),
            "fill": list(fill) if fill is not None else None,
            "stroke": list(stroke) if linewidth_pt != 0 else None,
            "stroke_width": self._px(linewidth_pt),
            "cap": CAPS[CAPS.index(gc.get_capstyle())],
            "join": JOINS[JOINS.index(gc.get_joinstyle())],
            "antialiased": antialiased,
            "clip_rect": clip,
            "snap": gc.get_snap(),
            "simplify": simplify,
        }

    def draw_path(self, gc: GraphicsContextBase, path: MplPath, transform: Transform, rgbFace: ArrayLike | None = None) -> None:
        fill = _face(rgbFace, gc)
        clip = fill is None
        style = self._style(gc, transform, fill, _rgba(gc.get_rgb()), gc.get_linewidth(), gc.get_dashes(),
                            bool(gc.get_antialiased()), "draw_path", bool(path.should_simplify and clip))
        self.calls.append((style, path))

    def draw_path_collection(
        self, gc: GraphicsContextBase, master_transform: Transform, paths: Sequence[MplPath], all_transforms: object,
        offsets: object, offset_trans: Transform, facecolors: object, edgecolors: object, linewidths: object,
        linestyles: object, antialiaseds: object, urls: object, offset_position: object,
        *, hatchcolors: object = None,
    ) -> None:
        dashes = _dash_list(linestyles)
        if gc.get_forced_alpha():
            raise UnsupportedLayoutError("path collection with a forced alpha is not supported")
        transforms = np.asarray(all_transforms, dtype=np.float64).reshape(-1, 3, 3)
        offset_xy = np.asarray(offsets, dtype=np.float64).reshape(-1, 2)
        faces = np.asarray(facecolors, dtype=np.float64).reshape(-1, 4)
        edges = np.asarray(edgecolors, dtype=np.float64).reshape(-1, 4)
        widths = np.asarray(linewidths, dtype=np.float64).ravel()
        aas = np.asarray(antialiaseds).ravel()
        if not paths or not (len(faces) or len(edges)):
            return  # Agg draws nothing.
        if len(transforms):
            raise UnsupportedLayoutError("per-path transforms are not supported")
        for name, rows in (("offsets", offset_xy), ("face colors", faces), ("edge colors", edges),
                           ("line widths", widths), ("antialiasing", aas)):
            _uniform(name, rows)
        if len({repr(d) for d in dashes}) > 1:
            raise UnsupportedLayoutError("per-path dashes differ inside one collection")
        # Path 0 of the expansion in recorder.py (Agg's _draw_path_collection_generic): every path has this style.
        transform: Transform = master_transform
        if len(offset_xy):
            xo, yo = offset_trans.transform(offset_xy[0])
            transform = transform + Affine2D().translate(float(xo), float(yo))
        fill = _rgba(faces[0]) if len(faces) else None
        if len(edges):
            stroke = _rgba(edges[0])
            linewidth = float(widths[0]) if len(widths) else gc.get_linewidth()
            dash = dashes[0] if dashes else gc.get_dashes()
        else:
            stroke, linewidth, dash = _rgba(gc.get_rgb()), 0.0, gc.get_dashes()
        aa = bool(aas[0]) if len(aas) else bool(gc.get_antialiased())
        style = self._style(gc, transform, fill, stroke, linewidth, dash, aa, "draw_path_collection", False)
        self.calls.append((style, list(paths)))


def _dash_list(linestyles: object) -> list[tuple[float | None, ArrayLike | None]]:
    """The (offset, on-off sequence) dash pairs Agg's draw_path_collection gets as linestyles."""
    if not isinstance(linestyles, (list, tuple)):
        raise UnsupportedLayoutError(f"linestyles of type {type(linestyles).__name__}")
    out: list[tuple[float | None, ArrayLike | None]] = []
    for item in linestyles:
        if not (isinstance(item, tuple) and len(item) == 2):
            raise UnsupportedLayoutError(f"linestyle {item!r} is not an (offset, dashes) pair")
        offset, seq = item
        out.append((None if offset is None else float(offset), None if seq is None else np.asarray(seq, dtype=np.float64)))
    return out


def _capture(renderer: _CaptureRenderer, artist: Artist) -> tuple[Json, MplPath | list[MplPath]] | None:
    """The one drawing call of an artist (None if it draws nothing)."""
    before = len(renderer.calls)
    artist.draw(renderer)
    calls = renderer.calls[before:]
    if len(calls) > 1:
        raise UnsupportedLayoutError(f"{type(artist).__name__} made {len(calls)} drawing calls")
    return calls[0] if calls else None


def _path_geometry(path: MplPath) -> Json:
    codes = None if path.codes is None else [int(c) for c in np.asarray(path.codes, dtype=np.uint8)]
    return {"kind": "path", "vertices": [[float(x), float(y)] for x, y in np.asarray(path.vertices, dtype=np.float64)],
            "codes": codes}


def build_layout(fig: Figure, bbox: Bbox, dpi: int, prepared: PreparedData, options: RenderOptions,
                 road_paths: list[tuple[str, MplPath]]) -> Json:
    """The layout of the figure as it is saved with bbox_inches=bbox at dpi (the figure is cropped meanwhile)."""
    if options.road_render != "combined":
        raise UnsupportedLayoutError("only --road-render combined is supported")
    if options.terrain_grid is not None or options.routes:
        raise UnsupportedLayoutError("--topo and --gpx are not supported")
    (ax,) = fig.axes
    width, height = int(fig.bbox.width), int(fig.bbox.height)
    renderer = _CaptureRenderer(width, height, float(fig.dpi))
    layers: list[Json] = []

    def add(label: str, artist: Artist, geometry: Json | None) -> None:
        """Capture the artist's drawing call; geometry None: the path it drew (a background patch)."""
        call = _capture(renderer, artist)
        if call is None:
            return
        style, paths = call
        if geometry is None:
            if not isinstance(paths, MplPath):
                raise UnsupportedLayoutError(f"{label} drawn as a collection")
            geometry = _path_geometry(paths)
        layers.append({"label": label, "geometry": geometry, **style})

    add("figure", fig.patch, None)
    if ax.axison and ax.get_frame_on():
        add("axes background", ax.patch, None)

    line_names = {float(layer["zorder"]): layer["name"] for layer in options.layers_config["line_layers"]}
    core_names = {z + 0.01: name for z, name in line_names.items()}
    # Axes.draw's order: children by zorder (a stable sort). Empty texts (the axes titles) draw nothing.
    map_artists = sorted((a for a in ax.get_children() if a.get_visible() and a is not ax.patch
                          and float(a.get_zorder()) < FIRST_NON_MAP_ZORDER
                          and not (isinstance(a, Text) and not a.get_text())), key=lambda a: float(a.get_zorder()))
    for artist in map_artists:
        if not isinstance(artist, Collection) or type(artist) not in (PathCollection, LineCollection):
            raise UnsupportedLayoutError(f"map artist {type(artist).__name__} (zorder {artist.get_zorder()}) is not supported")
        zorder = float(artist.get_zorder())
        artist_paths = artist.get_paths()
        polygon = next((n for n, p in prepared["polygons"].items() if p is not None and p is artist_paths), None)
        road = next((i for i, (_c, p) in enumerate(road_paths) if len(artist_paths) == 1 and artist_paths[0] is p), None)
        geometry: Json
        if isinstance(artist, PathCollection) and polygon is not None:
            label = polygon
            geometry = {"kind": "polygons", "layer": polygon}
        elif isinstance(artist, PathCollection) and road is not None:
            road_class = road_paths[road][0]
            label = f"roads {road_class}"
            geometry = {"kind": "roads", "road_class": ROAD_CLASSES.index(road_class), "twins": options.road_twins}
        elif isinstance(artist, LineCollection) and (zorder in line_names or zorder in core_names):
            name = line_names.get(zorder) or core_names[zorder]
            segments = prepared["lines"].get(name)
            if segments is None or len(segments) != len(artist_paths):
                raise UnsupportedLayoutError(f"line layer {name}: collection does not match the bundle")
            label = name if zorder in line_names else f"{name}-core"
            geometry = {"kind": "lines", "layer": name}
        else:
            raise UnsupportedLayoutError(f"{type(artist).__name__} at zorder {zorder} is not a known map layer")
        add(label, artist, geometry)
    return {
        "format": LAYOUT_FORMAT,
        "version": LAYOUT_VERSION,
        "width": width,
        "height": height,
        "dpi": float(fig.dpi),
        "crop_inches": [float(v) for v in bbox.extents],
        "layers": layers,
    }


def layout_at_save(fig: Figure, facecolor: str, bbox: Bbox, dpi: int, prepared: PreparedData, options: RenderOptions,
                   road_paths: list[tuple[str, MplPath]]) -> Json:
    """The figure state of savefig(format="raw", facecolor=..., bbox_inches=bbox, dpi=dpi) during its draw, then the layout."""
    with ExitStack() as stack:
        # As print_figure: the dpi and facecolor for the save, then the crop.
        stack.enter_context(cbook._setattr_cm(fig, dpi=dpi))
        # Figure._cm_set(facecolor=...) and (edgecolor=...): set, restore after.
        stack.callback(fig.set_facecolor, fig.get_facecolor())
        fig.set_facecolor(facecolor)
        edgecolor = matplotlib.rcParams["savefig.edgecolor"]
        if not cbook._str_equal(edgecolor, "auto"):
            stack.callback(fig.set_edgecolor, fig.get_edgecolor())
            fig.set_edgecolor(edgecolor)
        restore = adjust_bbox(fig, bbox, None, fig.canvas.fixed_dpi)
        stack.callback(restore)
        return build_layout(fig, bbox, dpi, prepared, options, road_paths)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--dryrun", action="store_true")
    parser.add_argument("cli_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    cli_args: list[str] = args.cli_args[1:] if args.cli_args[:1] == ["--"] else args.cli_args
    if not cli_args:
        parser.error("give the maptoposter CLI arguments after --")
    if any(a in ("--all-themes", "-f", "--format") for a in cli_args):
        parser.error("one theme and PNG output only (no --all-themes, -f/--format)")
    out: Path = args.out
    if args.dryrun:
        print(f"maptoposter {' '.join(cli_args)}")
        print(f"writes: {out}")
        return 0

    run = _Run()
    render_poster: Callable[[PreparedData, Theme, str, RenderOptions], None] = getattr(cli, "render_poster")
    combined_road_paths = roads._combined_road_paths

    def capture_load(key: str) -> PreparedData | None:
        run.bundle = cache._prepared_path(key)
        return load_prepared(key)

    def capture_store(key: str, prepared: PreparedData) -> None:
        store_prepared(key, prepared)
        run.bundle = cache._prepared_path(key)

    def capture_roads(coords: np.ndarray, offsets: np.ndarray, classes: np.ndarray, edges: np.ndarray) -> list[tuple[str, MplPath]]:
        paths = combined_road_paths(coords, offsets, classes, edges)
        run.road_paths.extend(paths)
        return paths

    def layout_render_poster(prepared: PreparedData, theme: Theme, output_file: str, options: RenderOptions) -> None:
        run.prepared, run.options = prepared, options
        render_poster(prepared, theme, output_file, options)

    def layout_save(fig: Figure, _output_file: str, facecolor: str, bbox: Bbox, dpi: int) -> None:
        if run.prepared is None or run.options is None:
            raise UnsupportedLayoutError("the poster was saved outside render_poster")
        run.layout = layout_at_save(fig, facecolor, bbox, dpi, run.prepared, run.options, run.road_paths)

    setattr(prepare_mod, "load_prepared", capture_load)
    setattr(prepare_mod, "store_prepared", capture_store)
    setattr(roads, "_combined_road_paths", capture_roads)
    setattr(cli, "render_poster", layout_render_poster)
    setattr(cli, "generate_output_filename", lambda *_a: str(out.with_suffix(".png")))
    setattr(png, "_save_png_rgb", layout_save)
    sys.argv = ["maptoposter", *cli_args]
    try:
        cli.main()
    except SystemExit as e:
        if e.code not in (0, None):
            print(f"maptoposter CLI failed (exit {e.code})", file=sys.stderr)
            return 1
    except UnsupportedLayoutError as e:
        print(f"unsupported poster: {e}", file=sys.stderr)
        return 1
    layout = run.layout
    if layout is None:
        print("the poster was not saved through the RGB PNG writer (opaque theme background needed)", file=sys.stderr)
        return 1
    bundle = run.bundle
    if bundle is None or not Path(bundle).exists():
        print("the prepared bundle was not written to the cache (failed layer fetch or cache write)", file=sys.stderr)
        return 1
    layout["bundle"] = bundle
    layout["cli_args"] = cli_args
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(layout, indent=1) + "\n")
    if args.verbose:
        print(f"canvas {layout['width']}x{layout['height']} at {layout['dpi']:g} dpi, bundle {bundle}")
        layers = layout["layers"]
        assert isinstance(layers, list)
        for layer in layers:
            geometry = layer["geometry"]
            print(f"  {layer['label']:<22} {geometry['kind']:<9} fill {layer['fill']} stroke {layer['stroke']} "
                  f"width {layer['stroke_width']:.4g} px")
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
