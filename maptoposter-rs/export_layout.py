"""export_layout.py - write the layout (LAYOUT.md) and extra records of a poster for `mtp-render from-bundle`.

Intended usage
--------------
A PROJECT script, not a standalone PEP 723 script: it imports `maptoposter`
and runs its CLI in-process, so it runs in the project environment:

    uv run --no-sync python maptoposter-rs/export_layout.py --out /tmp/boston.layout.json \\
        --extras /tmp/boston.extras.bin -v -- -c Boston -C USA -d 8000 -t noir

Everything after `--` goes to the maptoposter CLI unchanged. One theme and
PNG output; the poster must be one the native renderer draws
(render.native_poster.ineligible_reason: opaque theme background, a
cached prepared bundle; either --road-render). The
script does not use the network itself; for an offline run use a warm
CACHE_DIR (and a network block). It writes no poster.

How it works: the CLI runs as usual, with the native renderer's capture
(render.native_poster: the layout of the map layers and the extra records
with their places between them, as the poster's own savefig draws them). In place of the
native render, this script writes the layout JSON (plus the bundle file and
the CLI arguments, information only) and the extra records (a FORMAT.md
scene). `mtp-render from-bundle BUNDLE LAYOUT EXTRAS OUT.png` renders them;
the PNG is the one maptoposter writes with the native extension.

CLI switches
------------
--out PATH            Output layout JSON file.
--extras PATH         Output extra records file (FORMAT.md scene); optional.
-v, --verbose         Print the layers (label, geometry, colors, width).
--dryrun              Print the plan (output files, CLI arguments) and exit; writes nothing.
-- ARGS...            The maptoposter CLI arguments.

Exit codes: 0 ok, 2 bad arguments, 1 CLI failure or an unsupported poster.
"""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from maptoposter import cli
from maptoposter.render import native_poster


@dataclass(slots=True)
class _Written:
    """What the stand-in of the native render received."""

    bundle: str = ""
    layout: dict[str, object] | None = None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--extras", type=Path)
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
    extras_out: Path | None = args.extras
    if args.dryrun:
        print(f"maptoposter {' '.join(cli_args)}")
        print(f"writes: {out}" + (f", {extras_out}" if extras_out else ""))
        return 0

    written = _Written()

    def write_instead_of_render(
        bundle_path: str, layout_json: str, extras: bytes, _out_path: str, _software: bytes | None, _threads: int,
        _png_threads: int,
    ) -> None:
        layout = json.loads(layout_json)
        layout["cli_args"] = cli_args
        # The PNG tEXt chunk of maptoposter's writer, for `mtp-render from-bundle` (information for the layout).
        if _software is not None:
            layout["png_software"] = _software.decode("latin-1")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(layout, indent=1) + "\n")
        if extras_out is not None:
            extras_out.parent.mkdir(parents=True, exist_ok=True)
            extras_out.write_bytes(extras)
        written.bundle, written.layout = bundle_path, layout

    # The one hook: the native render (and its eligibility check) see this stand-in.
    setattr(native_poster, "_native_render_poster_png", lambda: write_instead_of_render)  # noqa: B010 - replaces a module function with a stub of another type
    sys.argv = ["maptoposter", *cli_args]
    try:
        cli.main()
    except SystemExit as e:
        if e.code not in (0, None):
            print(f"maptoposter CLI failed (exit {e.code})", file=sys.stderr)
            return 1
    layout = written.layout
    if layout is None:
        print("the native renderer does not draw this poster (run with -v and the CLI's -v for the reason)", file=sys.stderr)
        return 1
    if args.verbose:
        print(f"canvas {layout['width']}x{layout['height']} at {layout['dpi']:g} dpi, bundle {written.bundle}")
        layers = layout["layers"]
        assert isinstance(layers, list)
        for layer in layers:
            geometry = layer["geometry"]
            print(f"  {layer['label']:<22} {geometry['kind']:<9} fill {layer['fill']} stroke {layer['stroke']} "
                  f"width {layer['stroke_width']:.4g} px")
        print(f"wrote {out}" + (f" and {extras_out}" if extras_out else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
