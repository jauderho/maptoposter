"""bench.py - offline timing of maptoposter stages on cached data.

Intended usage
--------------
This is a PROJECT script, not a standalone PEP 723 script: it imports
`maptoposter`, so it must run inside the project environment:

    uv run python scripts/bench.py --lat 45.4371908 --lon 12.3345898 --distance 2000

It deliberately has no PEP 723 block (that would make `uv run` ignore the
project env). The user's cache is never modified: its contents are copied to
a temp dir and CACHE_DIR is pointed there before the module is imported. A
raw street cache for the point must already exist: the street network
(streets_v1_*.pkl) or a legacy osmnx graph pickle (graph_*.pkl). The benchmark
never uses the network. Warm it by running the main CLI once with the same
--latitude/--longitude/-d (and the same width/height).

Network lookups are disabled in-process; feature layers with no cached
data (empty results are never cached) are treated as having no features.

Stages: module import (maptoposter.cli, as the CLI loads it), prepare_render_data (prepared bundles deleted each
rep), render_poster (PNG). Output: one JSON object on stdout; the module's
own prints are sent to stderr.

CLI switches
------------
--lat FLOAT        Latitude (required).
--lon FLOAT        Longitude (required).
--distance M       Same meaning as main CLI -d (default 18000).
--width IN         Poster width in inches (default 12).
--height IN        Poster height in inches (default 16).
--theme NAME       Theme name (default noir).
--reps N           Repetitions (default 3).
--cache-dir PATH   Source cache directory (default cache).
--out-dir PATH     Where PNGs go (default: fresh temp dir, removed at exit).
--json PATH        Also write the JSON result to PATH.
--street-cache S   Which raw street cache prepare uses: auto (default: the
                   street network if present, else the graph pickle, as the
                   CLI does), streets, or graph. The other one is removed
                   from the temp copy.
-v, --verbose      Per-rep timings to stderr.
--dryrun           Validate inputs and print the plan; copy/import/write nothing.

Exit codes: 0 ok, 2 bad input or cache not warmed.
"""

import argparse
import contextlib
import importlib
import importlib.metadata
import json
import os
import shutil
import socket
import statistics
import sys
import tempfile
import time
from pathlib import Path

PACKAGES = ("numpy", "pandas", "matplotlib", "shapely", "pyproj", "osmnx")


def log(verbose: bool, msg: str) -> None:
    if verbose:
        print(msg, file=sys.stderr)


def peak_rss_mb() -> float | None:
    # `resource` is Unix-only; a sys.platform check (unlike try/except) also
    # tells mypy to skip the Unix-only calls when it checks for Windows.
    if sys.platform == "win32":
        return None
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux KiB.
    return round(rss / (1024 * 1024 if sys.platform == "darwin" else 1024), 1)


def _no_network(*_a: object, **_k: object) -> list[tuple[int, int, int, str, tuple[str, int]]]:
    raise socket.gaierror("network disabled by bench.py")


def summarize(wall: list[float], cpu: list[float]) -> dict[str, float]:
    return {
        "wall_median": round(statistics.median(wall), 3),
        "wall_min": round(min(wall), 3),
        "cpu_median": round(statistics.median(cpu), 3),
        "cpu_min": round(min(cpu), 3),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Offline stage timings for maptoposter.")
    p.add_argument("--lat", type=float, required=True)
    p.add_argument("--lon", type=float, required=True)
    p.add_argument("--distance", type=float, default=18000)
    p.add_argument("--width", type=float, default=12)
    p.add_argument("--height", type=float, default=16)
    p.add_argument("--theme", default="noir")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--cache-dir", type=Path, default=Path("cache"))
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--json", type=Path, default=None, dest="json_out")
    p.add_argument("--street-cache", choices=("auto", "streets", "graph"), default="auto")
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--dryrun", action="store_true")
    args = p.parse_args(argv)
    v: bool = args.verbose
    args.cache_dir = args.cache_dir.resolve()  # against the caller's CWD, before chdir below
    if args.out_dir:
        args.out_dir = args.out_dir.resolve()
    if args.json_out:
        args.json_out = args.json_out.resolve()

    if args.reps < 1 or min(args.width, args.height, args.distance) <= 0:
        print("error: --reps, --width, --height and --distance must be positive", file=sys.stderr)
        return 2

    # Same formula as maptoposter.cli.main.
    dist = args.distance * (max(args.height, args.width) / min(args.height, args.width)) / 4
    # Same key formats as maptoposter.cache._streets_key / _graph_key.
    street_pkls = {
        "streets": f"streets_v1_{args.lat}_{args.lon}_{dist}.pkl",
        "graph": f"graph_{args.lat}_{args.lon}_{dist}.pkl",
    }
    present = [kind for kind, name in street_pkls.items() if (args.cache_dir / name).is_file()]
    source: str = args.street_cache
    if source == "auto":
        source = present[0] if present else "auto"
    if source not in present:
        wanted = [k for k in street_pkls if source in ("auto", k)]
        print(
            "error: raw street cache missing: " + " or ".join(str(args.cache_dir / street_pkls[k]) for k in wanted) + "\n"
            "Warm the cache by running the main CLI once with the same "
            "--latitude/--longitude/-d (and width/height).",
            file=sys.stderr,
        )
        return 2

    if args.dryrun:
        print(
            f"plan: copy {args.cache_dir} -> temp dir; compensated_dist={dist}\n"
            f"  stages: import, prepare_render_data, render_poster x {args.reps} reps\n"
            f"  theme={args.theme} size={args.width}x{args.height} out-dir={args.out_dir or '<temp>'}\n"
            f"  street cache={source} ({street_pkls[source]})\n"
            f"  json={args.json_out or '-'}; nothing written (dryrun)"
        )
        return 0

    tmp_root = Path(tempfile.mkdtemp(prefix="bench_"))
    try:
        cache_tmp = tmp_root / "cache"
        shutil.copytree(args.cache_dir, cache_tmp)
        for kind, name in street_pkls.items():
            if kind != source:
                (cache_tmp / name).unlink(missing_ok=True)
        out_dir: Path = args.out_dir if args.out_dir else tmp_root / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        os.environ["CACHE_DIR"] = str(cache_tmp)
        repo_root = Path(__file__).resolve().parent.parent
        os.chdir(repo_root)  # themes/, fonts/, layers.json are resolved relative to CWD
        sys.path.insert(0, str(repo_root))
        # Safety net: any lookup that slips past the cache-only patch fails at once.
        setattr(socket, "getaddrinfo", _no_network)  # noqa: B010 - a stub of another signature

        with contextlib.redirect_stdout(sys.stderr):
            w0, c0 = time.perf_counter(), time.process_time()
            importlib.import_module("maptoposter.cli")
            import_wall, import_cpu = time.perf_counter() - w0, time.process_time() - c0
            log(v, f"import: wall={import_wall:.3f}s cpu={import_cpu:.3f}s")
            pickle_cache = importlib.import_module("maptoposter.cache")
            osm = importlib.import_module("maptoposter.fetch.osm")

            def cached_only(pt: tuple[float, float], d: float, tags: dict[str, object], name: str) -> object:
                # Same key and cache reads as fetch_features; a miss means "no features", no network retry waits.
                return osm._cached_features(f"{name}_{pt[0]}_{pt[1]}_{d}_{'_'.join(tags)}", name)

            setattr(osm, "fetch_features", cached_only)  # noqa: B010 - a stub of another signature
            point = (args.lat, args.lon)
            layers = importlib.import_module("maptoposter.layers").load_layers_config()
            theme = importlib.import_module("maptoposter.themes").load_theme(args.theme)
            prepare_render_data = importlib.import_module("maptoposter.prepare").prepare_render_data
            render_poster = importlib.import_module("maptoposter.render.poster").render_poster
            options = importlib.import_module("maptoposter.options").RenderOptions(
                point, dist, "png", layers, width=args.width, height=args.height, city="Bench", country="Bench",
            )
            out_file = out_dir / "bench.png"
            prep: tuple[list[float], list[float]] = ([], [])
            rend: tuple[list[float], list[float]] = ([], [])
            for i in range(args.reps):
                for f in cache_tmp.glob(f"{pickle_cache.PREPARED_CACHE_VERSION}_*.mtpb"):
                    f.unlink()
                w0, c0 = time.perf_counter(), time.process_time()
                prepared = prepare_render_data(point, dist, layers)
                prep[0].append(time.perf_counter() - w0)
                prep[1].append(time.process_time() - c0)
                w0, c0 = time.perf_counter(), time.process_time()
                render_poster(prepared, theme, str(out_file), options)
                rend[0].append(time.perf_counter() - w0)
                rend[1].append(time.process_time() - c0)
                log(v, f"rep {i + 1}: prepare wall={prep[0][-1]:.3f}s cpu={prep[1][-1]:.3f}s; "
                       f"render wall={rend[0][-1]:.3f}s cpu={rend[1][-1]:.3f}s")

        result: dict[str, object] = {
            "python": sys.version.split()[0],
            "packages": {n: importlib.metadata.version(n) for n in PACKAGES},
            "inputs": {
                "lat": args.lat, "lon": args.lon, "distance": args.distance,
                "compensated_dist": dist, "width": args.width, "height": args.height,
                "theme": args.theme, "reps": args.reps, "street_cache": source,
            },
            "stages": {
                "import": {k: round(x, 3) for k, x in (
                    ("wall_median", import_wall), ("wall_min", import_wall),
                    ("cpu_median", import_cpu), ("cpu_min", import_cpu))},
                "prepare": summarize(*prep),
                "render": summarize(*rend),
            },
            "peak_rss_mb": peak_rss_mb(),
        }
        text = json.dumps(result, indent=2)
        print(text)
        if args.json_out:
            args.json_out.write_text(text + "\n")
        return 0
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
