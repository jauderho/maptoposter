"""bench_reference.py - Python reference timings of the spike cases, without recording.

Intended usage
--------------
A PROJECT script (no PEP 723 block, as scripts/bench.py): each run is a
fresh `python export_scene.py --time-only` process in the project environment.

    uv run --no-sync python maptoposter-rs/bench_reference.py --out /tmp/spike -v

Runs every case once per round, rounds interleaved (boston, tokyo, boston, ...),
after --warmup discarded rounds. Before each run it waits until the 1-minute
load average (`sysctl -n vm.loadavg` on macOS, /proc/loadavg on Linux) is
below --max-load. Measures per run: the whole process (wall; CPU = user + sys
of the child from wait4), and from inside it render_poster, the Agg draw
(savefig format="raw") and the PNG encode (the rest of _save_png_rgb), wall
and CPU. Writes OUT/<case>/reference.json: every run, the median of each
metric, whether the native extension was active, and the environment.

The cases run with the caller's environment (for an offline run: a warm
CACHE_DIR and a network block on PYTHONPATH).

CLI switches
------------
--out DIR          Output root (default /tmp/spike); OUT/<case>/reference.json.
--cases NAME...    Cases to run (default: all of CASES).
--rounds N         Measured rounds (default 7).
--warmup N         Discarded rounds first (default 1).
--max-load X       Wait while the 1-minute load average is at or above X (default 2.5).
-v, --verbose      Print each run.
--dryrun           Print the commands and exit; runs nothing.

Exit codes: 0 ok, 1 a run failed, 2 bad arguments.
"""

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

CASES: dict[str, list[str]] = {
    "boston": ["-c", "Boston", "-C", "USA", "-d", "8000", "-t", "noir"],
    "tokyo": ["-c", "Tokyo", "-C", "Japan", "-d", "18000", "-t", "noir", "-W", "12", "-H", "16"],
}
EXPORT = Path(__file__).resolve().parent / "export_scene.py"
LOAD_POLL_SECONDS = 5.0


def load_average() -> float:
    """The 1-minute load average."""
    if sys.platform == "darwin":
        out = subprocess.run(["sysctl", "-n", "vm.loadavg"], check=True, capture_output=True, text=True).stdout
        return float(out.strip("{} \n").split()[0])
    return os.getloadavg()[0]


def wait_for_load(max_load: float, verbose: bool) -> float:
    while (load := load_average()) >= max_load:
        if verbose:
            print(f"  load {load:.2f} >= {max_load}: waiting", file=sys.stderr)
        time.sleep(LOAD_POLL_SECONDS)
    return load


def run_case(cli_args: list[str], work: Path) -> dict[str, float | bool]:
    """One timed run in a fresh process: its timings, plus process wall and CPU."""
    timings_path = work / "timings.json"
    command = [sys.executable, str(EXPORT), "--time-only", "--timings-json", str(timings_path), "--out", str(work), "--", *cli_args]
    log_path = work / "stderr.log"
    with log_path.open("wb") as log:
        start = time.perf_counter()
        child = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=log)
        _, status, usage = os.wait4(child.pid, 0)
        wall = time.perf_counter() - start
    child.returncode = exit_code = os.waitstatus_to_exitcode(status)
    if exit_code != 0:
        raise RuntimeError(f"run failed (exit {exit_code}): {' '.join(command)}\n{log_path.read_text()[-2000:]}")
    result = json.loads(timings_path.read_text())
    timings: dict[str, float | bool] = dict(result["timings"])
    timings["process_wall"] = wall
    timings["process_cpu"] = usage.ru_utime + usage.ru_stime
    timings["native"] = bool(result["native"])
    return timings


METRICS = (
    "process_wall", "process_cpu", "render_poster_wall", "render_poster_cpu",
    "agg_draw_wall", "agg_draw_cpu", "png_encode_wall", "png_encode_cpu",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("/tmp/spike"))
    parser.add_argument("--cases", nargs="+", choices=sorted(CASES), default=list(CASES))
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--max-load", type=float, default=2.5)
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--dryrun", action="store_true")
    args = parser.parse_args()
    if args.rounds < 1 or args.warmup < 0:
        parser.error("--rounds must be at least 1, --warmup at least 0")
    if args.dryrun:
        for case in args.cases:
            print(f"{case}: {sys.executable} {EXPORT} --time-only ... -- {' '.join(CASES[case])} -> {args.out / case / 'reference.json'}")
        return 0

    runs: dict[str, list[dict[str, float | bool]]] = {case: [] for case in args.cases}
    loads: dict[str, list[float]] = {case: [] for case in args.cases}
    with tempfile.TemporaryDirectory(prefix="spike-bench-") as tmp:
        for round_index in range(args.warmup + args.rounds):
            warm = round_index < args.warmup
            for case in args.cases:
                load = wait_for_load(args.max_load, args.verbose)
                work = Path(tmp) / case
                work.mkdir(exist_ok=True)
                try:
                    timings = run_case(CASES[case], work)
                except RuntimeError as e:
                    print(e, file=sys.stderr)
                    return 1
                if args.verbose:
                    label = "warmup" if warm else f"round {round_index - args.warmup + 1}"
                    print(f"{case} {label}: load {load:.2f}  " + "  ".join(f"{m} {float(timings[m]):.3f}" for m in METRICS), file=sys.stderr)
                if not warm:
                    runs[case].append(timings)
                    loads[case].append(load)

    for case in args.cases:
        medians = {m: statistics.median(float(r[m]) for r in runs[case]) for m in METRICS}
        native = {bool(r["native"]) for r in runs[case]}
        report = {
            "case": case,
            "cli_args": CASES[case],
            "rounds": args.rounds,
            "warmup": args.warmup,
            "interleaved_with": args.cases,
            "max_load": args.max_load,
            "load_before_runs": loads[case],
            "native_extension": native.pop() if len(native) == 1 else "mixed",
            "median_seconds": medians,
            "runs": runs[case],
            "notes": "process_*: the whole CLI process (wall; CPU = user + sys from wait4). agg_draw: savefig(format='raw'). "
                     "png_encode: _save_png_rgb minus agg_draw. render_poster includes both. No recording.",
            "python": sys.version,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "env": {k: os.environ.get(k) for k in ("CACHE_DIR", "PYTHONPATH", "MAPTOPOSTER_NATIVE")},
        }
        out = args.out / case
        out.mkdir(parents=True, exist_ok=True)
        (out / "reference.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"{case}: " + "  ".join(f"{m} {v:.3f}" for m, v in medians.items()) + f"  native {report['native_extension']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
