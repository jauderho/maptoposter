#!/usr/bin/env bash
# importtime.sh - median import time of create_map_poster.py, in milliseconds.
#
# Usage:
#   scripts/importtime.sh [-n N] [-p PYTHON] [-r DIR] [-v]
#
# Runs `PYTHON -X importtime create_map_poster.py --list-themes` N times in DIR.
# That command imports the module (the whole render path's top-level imports)
# and lists the themes: no network, no cache write (CACHE_DIR is a temp dir).
#
# How the number is computed: python -X importtime writes one line per import
# to stderr: "import time: SELF_us | CUMULATIVE_us | NAME", where NAME is
# indented by two spaces per nesting level. Lines with NAME at level one (two
# spaces, no more) are the top-level imports of the script. Their cumulative
# columns already include the nested imports, so the total of one run is the
# sum of the cumulative column over those lines. The result is the median of
# the N totals (mean of the two middle values when N is even), in ms, printed
# with one decimal.
#
# Switches:
#   -n N        Number of runs (default 7, integer >= 1).
#   -p PATH     Python executable (default .venv/bin/python, relative to DIR).
#   -r DIR      Repo directory to run in (default .).
#   -v          Verbose: print the total of every run to stderr.
#   --verbose   Same as -v.
#   -h, --help  Show this help.
#
# Output: one line on stdout: "median import time: X.X ms (n=N)".
# Works with bash 3.2 (macOS) and Linux.

set -euo pipefail

runs=7
python=".venv/bin/python"
repo="."
verbose=0

usage() {
	sed -n '2,/^$/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

die() {
	echo "importtime.sh: $*" >&2
	exit 2
}

while [[ $# -gt 0 ]]; do
	case "$1" in
	-n)
		[[ $# -ge 2 ]] || die "-n needs a value"
		runs="$2"
		shift 2
		;;
	-p)
		[[ $# -ge 2 ]] || die "-p needs a value"
		python="$2"
		shift 2
		;;
	-r)
		[[ $# -ge 2 ]] || die "-r needs a value"
		repo="$2"
		shift 2
		;;
	-v | --verbose)
		verbose=1
		shift
		;;
	-h | --help)
		usage
		exit 0
		;;
	*)
		die "unknown argument: $1"
		;;
	esac
done

[[ "$runs" =~ ^[1-9][0-9]*$ ]] || die "-n must be a positive integer"
[[ -d "$repo" ]] || die "no such directory: $repo"
repo="$(cd "$repo" && pwd)"
# A relative python path is relative to the repo dir.
if [[ "$python" != /* && "$python" == */* ]]; then
	python="$repo/$python"
fi
[[ -x "$python" ]] || command -v "$python" >/dev/null 2>&1 || die "python not found: $python"
[[ -f "$repo/create_map_poster.py" ]] || die "create_map_poster.py not found in $repo"

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

totals_file="$work/totals"
: >"$totals_file"

i=0
while [[ "$i" -lt "$runs" ]]; do
	i=$((i + 1))
	log="$work/importtime.$i"
	(cd "$repo" && CACHE_DIR="$work/cache" "$python" -X importtime create_map_poster.py --list-themes >/dev/null 2>"$log")
	total_us="$(awk -F'|' '
		/^import time:/ && $3 ~ /^ [^ ]/ { sum += $2 }
		END { printf "%d\n", sum }
	' "$log")"
	[[ "$total_us" -gt 0 ]] || die "no import time lines in run $i"
	echo "$total_us" >>"$totals_file"
	if [[ "$verbose" -eq 1 ]]; then
		echo "run $i: $total_us us" >&2
	fi
done

sort -n "$totals_file" | awk -v n="$runs" '
	{ v[NR] = $1 }
	END {
		if (n % 2 == 1) m = v[(n + 1) / 2]
		else m = (v[n / 2] + v[n / 2 + 1]) / 2
		printf "median import time: %.1f ms (n=%d)\n", m / 1000, n
	}
'
