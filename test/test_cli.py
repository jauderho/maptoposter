"""Offline tests for the CLI: --dryrun, --verbose and the default stdout format.

Each test runs the real __main__ block through runpy in a scratch working
directory (copies, not symlinks, of themes/fonts/layers.json) with its own
CACHE_DIR, so nothing under the repository is read-modify-written.
"""

import hashlib
import importlib.util
import json
import os
import pickle
import re
import runpy
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox
import pytest
from osmnx._errors import InsufficientResponseError
from street_fixture import install_fake_download

from maptoposter import cli, config

REPO_ROOT = Path(__file__).resolve().parent.parent
POINT = (45.4371908, 12.3345898)
TIMESTAMP = re.compile(r"\d{8}_\d{6}")
# The program prints OS-native paths (backslashes on Windows).
POSTERS_PREFIX = os.path.join("posters", "venice_")
NOIR_POSTER = os.path.join("posters", "venice_noir_TS.png")


def _no_sleep(_seconds: float) -> None:
    return None


class _Env:
    """Scratch working directory plus a runner for the script's __main__ block."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.work = tmp_path / "work"
        self.work.mkdir()
        for name in ("themes", "fonts"):
            shutil.copytree(REPO_ROOT / name, self.work / name)
        shutil.copyfile(REPO_ROOT / "layers.json", self.work / "layers.json")
        self.cache = tmp_path / "cache"
        self.monkeypatch = monkeypatch
        monkeypatch.setenv("CACHE_DIR", str(self.cache))
        monkeypatch.setattr(config, "CACHE_DIR", self.cache)
        monkeypatch.chdir(self.work)
        monkeypatch.setattr(time, "sleep", _no_sleep)

    def cache_coordinates(self) -> None:
        self.cache.mkdir(exist_ok=True)
        (self.cache / "coords_venice_italy.pkl").write_bytes(pickle.dumps(POINT))

    def forbid_network(self) -> None:
        def refuse(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("network access attempted")

        self.monkeypatch.setattr(socket, "getaddrinfo", refuse)
        self.monkeypatch.setattr(socket, "create_connection", refuse)

    def fake_osm(self) -> None:
        """Replay the Venice Overpass street response; no feature layers."""
        install_fake_download(self.monkeypatch)

        def graph_from_point(_point: tuple[float, float], **_kwargs: Any) -> nx.MultiDiGraph:
            raise AssertionError("the street network builder must be used, not ox.graph_from_point")

        def features_from_point(_point: tuple[float, float], tags: dict[str, Any], dist: float) -> gpd.GeoDataFrame:
            raise InsufficientResponseError("No matching features. Check query location, tags, and log.")

        self.monkeypatch.setattr(ox, "graph_from_point", graph_from_point)
        self.monkeypatch.setattr(ox, "features_from_point", features_from_point)

    def run(self, *args: str) -> int:
        self.monkeypatch.setattr(sys, "argv", ["create_map_poster.py", *args])
        try:
            runpy.run_path(str(REPO_ROOT / "create_map_poster.py"), run_name="__main__")
        except SystemExit as exit_info:
            return int(exit_info.code or 0)
        return 0

    def snapshot(self) -> set[str]:
        return {str(p.relative_to(self.work.parent)) for p in self.work.parent.rglob("*")}


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Env:
    return _Env(tmp_path, monkeypatch)


@pytest.mark.parametrize(
    ("option", "value"),
    [
        *((option, value) for option in ("-W", "-H") for value in ("0", "-5", "nan", "inf", "wide")),
        *(("-d", value) for value in ("0", "-5", "1.5", "far")),
        *((option, value) for option in ("-lat", "-long") for value in ("abc", "nan", "181", "-181")),
        ("-lat", "90.1"),
        # Too many numbers: lat_lon_parser raises TypeError, not ValueError.
        ("-lat", "1 2 3 4 5"),
    ],
)
def test_bad_size_distance_or_coordinate_is_a_usage_error(
    env: _Env, capsys: pytest.CaptureFixture[str], option: str, value: str
) -> None:
    env.forbid_network()
    before = env.snapshot()

    code = env.run("-c", "Venice", "-C", "Italy", "-lat", "45", "-long", "12", option, value)

    captured = capsys.readouterr()
    assert code == 2
    names = {"-W": "--width", "-H": "--height", "-d": "--distance", "-lat": "--latitude", "-long": "--longitude"}
    assert f"argument {names[option]}/" in captured.err
    assert repr(value) in captured.err
    assert "Traceback" not in captured.err
    assert env.snapshot() == before


@pytest.mark.parametrize(
    ("latitude", "longitude", "expected"),
    [
        ("0", "0", "0.0, 0.0"),
        ("-90", "180", "-90.0, 180.0"),
        ("33.5 S", "70°30'W", "-33.5, -70.5"),
    ],
)
def test_coordinates_at_zero_at_the_limits_and_with_letters(
    env: _Env, capsys: pytest.CaptureFixture[str], latitude: str, longitude: str, expected: str
) -> None:
    env.forbid_network()
    assert env.run("-c", "X", "-C", "Y", "-lat", latitude, "-long", longitude, "--dryrun") == 0
    assert expected in capsys.readouterr().out


def test_empty_coordinates_use_the_city(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    env.cache_coordinates()
    env.forbid_network()
    assert env.run("-c", "Venice", "-C", "Italy", "-lat", "", "-long", "", "--dryrun") == 0
    assert str(POINT[0]) in capsys.readouterr().out


def test_dryrun_with_cached_coordinates_writes_nothing(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    env.cache_coordinates()
    env.forbid_network()
    before = env.snapshot()

    code = env.run("-c", "Venice", "-C", "Italy", "-d", "2000", "-t", "noir", "--dryrun")

    out = capsys.readouterr().out
    assert code == 0
    assert "Dry run" in out
    assert f"Coordinates: {POINT[0]}, {POINT[1]}" in out
    assert "Prepared bundle: missing (prepared_v5)" in out
    assert f"_{POINT[0]}_{POINT[1]}_" not in out, "no cache key (it has the coordinates) in the log"
    assert "Would fetch (network): street network" in out
    assert os.path.join("posters", "venice_noir_") in out
    assert not (env.work / "posters").exists()
    assert env.snapshot() == before


def test_python_dash_m_runs_the_cli(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    """python -m maptoposter runs maptoposter.cli.main with the same output as the shim."""
    env.cache_coordinates()
    env.forbid_network()
    args = ["-c", "Venice", "-C", "Italy", "-d", "2000", "-t", "noir", "--dryrun"]
    assert env.run(*args) == 0
    shim_out = capsys.readouterr().out

    env.monkeypatch.setattr(sys, "argv", ["maptoposter", *args])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("maptoposter", run_name="__main__")

    assert exit_info.value.code in (None, 0)
    assert capsys.readouterr().out == shim_out
    assert "Dry run" in shim_out


def test_dryrun_reports_the_overpass_endpoint_order(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    env.cache_coordinates()
    env.forbid_network()
    env.monkeypatch.delenv("OVERPASS_CH_TOKEN", raising=False)

    assert env.run("-c", "Venice", "-C", "Italy", "-d", "2000", "--dryrun") == 0
    assert (
        "Overpass endpoints: overpass-api.de/api, ovp.dresel.systems/api (Europe), overpass.private.coffee/api; "
        "skipped: api.overpass.ch/v1 (OVERPASS_CH_TOKEN not set)\n"
    ) in capsys.readouterr().out

    token = "tok-cli-SECRET-987"
    (env.work / ".env").write_text(f"OVERPASS_CH_TOKEN='{token}'\n", encoding="utf-8")
    before = env.snapshot()
    args = ("-c", "Venice", "-C", "Italy", "-d", "2000", "--dryrun", "--verbose")
    assert env.run(*args, "--overpass-url", "https://example.test/api/interpreter") == 0
    out = capsys.readouterr().out
    assert (
        "Overpass endpoints: example.test/api, ovp.dresel.systems/api (Europe), overpass.private.coffee/api, "
        "api.overpass.ch/v1 (token from .env)\n"
    ) in out
    assert token not in out
    assert env.snapshot() == before

    assert env.run(*args) == 0, "the override does not outlive its run"
    assert "Overpass endpoints: overpass-api.de/api," in capsys.readouterr().out


def test_dryrun_reports_postpass_opt_in(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    env.cache_coordinates()
    env.forbid_network()
    env.monkeypatch.delenv("MAPTOPOSTER_POSTPASS", raising=False)
    args = ("-c", "Venice", "-C", "Italy", "-d", "2000", "--dryrun")

    assert env.run(*args) == 0
    assert "Postpass: off (opt-in: --postpass or MAPTOPOSTER_POSTPASS=1)\n" in capsys.readouterr().out
    assert env.run(*args, "--postpass") == 0
    on = "Postpass: on, last fallback after the Overpass endpoints: postpass.geofabrik.de/api/interpreter (one request at a time)\n"
    assert on in capsys.readouterr().out
    assert env.run(*args, "--postpass-url", "https://pp.example.test/api/interpreter") == 0
    assert "Postpass: off" in capsys.readouterr().out, "--postpass-url alone does not enable it"
    env.monkeypatch.setenv("MAPTOPOSTER_POSTPASS", "1")
    assert env.run(*args, "--postpass-url", "https://pp.example.test/api/interpreter") == 0
    assert "Postpass: on, last fallback after the Overpass endpoints: pp.example.test/api/interpreter" in capsys.readouterr().out
    assert env.run("-c", "Venice", "-C", "Italy", "--dryrun", "--postpass-url", "nope") == 2


def test_invalid_overpass_url_is_a_usage_error(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    assert env.run("-c", "Venice", "-C", "Italy", "--dryrun", "--overpass-url", "ftp://example.test") == 2
    assert "--overpass-url" in capsys.readouterr().err


def test_dryrun_without_cached_coordinates_does_not_geocode(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    env.forbid_network()
    before = env.snapshot()

    code = env.run("-c", "Venice", "-C", "Italy", "--all-themes", "--dryrun")

    out = capsys.readouterr().out
    assert code == 0
    assert "would be geocoded" in out
    assert out.count(POSTERS_PREFIX) == len(list((env.work / "themes").glob("*.json")))
    assert not (env.work / "posters").exists()
    assert not env.cache.exists()
    assert env.snapshot() == before


def test_dryrun_with_explicit_coordinates_skips_geocoding_and_validates(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    env.forbid_network()

    code = env.run("-c", "Venice", "-C", "Italy", "-lat", str(POINT[0]), "-long", str(POINT[1]), "--dryrun")

    assert code == 0
    assert "geocoded" not in capsys.readouterr().out
    assert env.run("-c", "Venice", "-C", "Italy", "-t", "no_such_theme", "--dryrun") == 1
    assert not (env.work / "posters").exists()
    assert not env.cache.exists()


def test_verbose_emits_debug_lines_and_default_does_not(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    env.cache_coordinates()
    env.fake_osm()
    args = ("-c", "Venice", "-C", "Italy", "-d", "2000", "-t", "noir", "-W", "1", "-H", "1")

    assert env.run(*args, "--verbose") == 0
    verbose_out = capsys.readouterr().out
    for expected in (
        "cache hit: coords",
        "Coordinate source: cache",
        "Distance: requested 2000 m, compensated fetch radius",
        "Layers config hash:",
        "cache miss: streets_v1",
        "cache miss: graph",
        "cache miss: prepared_v5",
        "cache miss: feature layer",
        "Fetch stage took",
        "Prepare stage took",
        "CRS: EPSG:",
        "Road segments:",
        "Render stage took",
    ):
        assert expected in verbose_out, expected
    cache_lines = [ln for ln in verbose_out.splitlines() if "cache hit" in ln or "cache miss" in ln]
    assert cache_lines
    assert not any(str(POINT[0]) in ln or str(POINT[1]) in ln for ln in cache_lines)

    assert env.run(*args) == 0
    quiet_out = capsys.readouterr().out
    assert "cache hit" not in quiet_out
    assert "took" not in quiet_out
    assert "CRS:" not in quiet_out


def test_default_stdout_for_cached_render_is_stable(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    """Recorded from the print()-based CLI before the switch to logging."""
    env.cache_coordinates()
    env.fake_osm()
    args = ("-c", "Venice", "-C", "Italy", "-d", "2000", "-t", "noir", "-W", "1", "-H", "1")
    assert env.run(*args) == 0  # builds the prepared bundle
    capsys.readouterr()

    assert env.run(*args) == 0  # warm: cached coordinates + cached prepared bundle

    out = TIMESTAMP.sub("TS", capsys.readouterr().out)
    assert out == (
        "==================================================\n"
        "City Map Poster Generator\n"
        "==================================================\n"
        "✓ Using cached coordinates for Venice, Italy\n"
        "\n"
        "Generating map for Venice, Italy...\n"
        "✓ Using cached prepared render data\n"
        "✓ Loaded theme: Noir\n"
        "  Pure black background with white/gray roads - modern gallery aesthetic\n"
        "Rendering 'Noir' poster for Venice, Italy...\n"
        f"Saving to {NOIR_POSTER}...\n"
        f"✓ Done! Poster saved as {NOIR_POSTER}\n"
        "\n"
        "==================================================\n"
        "✓ Poster generation complete!\n"
        "==================================================\n"
    )


def test_list_themes_output_format(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    assert env.run("--list-themes") == 0
    out = capsys.readouterr().out
    assert out.startswith("\nAvailable Themes:\n" + "-" * 60 + "\n  autumn\n")
    assert "  noir\n    Noir\n    Pure black background with white/gray roads - modern gallery aesthetic\n\n" in out


def test_dryrun_counts_a_legacy_graph_pickle_as_cached_streets(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    env.cache_coordinates()
    env.forbid_network()
    dist = 2000 * (16 / 12) / 4  # compensated, as the __main__ block computes it
    (env.cache / f"graph_{POINT[0]}_{POINT[1]}_{dist}.pkl").write_bytes(b"")
    before = env.snapshot()

    assert env.run("-c", "Venice", "-C", "Italy", "-d", "2000", "-t", "noir", "--dryrun", "--verbose") == 0

    out = capsys.readouterr().out
    assert "street network cached" in out
    assert "Street network cache: graph" in out
    assert "Would fetch (network): street network" not in out
    assert not any(str(POINT[0]) in ln for ln in out.splitlines() if "Street network cache" in ln)
    assert env.snapshot() == before


def test_dryrun_counts_feature_layer_files_and_pickles_as_cached(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    env.cache_coordinates()
    env.fake_osm()
    args = ("-c", "Venice", "-C", "Italy", "-d", "2000", "-t", "noir", "-W", "1", "-H", "1")
    assert env.run(*args) == 0  # caches the street network and every feature layer as a file
    (bundle,) = env.cache.glob("prepared_v5_*.mtpb")
    bundle.unlink()
    water = next(env.cache.glob("water_*.features_v1.mtpf"))
    water.rename(water.with_name(water.name.replace(".features_v1.mtpf", ".pkl")))  # as an older version cached it
    (next(env.cache.glob("rail_*.features_v1.mtpf"))).unlink()
    capsys.readouterr()
    env.forbid_network()

    assert env.run(*args, "--dryrun") == 0

    out = capsys.readouterr().out
    assert "street network cached, water cached, farmland cached" in out
    assert "rail missing" in out
    assert "Would fetch (network): rail" in out


@pytest.mark.parametrize(("extra", "expected"), [((), "combined"), (("--road-render", "separate"), "separate")])
def test_dryrun_reports_road_render(
    env: _Env, capsys: pytest.CaptureFixture[str], extra: tuple[str, ...], expected: str
) -> None:
    env.cache_coordinates()
    env.forbid_network()

    assert env.run("-c", "Venice", "-C", "Italy", "-t", "noir", "--dryrun", *extra) == 0

    assert f"Road render: {expected}\n" in capsys.readouterr().out


def test_road_render_rejects_unknown_mode(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    assert env.run("-c", "Venice", "-C", "Italy", "--road-render", "fast", "--dryrun") == 2
    assert "--road-render" in capsys.readouterr().err


def test_road_render_combined_cli_render(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    """The flag reaches render_poster: combined and separate give different posters."""
    env.cache_coordinates()
    env.fake_osm()
    args = ("-c", "Venice", "-C", "Italy", "-d", "2000", "-t", "noir", "-W", "1", "-H", "1")
    posters: dict[str, bytes] = {}
    for mode in ("separate", "combined"):
        assert env.run(*args, "--road-render", mode) == 0
        (poster,) = (env.work / "posters").glob("*.png")
        posters[mode] = poster.read_bytes()
        poster.unlink()
    capsys.readouterr()
    assert posters["separate"] != posters["combined"]


@pytest.mark.parametrize(("extra", "expected"), [((), "drop"), (("--road-twins", "keep"), "keep")])
def test_dryrun_reports_road_twins(
    env: _Env, capsys: pytest.CaptureFixture[str], extra: tuple[str, ...], expected: str
) -> None:
    env.cache_coordinates()
    env.forbid_network()

    assert env.run("-c", "Venice", "-C", "Italy", "-t", "noir", "--dryrun", *extra) == 0

    assert f"Road twins: {expected}\n" in capsys.readouterr().out


def test_road_twins_rejects_unknown_mode(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    assert env.run("-c", "Venice", "-C", "Italy", "--road-twins", "merge", "--dryrun") == 2
    assert "--road-twins" in capsys.readouterr().err


def test_road_twins_drop_cli_render(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    """The flag reaches render_poster: drop and keep give different posters; drop is the default."""
    env.cache_coordinates()
    env.fake_osm()
    args = ("-c", "Venice", "-C", "Italy", "-d", "2000", "-t", "noir", "-W", "1", "-H", "1")
    posters: dict[str, bytes] = {}
    for name, extra in (("default", ()), ("keep", ("--road-twins", "keep")), ("drop", ("--road-twins", "drop"))):
        assert env.run(*args, *extra) == 0
        (poster,) = (env.work / "posters").glob("*.png")
        posters[name] = poster.read_bytes()
        poster.unlink()
    capsys.readouterr()
    assert posters["default"] == posters["drop"]
    assert posters["drop"] != posters["keep"]


def test_dryrun_reports_no_text(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    env.cache_coordinates()
    env.forbid_network()

    assert env.run("-c", "Venice", "-C", "Italy", "-t", "noir", "--dryrun") == 0
    assert "No text: no\n" in capsys.readouterr().out
    assert env.run("-c", "Venice", "-C", "Italy", "-t", "noir", "--dryrun", "--no-text") == 0
    assert "No text: yes (attribution only)\n" in capsys.readouterr().out


def test_no_text_cli_render(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    """The flag reaches render_poster, and the default poster is unchanged."""
    env.cache_coordinates()
    env.fake_osm()
    args = ("-c", "Venice", "-C", "Italy", "-d", "2000", "-t", "noir", "-W", "1", "-H", "1")
    posters: dict[str, bytes] = {}
    for name, extra in (("default", ()), ("no_text", ("--no-text",))):
        assert env.run(*args, *extra) == 0
        (poster,) = (env.work / "posters").glob("*.png")
        posters[name] = poster.read_bytes()
        poster.unlink()
    capsys.readouterr()
    assert posters["default"] != posters["no_text"]


def test_no_text_all_themes_cli_render(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    """The flag reaches the --all-themes workers: every poster differs from its default."""
    env.cache_coordinates()
    env.fake_osm()
    args = ("-c", "Venice", "-C", "Italy", "-d", "2000", "-W", "1", "-H", "1")
    assert env.run(*args, "-t", "noir") == 0  # builds the prepared bundle, so the workers can load it
    for poster in (env.work / "posters").glob("*.png"):
        poster.unlink()
    posters: dict[str, dict[str, bytes]] = {}
    for name, extra in (("default", ()), ("no_text", ("--no-text",))):
        assert env.run(*args, "--all-themes", *extra) == 0
        files = sorted((env.work / "posters").glob("*.png"))
        posters[name] = {re.sub(TIMESTAMP, "TS", f.name): f.read_bytes() for f in files}
        for f in files:
            f.unlink()
    out = capsys.readouterr().out
    assert "in parallel" in out
    assert len(posters["default"]) > 1
    assert posters["default"].keys() == posters["no_text"].keys()
    assert all(posters["default"][k] != posters["no_text"][k] for k in posters["default"])


def test_svg_layers_needs_svg_format(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    assert env.run("-c", "Venice", "-C", "Italy", "--svg-layers", "--dryrun") == 2
    assert "--svg-layers needs --format svg" in capsys.readouterr().err
    assert env.run("-c", "Venice", "-C", "Italy", "-f", "pdf", "--svg-layers", "--dryrun") == 2
    capsys.readouterr()


def test_svg_layers_cli_render(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    """The flag reaches render_poster: the SVG has Inkscape road layers only with --svg-layers."""
    env.cache_coordinates()
    env.fake_osm()
    args = ("-c", "Venice", "-C", "Italy", "-d", "2000", "-t", "noir", "-W", "1", "-H", "1", "-f", "svg")
    posters: dict[str, str] = {}
    for name, extra in (("plain", ()), ("layers", ("--svg-layers",))):
        assert env.run(*args, *extra) == 0
        (poster,) = (env.work / "posters").glob("*.svg")
        posters[name] = poster.read_text(encoding="utf-8")
        poster.unlink()
    capsys.readouterr()
    assert "inkscape:groupmode" not in posters["plain"]
    assert 'inkscape:groupmode="layer"' in posters["layers"]
    assert re.search(r'<g id="roads-[a-z]+" inkscape:groupmode="layer" inkscape:label="Roads: [a-z]+"', posters["layers"])


def _gpx_track(lon_step: float) -> str:
    """GPX 1.1 track of two points, a diagonal through the map center."""
    return (
        '<?xml version="1.0"?><gpx version="1.1" xmlns="http://www.topografix.com/GPX/1/1"><trk><trkseg>'
        f'<trkpt lat="{POINT[0] - 0.002}" lon="{POINT[1] - lon_step}"/><trkpt lat="{POINT[0] + 0.002}" lon="{POINT[1] + lon_step}"/>'
        "</trkseg></trk></gpx>"
    )


def test_gpx_twice_reaches_render(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    """Both --gpx files are parsed, reported by --dryrun and drawn."""
    env.cache_coordinates()
    env.fake_osm()
    (env.work / "a.gpx").write_text(_gpx_track(0.002), encoding="utf-8")
    (env.work / "b.gpx").write_text(_gpx_track(-0.002), encoding="utf-8")
    args = ("-c", "Venice", "-C", "Italy", "-d", "2000", "-t", "noir", "-W", "1", "-H", "1")
    gpx = ("--gpx", "a.gpx", "--gpx", "b.gpx")

    assert env.run(*args, *gpx, "--dryrun") == 0
    out = capsys.readouterr().out
    assert "GPX: a.gpx (1 lines, 2 points)\nGPX: b.gpx (1 lines, 2 points)\n" in out

    posters: dict[str, bytes] = {}
    for name, extra in (("none", ()), ("a", gpx[:2]), ("both", gpx)):
        assert env.run(*args, *extra) == 0
        (poster,) = (env.work / "posters").glob("*.png")
        posters[name] = poster.read_bytes()
        poster.unlink()
    out = capsys.readouterr().out
    assert "No GPX route point" not in out
    assert len(set(posters.values())) == 3, "each --gpx file is drawn"


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (None, "cannot read it"),
        ("<gpx", "not valid XML"),
        ('<!DOCTYPE gpx [<!ENTITY a "a">]><gpx/>', "DOCTYPE declarations are not allowed"),
        ('<gpx xmlns="http://www.topografix.com/GPX/1/1"><trk><trkseg><trkpt lat="x" lon="1"/></trkseg></trk></gpx>',
         "lat 'x' is not a number"),
    ],
)
def test_bad_gpx_is_a_one_line_error(
    env: _Env, capsys: pytest.CaptureFixture[str], content: str | None, message: str
) -> None:
    env.forbid_network()
    if content is not None:
        (env.work / "bad.gpx").write_text(content, encoding="utf-8")

    assert env.run("-c", "Venice", "-C", "Italy", "--gpx", "bad.gpx") == 1

    captured = capsys.readouterr()
    assert captured.out.startswith(f"Error: GPX file 'bad.gpx': {message}")
    assert captured.out.count("\n") == 1, "one line"
    assert "Traceback" not in captured.out + captured.err
    assert not env.cache.exists()


# Modules that a warm run (cached coordinates and prepared bundle) must not
# import. pyproj is not here: get_crop_limits projects the map center with it,
# and the bundle holds a pyproj CRS. xml.etree is for --gpx and --svg-layers only.
COLD_PATH_MODULES = frozenset({
    "geopandas", "geopy", "matplotlib.pyplot", "maptoposter.model3d", "networkx", "osmnx", "pandas", "pyogrio",
    "requests", "scipy", "shapely", "maptoposter.fetch.street_network", "maptoposter.terrain", "tqdm", "urllib3", "xml.etree.ElementTree",
    "maptoposter.gpx", "maptoposter.fetch.osm", "maptoposter.fetch.ocean", "maptoposter.fetch.shapefile", "maptoposter.render.terrain",
    "maptoposter.render.routes", "maptoposter.render.svg",
})

# Runs the CLI (argv[1] is the script) with the network off, then prints the
# names of the loaded modules as JSON on the last stdout line.
WARM_RUN = """
import json, os, runpy, socket, sys

def refuse(*_args, **_kwargs):
    raise AssertionError("network access attempted")

socket.getaddrinfo = refuse
socket.create_connection = refuse
script = sys.argv[1]
sys.path.insert(0, os.path.dirname(script))
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
print(json.dumps(sorted(sys.modules)))
"""


def test_a_run_freezes_its_objects_once_at_exit(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    """main registers gc.freeze to run at exit (no final garbage collection), once however often it runs."""
    import atexit
    import gc

    registered: list[object] = []
    env.monkeypatch.setattr(atexit, "register", registered.append)
    env.monkeypatch.setattr(atexit, "unregister", lambda func: registered.remove(func) if func in registered else None)
    env.cache_coordinates()
    env.fake_osm()
    args = ("-c", "Venice", "-C", "Italy", "-d", "2000", "-t", "noir", "-W", "1", "-H", "1")
    assert env.run(*args) == 0
    assert env.run(*args) == 0
    capsys.readouterr()
    assert registered == [gc.freeze]


def test_a_run_with_frozen_objects_at_exit_writes_the_same_poster(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    """A fresh process (gc.freeze at exit) exits with status 0 and writes the poster of an in-process run."""
    env.cache_coordinates()
    env.fake_osm()
    args = ("-c", "Venice", "-C", "Italy", "-d", "2000", "-t", "noir", "-W", "1", "-H", "1")
    env.monkeypatch.setenv("MAPTOPOSTER_CAPTURE_CACHE", "0")
    assert env.run(*args) == 0
    (poster,) = (env.work / "posters").glob("*.png")
    expected = hashlib.sha256(poster.read_bytes()).hexdigest()
    poster.unlink()
    capsys.readouterr()
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "create_map_poster.py"), *args],
        cwd=env.work, env={**os.environ, "CACHE_DIR": str(env.cache)}, capture_output=True, text=True, timeout=300, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "✓ Poster generation complete!" in result.stdout
    (poster,) = (env.work / "posters").glob("*.png")
    assert hashlib.sha256(poster.read_bytes()).hexdigest() == expected


def test_warm_render_does_not_import_cold_path_modules(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    """A fresh process that renders from the cache imports no fetch/build-path module."""
    env.cache_coordinates()
    env.fake_osm()
    args = ("-c", "Venice", "-C", "Italy", "-d", "2000", "-t", "noir", "-W", "1", "-H", "1")
    assert env.run(*args) == 0  # builds the prepared bundle
    capsys.readouterr()

    result = subprocess.run(
        [sys.executable, "-c", WARM_RUN, str(REPO_ROOT / "create_map_poster.py"), *args],
        cwd=env.work,
        env={**os.environ, "CACHE_DIR": str(env.cache)},
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "✓ Using cached prepared render data" in result.stdout
    assert "✓ Done! Poster saved as" in result.stdout
    modules = set(json.loads(result.stdout.splitlines()[-1]))
    assert sorted(modules & COLD_PATH_MODULES) == []


# --- Capture cache: a warm run with no matplotlib import ----------------------------

# Modules a run from the capture cache must not import (the capture code and
# what it needs), on top of COLD_PATH_MODULES.
CAPTURE_MODULES = frozenset({
    "matplotlib", "maptoposter.render.poster", "maptoposter.render.native_poster", "maptoposter.prepare",
    "maptoposter.bundle", "PIL",
})

# Standard library modules that take 2-3 ms each and that a run of one poster
# from the capture cache must not import either.
SLOW_STDLIB_MODULES = frozenset({"bz2", "concurrent.futures", "inspect", "lzma", "shutil"})


def _warm_subprocess(env: _Env, *args: str, extra_env: dict[str, str] | None = None) -> tuple[str, set[str]]:
    """Run the CLI in a fresh process (WARM_RUN); its stdout and loaded modules."""
    result = subprocess.run(
        [sys.executable, "-c", WARM_RUN, str(REPO_ROOT / "create_map_poster.py"), *args],
        cwd=env.work,
        env={**os.environ, "CACHE_DIR": str(env.cache), **(extra_env or {})},
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout, set(json.loads(result.stdout.splitlines()[-1]))


def _posters(env: _Env) -> dict[str, str]:
    """SHA-256 of each poster by file name (timestamp as TS); the posters are removed."""
    posters = {}
    for path in sorted((env.work / "posters").glob("*.png")):
        posters[TIMESTAMP.sub("TS", path.name)] = hashlib.sha256(path.read_bytes()).hexdigest()
        path.unlink()
    return posters


def test_warm_run_of_one_poster_does_not_import_slow_stdlib_modules(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    env.cache_coordinates()
    env.fake_osm()
    args = ("-c", "Venice", "-C", "Italy", "-d", "2000", "-t", "noir", "-W", "1", "-H", "1")
    assert env.run(*args) == 0  # builds the prepared bundle and the capture
    capsys.readouterr()
    # Those of an empty run come from the environment (site-packages .pth files, runpy).
    baseline = set(json.loads(subprocess.run(
        [sys.executable, "-c", "import json, runpy, socket, sys; print(json.dumps(sorted(sys.modules)))"],
        capture_output=True, text=True, timeout=300, check=True,
    ).stdout))
    _, modules = _warm_subprocess(env, *args)
    if "matplotlib" in modules:
        pytest.skip("no native renderer: matplotlib draws the poster")
    assert sorted((modules - baseline) & SLOW_STDLIB_MODULES) == []


@pytest.mark.parametrize("columns", [None, "", "0", "-5", "x", "20", "57", "200"])
def test_help_width_is_that_of_argparse(monkeypatch: pytest.MonkeyPatch, columns: str | None) -> None:
    if columns is None:
        monkeypatch.delenv("COLUMNS", raising=False)
    else:
        monkeypatch.setenv("COLUMNS", columns)
    assert cli._terminal_columns() == shutil.get_terminal_size().columns
    monkeypatch.setattr(sys, "__stdout__", None)
    assert cli._terminal_columns() == shutil.get_terminal_size().columns


def _captures(env: _Env) -> list[Path]:
    return sorted((env.cache / "captures").glob("*.mtpc"))


# Captures are only made by the native renderer (the extension is optional).
needs_native = pytest.mark.skipif(
    importlib.util.find_spec("maptoposter_native") is None, reason="the maptoposter_native extension is not installed"
)


@pytest.fixture
def fresh_memo(monkeypatch: pytest.MonkeyPatch) -> None:
    """No prepared bundle of another test in parallel's per-process memo (same key, another file: another capture key)."""
    from maptoposter import parallel

    monkeypatch.setattr(parallel, "_PREPARED_CACHE_MEMO", {})


@needs_native
@pytest.mark.parametrize("all_themes", [False, True], ids=["one-theme", "all-themes"])
@pytest.mark.usefixtures("fresh_memo")
def test_warm_run_from_captures_imports_no_matplotlib(
    env: _Env, capsys: pytest.CaptureFixture[str], all_themes: bool
) -> None:
    """Every capture cached: a fresh process renders with no matplotlib import, the same bytes as the run that captured and as matplotlib."""
    env.cache_coordinates()
    env.fake_osm()
    args = ("-c", "Venice", "-C", "Italy", "-d", "2000", "-t", "noir", "-W", "1", "-H", "1", *(("--all-themes",) if all_themes else ()))
    assert env.run(*args) == 0  # builds the prepared bundle and captures each poster
    first = _posters(env)
    capsys.readouterr()
    assert len(_captures(env)) == len(first) == (len(list((env.work / "themes").glob("*.json"))) if all_themes else 1)

    out, modules = _warm_subprocess(env, *args)

    # tqdm: the --all-themes progress bar, as without the capture cache.
    assert sorted(modules & (COLD_PATH_MODULES | CAPTURE_MODULES) - ({"tqdm"} if all_themes else set())) == []
    assert "✓ Using cached prepared render data" in out
    assert out.count("✓ Done! Poster saved as") == len(first)
    assert _posters(env) == first
    _warm_subprocess(env, *args, extra_env={"MAPTOPOSTER_NATIVE_RENDER": "0"})
    assert _posters(env) == first, "same bytes as matplotlib"


# Modules a run from the capture cache does not use: the fetch modules, the
# process pool (multiprocessing) and zipfile (importlib.metadata on a sys.path
# entry that does not exist).
CAPTURE_RUN_UNUSED_MODULES = frozenset({
    "maptoposter.fetch.overpass", "maptoposter.fetch.postpass", "concurrent.futures.process", "multiprocessing",
    "zipfile",
})


@needs_native
@pytest.mark.parametrize("all_themes", [False, True], ids=["one-theme", "all-themes"])
@pytest.mark.usefixtures("fresh_memo")
def test_warm_run_from_captures_imports_no_unused_module(
    env: _Env, capsys: pytest.CaptureFixture[str], all_themes: bool
) -> None:
    env.cache_coordinates()
    env.fake_osm()
    args = ("-c", "Venice", "-C", "Italy", "-d", "2000", "-t", "noir", "-W", "1", "-H", "1", *(("--all-themes",) if all_themes else ()))
    assert env.run(*args) == 0  # builds the prepared bundle and captures each poster
    first = _posters(env)
    capsys.readouterr()

    out, modules = _warm_subprocess(env, *args)

    assert "matplotlib" not in modules, "a run from the capture cache"
    # tqdm (the --all-themes progress bar) reads its version with importlib.metadata, which imports zipfile.
    assert sorted(modules & CAPTURE_RUN_UNUSED_MODULES - ({"zipfile"} if all_themes else set())) == []
    assert out.count("✓ Done! Poster saved as") == len(first)
    assert _posters(env) == first


def test_fetch_options_reach_the_fetch_modules_before_prepare(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    """--overpass-url, --postpass and --postpass-url are set in the fetch modules when prepare_render_data runs."""
    from maptoposter import cli, prepare
    from maptoposter.fetch import overpass as overpass_fallback
    from maptoposter.fetch import postpass

    env.cache_coordinates()
    env.fake_osm()
    env.monkeypatch.delenv("MAPTOPOSTER_POSTPASS", raising=False)
    env.monkeypatch.setenv("MAPTOPOSTER_CAPTURE_CACHE", "0")  # each run prepares
    seen: list[tuple[str | None, bool, str]] = []
    real_prepare = prepare.prepare_render_data

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append((overpass_fallback._primary_override, postpass._config.enabled, postpass._config.url))
        return real_prepare(*args, **kwargs)

    env.monkeypatch.setattr(cli, "prepare_render_data", spy)
    args = ("-c", "Venice", "-C", "Italy", "-d", "2000", "-t", "noir", "-W", "1", "-H", "1")
    url = "https://pp.example.test/api/interpreter"
    assert env.run(*args, "--overpass-url", "https://example.test/api/interpreter", "--postpass", "--postpass-url", url) == 0
    assert env.run(*args) == 0
    capsys.readouterr()
    assert seen == [("https://example.test/api", True, url), (None, False, postpass.DEFAULT_URL)]


def test_fetch_option_help_and_errors(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    """The help gives postpass.DEFAULT_URL as the --postpass-url default; argparse names the parse functions in its errors."""
    from maptoposter.fetch import postpass

    assert env.run("--help") == 0
    assert f"(default: {postpass.DEFAULT_URL})" in " ".join(capsys.readouterr().out.split())
    assert env.run("-c", "Venice", "-C", "Italy", "--dryrun", "--postpass-url", "nope") == 2
    assert "argument --postpass-url: invalid parse_url value: 'nope'" in capsys.readouterr().err
    assert env.run("-c", "Venice", "-C", "Italy", "--dryrun", "--overpass-url", "ftp://example.test") == 2
    assert "argument --overpass-url: invalid parse_overpass_url value: 'ftp://example.test'" in capsys.readouterr().err


@pytest.mark.usefixtures("fresh_memo")
def test_warm_run_stdout_is_that_of_a_run_without_the_capture_cache(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    env.cache_coordinates()
    env.fake_osm()
    args = ("-c", "Venice", "-C", "Italy", "-d", "2000", "-W", "1", "-H", "1", "--all-themes")
    assert env.run(*args) == 0
    capsys.readouterr()
    outputs = {}
    for name, value in (("cache", None), ("no-cache", "0")):
        if value is None:
            env.monkeypatch.delenv("MAPTOPOSTER_CAPTURE_CACHE", raising=False)
        else:
            env.monkeypatch.setenv("MAPTOPOSTER_CAPTURE_CACHE", value)
        assert env.run(*args) == 0
        captured = capsys.readouterr()
        outputs[name] = sorted(TIMESTAMP.sub("TS", captured.out).splitlines())
    assert outputs["cache"] == outputs["no-cache"]


@needs_native
@pytest.mark.usefixtures("fresh_memo")
def test_warm_run_with_one_capture_missing_renders_the_rest_from_the_cache(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    """One miss and no capture template: the run imports matplotlib, captures that theme again and renders the others from their captures."""
    env.cache_coordinates()
    env.fake_osm()
    args = ("-c", "Venice", "-C", "Italy", "-d", "2000", "-W", "1", "-H", "1", "--all-themes")
    assert env.run(*args) == 0
    first = _posters(env)
    files = {path: path.read_bytes() for path in _captures(env)}
    removed = next(iter(files))
    removed.unlink()
    shutil.rmtree(env.cache / "capture_templates")
    shutil.rmtree(env.cache / "capture_xtemplates")

    _, modules = _warm_subprocess(env, *args)

    assert "matplotlib" in modules
    assert _posters(env) == first
    assert {path: path.read_bytes() for path in _captures(env)} == files, "the missing capture is written again"
    capsys.readouterr()


@needs_native
@pytest.mark.usefixtures("fresh_memo")
def test_captures_missing_with_a_template_render_with_no_matplotlib(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    """
    No capture cached, the template of the map kept: a fresh process derives every capture (the same bytes) with no
    matplotlib import, and renders the posters of the capturing run, which are those of matplotlib.
    """
    env.cache_coordinates()
    env.fake_osm()
    args = ("-c", "Venice", "-C", "Italy", "-d", "2000", "-W", "1", "-H", "1", "--all-themes")
    assert env.run(*args) == 0
    first = _posters(env)
    files = {path: path.read_bytes() for path in _captures(env)}
    capsys.readouterr()
    assert len(list((env.cache / "capture_templates").glob("*.mtpt"))) == 1, "all themes have the same keys: one template"
    for path in files:
        path.unlink()

    out, modules = _warm_subprocess(env, *args)

    assert sorted(modules & (COLD_PATH_MODULES | CAPTURE_MODULES) - {"tqdm"}) == []
    assert out.count("✓ Done! Poster saved as") == len(first)
    assert _posters(env) == first
    assert {path: path.read_bytes() for path in _captures(env)} == files, "each derived capture is the captured one"
    _warm_subprocess(env, *args, extra_env={"MAPTOPOSTER_NATIVE_RENDER": "0", "MAPTOPOSTER_CAPTURE_CACHE": "0"})
    assert _posters(env) == first, "same bytes as matplotlib"


class _MapSpy:
    """
    Records the capture loads of cli._render_from_captures and the shared map starts in order (events), the maps
    built (MapCoverage) and the renders with the shared map. fail_at: the index of the capture load that gives None.
    """

    def __init__(self, env: _Env, fail_at: int | None = None) -> None:
        from maptoposter.render import capture_cache, capture_template
        from maptoposter.render.native import native_module

        self.events: list[str] = []
        self.rendered: list[str] = []
        self.built = 0
        self.loads = 0
        load_or_derive = capture_template.load_or_derive
        later = capture_cache.shared_render_function_later
        native = native_module()
        assert native is not None
        coverage_class = native.MapCoverage

        def load(capture_key: str, bundle_path: str, theme: Any, options: Any, report: bool = True) -> Any:
            if report:  # not the capture route (render.poster)
                return load_or_derive(capture_key, bundle_path, theme, options, report)
            self.events.append("capture")
            self.loads += 1
            if self.loads - 1 == fail_at:
                return None
            return load_or_derive(capture_key, bundle_path, theme, options, report)

        def start(render_png: Any, map_bundle: str, map_layout: str, threads: int) -> Any:
            self.events.append("map")
            shared = later(render_png, map_bundle, map_layout, threads)

            def render(*render_args: Any) -> None:
                self.rendered.append(render_args[3])
                shared(*render_args)

            return render

        def build(*build_args: Any) -> Any:
            self.built += 1
            return coverage_class(*build_args)

        env.monkeypatch.setattr(capture_template, "load_or_derive", load)
        env.monkeypatch.setattr(capture_cache, "shared_render_function_later", start)
        env.monkeypatch.setattr(native, "MapCoverage", build)


@needs_native
@pytest.mark.usefixtures("fresh_memo")
def test_all_themes_from_captures_start_the_shared_map_after_the_first_capture(
    env: _Env, capsys: pytest.CaptureFixture[str]
) -> None:
    """--all-themes from derived captures: the shared map starts after the first capture, before the others; built once, used by each render."""
    env.cache_coordinates()
    env.fake_osm()
    args = ("-c", "Venice", "-C", "Italy", "-d", "2000", "-W", "1", "-H", "1", "--all-themes")
    assert env.run(*args) == 0
    first = _posters(env)
    for path in _captures(env):
        path.unlink()
    capsys.readouterr()
    spy = _MapSpy(env)

    assert env.run(*args) == 0

    capsys.readouterr()
    assert spy.events == ["capture", "map", *["capture"] * (len(first) - 1)]
    assert spy.built == 1
    assert len(spy.rendered) == len(first)
    assert _posters(env) == first


@needs_native
@pytest.mark.usefixtures("fresh_memo")
def test_all_themes_with_a_later_capture_missing_fall_back_after_the_shared_map_started(
    env: _Env, capsys: pytest.CaptureFixture[str]
) -> None:
    """The second capture cannot be derived: no render from the captures, the stdout and posters of a run without the capture cache."""
    from maptoposter import cli

    env.cache_coordinates()
    env.fake_osm()
    args = ("-c", "Venice", "-C", "Italy", "-d", "2000", "-W", "1", "-H", "1", "--all-themes")
    assert env.run(*args) == 0
    first = _posters(env)
    capsys.readouterr()
    env.monkeypatch.setenv("MAPTOPOSTER_CAPTURE_CACHE", "0")
    assert env.run(*args) == 0
    env.monkeypatch.delenv("MAPTOPOSTER_CAPTURE_CACHE")
    assert _posters(env) == first
    no_cache_out = capsys.readouterr().out
    spy = _MapSpy(env, fail_at=1)
    results: list[bool] = []
    render_from_captures = cli._render_from_captures

    def result_spy(*call_args: Any, **kwargs: Any) -> bool:
        results.append(render_from_captures(*call_args, **kwargs))
        return results[-1]

    env.monkeypatch.setattr(cli, "_render_from_captures", result_spy)

    assert env.run(*args) == 0

    out = capsys.readouterr().out
    assert results == [False]
    assert spy.events == ["capture", "map", "capture"], "no capture loaded after the failed one"
    assert spy.rendered == []
    assert sorted(TIMESTAMP.sub("TS", out).splitlines()) == sorted(TIMESTAMP.sub("TS", no_cache_out).splitlines())
    assert _posters(env) == first


@needs_native
@pytest.mark.parametrize("all_themes", [False, True], ids=["one-theme", "all-themes"])
@pytest.mark.usefixtures("fresh_memo")
def test_a_new_map_from_an_x_template_imports_no_matplotlib(
    env: _Env, capsys: pytest.CaptureFixture[str], all_themes: bool
) -> None:
    """
    Map A captured (its x-template written), then map B (another radius) with no capture or template of its own:
    a fresh process derives B's posters with no matplotlib import, prints what a run without the capture cache prints,
    and writes the PNGs of matplotlib.
    """
    env.cache_coordinates()
    env.fake_osm()
    common = ("-c", "Venice", "-C", "Italy", "-W", "3", "-H", "4", *(("--all-themes",) if all_themes else ("-t", "noir")))
    a, b = ("-d", "2000", *common), ("-d", "1500", *common)
    assert env.run(*a) == 0
    _posters(env)
    assert len(list((env.cache / "capture_xtemplates").glob("*.mtpx"))) == 1
    env.monkeypatch.setenv("MAPTOPOSTER_CAPTURE_CACHE", "0")
    assert env.run(*b) == 0  # prepares map B's bundle only
    env.monkeypatch.delenv("MAPTOPOSTER_CAPTURE_CACHE")
    _posters(env)
    capsys.readouterr()
    captures = _captures(env)

    out, modules = _warm_subprocess(env, *b)

    assert sorted(modules & (COLD_PATH_MODULES | CAPTURE_MODULES) - ({"tqdm"} if all_themes else set())) == []
    derived = _posters(env)
    assert len(_captures(env)) == len(captures) + len(derived), "each derived capture is written to the capture cache"
    for path in set(_captures(env)) - set(captures):
        path.unlink()
    shutil.rmtree(env.cache / "capture_templates", ignore_errors=True)
    no_cache_out, _ = _warm_subprocess(env, *b, extra_env={"MAPTOPOSTER_CAPTURE_CACHE": "0"})
    assert _posters(env) == derived

    def lines(text: str) -> list[str]:
        return sorted(TIMESTAMP.sub("TS", text).splitlines()[:-1])  # without the modules line

    assert lines(out) == lines(no_cache_out)
    _warm_subprocess(env, *b, extra_env={"MAPTOPOSTER_NATIVE_RENDER": "0", "MAPTOPOSTER_CAPTURE_CACHE": "0"})
    assert _posters(env) == derived, "same bytes as matplotlib"


@needs_native
def test_a_failed_render_from_a_cached_capture_falls_back_to_matplotlib(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    from maptoposter.render import capture_cache

    env.cache_coordinates()
    env.fake_osm()
    args = ("-c", "Venice", "-C", "Italy", "-d", "2000", "-t", "noir", "-W", "1", "-H", "1")
    assert env.run(*args) == 0
    first = _posters(env)
    capsys.readouterr()

    def failing(*_args: object) -> None:
        raise RuntimeError("renderer exploded")

    env.monkeypatch.setattr(capture_cache, "render_function", lambda: failing)
    assert env.run(*args) == 0
    out = capsys.readouterr().out
    assert "⚠ Native render failed (RuntimeError: renderer exploded); drawing with matplotlib" in out
    assert "✓ Done! Poster saved as" in out
    assert _posters(env) == first


def test_capture_cache_off_writes_no_capture(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    env.cache_coordinates()
    env.fake_osm()
    env.monkeypatch.setenv("MAPTOPOSTER_CAPTURE_CACHE", "0")
    args = ("-c", "Venice", "-C", "Italy", "-d", "2000", "-t", "noir", "-W", "1", "-H", "1")
    assert env.run(*args) == 0
    assert env.run(*args) == 0
    capsys.readouterr()
    assert not (env.cache / "captures").exists()
    assert not (env.cache / "capture_templates").exists()


# --- Cold run (raw caches, no prepared bundle): the capture route after prepare ---

CACHED_BUNDLE_LINE = "✓ Using cached prepared render data"


def _make_cold(env: _Env) -> None:
    """Remove the prepared bundle, the captures and the capture templates; keep the raw caches and the x-templates."""
    for bundle in env.cache.glob("prepared_v5_*.mtpb"):
        bundle.unlink()
    shutil.rmtree(env.cache / "captures", ignore_errors=True)
    shutil.rmtree(env.cache / "capture_templates", ignore_errors=True)


def _cold_args(all_themes: bool) -> tuple[str, ...]:
    return ("-c", "Venice", "-C", "Italy", "-d", "2000", "-W", "3", "-H", "4", *(("--all-themes",) if all_themes else ("-t", "noir")))


@needs_native
@pytest.mark.parametrize("all_themes", [False, True], ids=["one-theme", "all-themes"])
@pytest.mark.usefixtures("fresh_memo")
def test_a_cold_run_renders_from_derived_captures_with_no_matplotlib(
    env: _Env, capsys: pytest.CaptureFixture[str], all_themes: bool
) -> None:
    """
    Raw caches and an x-template, no prepared bundle: a fresh process prepares, then derives every capture and renders
    with no matplotlib import; the posters and log lines are those of a run without the capture cache (matplotlib).
    """
    env.cache_coordinates()
    env.fake_osm()
    args = _cold_args(all_themes)
    assert env.run(*args) == 0  # caches the raw data and writes the x-template
    _posters(env)
    capsys.readouterr()
    assert len(list((env.cache / "capture_xtemplates").glob("*.mtpx"))) == 1
    _make_cold(env)

    out, modules = _warm_subprocess(env, *args)

    assert sorted(modules & {"matplotlib", "maptoposter.render.poster", "maptoposter.render.native_poster"}) == []
    assert CACHED_BUNDLE_LINE not in out, "the bundle was just prepared"
    derived = _posters(env)
    assert len(derived) == (len(list((env.work / "themes").glob("*.json"))) if all_themes else 1)
    assert out.count("✓ Done! Poster saved as") == len(derived)
    assert len(_captures(env)) == len(derived), "each derived capture is written to the capture cache"

    warm_out, warm_modules = _warm_subprocess(env, *args)
    assert CACHED_BUNDLE_LINE in warm_out
    assert "matplotlib" not in warm_modules
    assert _posters(env) == derived

    _make_cold(env)
    no_cache_out, _ = _warm_subprocess(env, *args, extra_env={"MAPTOPOSTER_CAPTURE_CACHE": "0"})
    assert _posters(env) == derived, "same bytes as matplotlib"

    def lines(text: str) -> list[str]:
        return sorted(TIMESTAMP.sub("TS", text).splitlines()[:-1])  # without the modules line

    assert lines(out) == lines(no_cache_out)


@needs_native
@pytest.mark.usefixtures("fresh_memo")
def test_a_failed_render_after_a_cold_prepare_draws_from_the_prepared_data(
    env: _Env, capsys: pytest.CaptureFixture[str]
) -> None:
    """The capture route after prepare: a failed native render draws with matplotlib from the data just prepared."""
    from maptoposter import cli
    from maptoposter.prepare import prepare_render_data
    from maptoposter.render import capture_cache

    env.cache_coordinates()
    env.fake_osm()
    args = _cold_args(False)
    assert env.run(*args) == 0
    first = _posters(env)
    _make_cold(env)
    capsys.readouterr()

    def failing(*_args: object) -> None:
        raise RuntimeError("renderer exploded")

    calls: list[object] = []

    def counting(*call_args: Any, **kwargs: Any) -> Any:
        calls.append(call_args)
        return prepare_render_data(*call_args, **kwargs)

    env.monkeypatch.setattr(capture_cache, "render_function", lambda: failing)
    env.monkeypatch.setattr(cli, "prepare_render_data", counting)
    assert env.run(*args) == 0
    out = capsys.readouterr().out
    assert "⚠ Native render failed (RuntimeError: renderer exploded); drawing with matplotlib" in out
    assert CACHED_BUNDLE_LINE not in out
    assert len(calls) == 1, "prepared once"
    assert _posters(env) == first


@pytest.mark.parametrize(
    ("extra", "extra_env"),
    [((), {"MAPTOPOSTER_NATIVE_RENDER": "0"}), (("-f", "svg"), {})],
    ids=["native-render-off", "svg"],
)
@pytest.mark.usefixtures("fresh_memo")
def test_a_cold_run_without_the_capture_route_renders_as_before(
    env: _Env, capsys: pytest.CaptureFixture[str], extra: tuple[str, ...], extra_env: dict[str, str]
) -> None:
    """No capture route after a cold prepare: matplotlib renders, no capture is written, the same output as before."""
    from maptoposter import cli

    env.cache_coordinates()
    env.fake_osm()
    args = (*_cold_args(False), *extra)
    assert env.run(*args) == 0
    _posters(env)
    for poster in (env.work / "posters").glob("*.svg"):
        poster.unlink()
    _make_cold(env)
    for name, value in extra_env.items():
        env.monkeypatch.setenv(name, value)
    capsys.readouterr()
    results: list[bool] = []
    render_from_captures = cli._render_from_captures

    def spy(*call_args: Any, **kwargs: Any) -> bool:
        results.append(render_from_captures(*call_args, **kwargs))
        return results[-1]

    env.monkeypatch.setattr(cli, "_render_from_captures", spy)

    assert env.run(*args) == 0

    out = capsys.readouterr().out
    assert results == ([] if extra else [False, False])
    assert CACHED_BUNDLE_LINE not in out
    assert "✓ Done! Poster saved as" in out
    assert len(list((env.work / "posters").iterdir())) == 1
    assert _captures(env) == []


# Modules that a cold prepare from complete raw caches (no prepared bundle) must not import.
OSMNX_MODULES = frozenset({"osmnx", "networkx", "matplotlib.pyplot", "requests"})


def test_prepare_from_raw_caches_does_not_import_osmnx(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    """A fresh process that prepares from cached raw data (all present) imports no osmnx and writes the same bundle."""
    env.cache_coordinates()
    env.fake_osm()
    args = ("-c", "Venice", "-C", "Italy", "-d", "2000", "-t", "noir", "-W", "1", "-H", "1")
    assert env.run(*args) == 0  # caches the raw data and the prepared bundle
    capsys.readouterr()
    (bundle,) = env.cache.glob("prepared_v5_*.mtpb")
    expected = hashlib.sha256(bundle.read_bytes()).hexdigest()
    bundle.unlink()

    result = subprocess.run(
        [sys.executable, "-c", WARM_RUN, str(REPO_ROOT / "create_map_poster.py"), *args],
        cwd=env.work,
        env={**os.environ, "CACHE_DIR": str(env.cache)},
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "✓ Using cached street network" in result.stdout
    assert "✓ Done! Poster saved as" in result.stdout
    modules = set(json.loads(result.stdout.splitlines()[-1]))
    assert sorted(modules & OSMNX_MODULES) == []
    assert hashlib.sha256(bundle.read_bytes()).hexdigest() == expected


GEOPANDAS_MODULES = frozenset({"geopandas", "pandas"})


def test_prepare_from_raw_caches_does_not_import_geopandas(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    """
    Feature layers cached as GeoDataFrame pickles (older versions) are read
    and also written as feature layer files; a fresh process that then
    prepares from the raw caches imports neither geopandas nor pandas, and
    writes the same bundle.
    """
    env.cache_coordinates()
    env.fake_osm()
    args = ("-c", "Venice", "-C", "Italy", "-d", "2000", "-t", "noir", "-W", "1", "-H", "1")
    assert env.run(*args) == 0  # caches the street network and empty feature layer files
    layer_files = sorted(env.cache.glob("*.features_v1.mtpf"))
    assert len(layer_files) == 6
    frames = {p.stem: gpd.read_file(p) for p in sorted((REPO_ROOT / "test" / "fixtures" / "venice").glob("*.gpkg"))}
    pickles: dict[Path, bytes] = {}
    for layer_file in layer_files:
        name = layer_file.name.split("_", 1)[0]
        pickle_path = env.cache / layer_file.name.replace(".features_v1.mtpf", ".pkl")
        pickle_path.write_bytes(pickle.dumps(frames.get(name, gpd.GeoDataFrame(geometry=[], crs="EPSG:4326"))))
        pickles[pickle_path] = pickle_path.read_bytes()
        layer_file.unlink()
    assert {"water", "parks"} <= frames.keys()
    (bundle,) = env.cache.glob("prepared_v5_*.mtpb")
    bundle.unlink()
    assert env.run(*args) == 0  # reads the pickles, writes the feature layer files
    capsys.readouterr()
    assert sorted(env.cache.glob("*.features_v1.mtpf")) == layer_files
    assert {p: p.read_bytes() for p in pickles} == pickles, "the pickles stay as they were"
    expected = hashlib.sha256(bundle.read_bytes()).hexdigest()
    bundle.unlink()

    result = subprocess.run(
        [sys.executable, "-c", WARM_RUN, str(REPO_ROOT / "create_map_poster.py"), *args],
        cwd=env.work,
        env={**os.environ, "CACHE_DIR": str(env.cache)},
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "✓ Using cached water" in result.stdout
    assert "✓ Done! Poster saved as" in result.stdout
    modules = set(json.loads(result.stdout.splitlines()[-1]))
    assert sorted(modules & (GEOPANDAS_MODULES | OSMNX_MODULES)) == []
    assert hashlib.sha256(bundle.read_bytes()).hexdigest() == expected


# Prepares (point, dist) from the raw caches in CACHE_DIR with the network
# off, then prints the polygon layer sizes and the loaded module names as JSON.
PREPARE_RUN = """
import json, socket, sys

def refuse(*_args, **_kwargs):
    raise AssertionError("network access attempted")

socket.getaddrinfo = refuse
socket.create_connection = refuse
from maptoposter.layers import load_layers_config
from maptoposter.prepare import prepare_render_data

prepared = prepare_render_data((float(sys.argv[1]), float(sys.argv[2])), float(sys.argv[3]), load_layers_config())
print(json.dumps({name: len(layer or []) for name, layer in prepared["polygons"].items()}))
print(json.dumps(sorted(sys.modules)))
"""


def test_prepare_from_raw_caches_does_not_import_matplotlib(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    """A fresh process that prepares and stores the bundle from the raw caches imports no matplotlib and writes the same bundle."""
    from maptoposter import features

    env.cache_coordinates()
    env.fake_osm()
    args = ("-c", "Venice", "-C", "Italy", "-d", "2000", "-t", "noir", "-W", "1", "-H", "1")
    assert env.run(*args) == 0  # caches the street network and empty feature layer files
    frames = {p.stem: gpd.read_file(p) for p in sorted((REPO_ROOT / "test" / "fixtures" / "venice").glob("*.gpkg"))}
    assert {"water", "parks"} <= frames.keys()
    for layer_file in sorted(env.cache.glob("*.features_v1.mtpf")):
        frame = frames.get(layer_file.name.split("_", 1)[0])
        if frame is not None:
            with layer_file.open("wb") as f:
                features.write_features(f, features.FeatureLayer.from_frame(frame))
    (bundle,) = env.cache.glob("prepared_v5_*.mtpb")
    bundle.unlink()
    assert env.run(*args) == 0  # prepares the bundle with the polygon layers, in this process
    capsys.readouterr()
    expected = hashlib.sha256(bundle.read_bytes()).hexdigest()
    bundle.unlink()

    result = subprocess.run(
        [sys.executable, "-c", PREPARE_RUN, str(POINT[0]), str(POINT[1]), "500.0"],
        cwd=env.work,
        env={**os.environ, "CACHE_DIR": str(env.cache)},
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    *_, sizes_line, modules_line = result.stdout.splitlines()
    sizes = json.loads(sizes_line)
    assert sizes["water"] > 0 and sizes["parks"] > 0
    modules = json.loads(modules_line)
    assert "maptoposter.fetch.street_network" in modules, "built from the raw caches"
    assert [m for m in modules if m == "matplotlib" or m.startswith("matplotlib.")] == []
    assert hashlib.sha256(bundle.read_bytes()).hexdigest() == expected


# --- --topo (synthetic elevation tiles; no network) ---


def _fake_tile_fetch(env: _Env) -> list[tuple[int, int, int]]:
    """Serve synthetic Terrarium tiles (a 50 m cone on the map center) instead of downloading; returns the fetch log."""
    from terrain_fixture import cone, tile_png, world_pixel

    from maptoposter import terrain

    fetched: list[tuple[int, int, int]] = []

    def fetch(tile: tuple[int, int, int], user_agent: str) -> bytes:
        assert user_agent.startswith("maptoposter/")
        fetched.append(tile)
        center = world_pixel(POINT[1], POINT[0], tile[0])
        return tile_png(tile, cone(*center, 50.0, 2.0 ** (tile[0] - 6)))

    env.monkeypatch.setattr(terrain, "_fetch_tile", fetch)
    return fetched


def _refuse_tile_fetch(env: _Env) -> None:
    from maptoposter import terrain

    def refuse(*_args: Any) -> bytes:
        raise AssertionError("elevation tile download attempted")

    env.monkeypatch.setattr(terrain, "_fetch_tile", refuse)


def test_topo_cli_render_then_offline_from_cache(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    env.cache_coordinates()
    env.fake_osm()
    args = ("-c", "Venice", "-C", "Italy", "-d", "2000", "-t", "noir", "-W", "1", "-H", "1")
    assert env.run(*args) == 0
    (plain,) = (env.work / "posters").glob("*.png")
    plain_bytes = plain.read_bytes()
    plain.unlink()
    fetched = _fake_tile_fetch(env)

    assert env.run(*args, "--topo") == 0
    out = capsys.readouterr().out
    assert "Downloading" in out and "elevation tiles" in out
    assert "✓ Elevation grid ready (zoom" in out
    assert fetched and len(fetched) == len(set(fetched))
    tiles = sorted((env.cache / "terrain" / "terrarium").rglob("*.png"))
    assert len(tiles) == len(fetched)
    (grid_file,) = (env.cache / "terrain").glob("grid_v1_*.npz")
    (poster,) = (env.work / "posters").glob("*.png")
    topo_bytes = poster.read_bytes()
    poster.unlink()
    assert topo_bytes != plain_bytes

    # Offline: the cached grid, then the cached tiles, give the same poster.
    _refuse_tile_fetch(env)
    env.forbid_network()
    for _ in ("cached grid", "cached tiles"):
        assert env.run(*args, "--topo") == 0
        (poster,) = (env.work / "posters").glob("*.png")
        assert poster.read_bytes() == topo_bytes
        poster.unlink()
        grid_file.unlink()
    assert "Downloading" not in capsys.readouterr().out


def test_topo_contour_interval_changes_the_poster(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    env.cache_coordinates()
    env.fake_osm()
    _fake_tile_fetch(env)
    args = ("-c", "Venice", "-C", "Italy", "-d", "2000", "-t", "noir", "-W", "1", "-H", "1", "--topo")
    posters: list[bytes] = []
    for extra in ((), ("--contour-interval", "20")):
        assert env.run(*args, *extra) == 0
        (poster,) = (env.work / "posters").glob("*.png")
        posters.append(poster.read_bytes())
        poster.unlink()
    capsys.readouterr()
    assert posters[0] != posters[1]


@pytest.mark.parametrize("value", ["0", "-5", "nan", "inf", "abc"])
def test_contour_interval_must_be_positive(env: _Env, capsys: pytest.CaptureFixture[str], value: str) -> None:
    assert env.run("-c", "Venice", "-C", "Italy", "--topo", "--dryrun", "--contour-interval", value) == 2
    assert "--contour-interval" in capsys.readouterr().err


def test_dryrun_topo_reports_tile_counts_without_network(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    env.cache_coordinates()
    env.forbid_network()
    _refuse_tile_fetch(env)
    before = env.snapshot()

    assert env.run("-c", "Venice", "-C", "Italy", "-d", "2000", "-t", "noir", "--topo", "--dryrun") == 0

    out = capsys.readouterr().out
    assert "Topo: on, contour interval automatic\n" in out
    match = re.search(r"Elevation tiles \(zoom (\d+)\): 0 cached, (\d+) would be downloaded\n", out)
    assert match, out
    assert int(match[1]) <= 14 and int(match[2]) >= 1
    assert env.snapshot() == before

    assert env.run("-c", "Venice", "-C", "Italy", "--topo", "--contour-interval", "10", "--dryrun") == 0
    assert "Topo: on, contour interval 10.0 m\n" in capsys.readouterr().out


# --- --format stl (synthetic elevation tiles; no network) ---

STL_ARGS = ("-c", "Venice", "-C", "Italy", "-d", "2000", "-t", "noir", "-W", "1", "-H", "2", "-f", "stl")
STL_SMALL = ("--model-width-mm", "20", "--mesh-resolution-mm", "0.5")


def test_stl_cli_writes_a_valid_model_offline(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    from maptoposter import model3d

    env.cache_coordinates()
    env.fake_osm()
    fetched = _fake_tile_fetch(env)

    assert env.run(*STL_ARGS, *STL_SMALL, "--base-mm", "4") == 0

    out = TIMESTAMP.sub("TS", capsys.readouterr().out)
    assert fetched, "stl loads the elevation grid without --topo"
    assert "Rendering" not in out, "render_poster is not called"
    stl_name = os.path.join("posters", "venice_noir_TS.stl")
    assert f"✓ Done! 3D model saved as {stl_name}: 20.0 x 40.0 x " in out
    assert "✓ Model generation complete!" in out
    (model_file,) = (env.work / "posters").iterdir()
    assert model_file.suffix == ".stl"
    header, records = model3d.read_stl(model_file)
    assert header.rstrip() == b"maptoposter terrain model"
    assert len(records) == model3d.triangle_count(41, 81)
    assert f"{len(records)} triangles" in out
    points = records["vertices"].reshape(-1, 3)
    np.testing.assert_allclose(points.min(axis=0), (0.0, 0.0, 0.0), atol=1e-5)
    np.testing.assert_allclose(points.max(axis=0)[:2], (20.0, 40.0), rtol=1e-6)
    top = points[points[:, 2] > 0]
    assert top[:, 2].min() == pytest.approx(4.0, abs=1e-5), "the lowest point is on the base"
    assert top[:, 2].max() > 4.0 + model3d.ROAD_HEIGHT_MM, "the 50 m cone shows as relief"


def test_stl_with_all_themes_is_a_usage_error(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    assert env.run("-c", "Venice", "-C", "Italy", "-f", "stl", "--all-themes", "--dryrun") == 2
    assert "--all-themes does not apply to --format stl" in capsys.readouterr().err


def test_dryrun_stl_reports_the_model_and_tiles_without_network(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    env.cache_coordinates()
    env.forbid_network()
    _refuse_tile_fetch(env)
    before = env.snapshot()

    assert env.run(*STL_ARGS, "--dryrun") == 0

    out = capsys.readouterr().out
    assert "3D model: 150.0 mm wide, mesh resolution 0.25 mm, base 3.0 mm, z exaggeration 1.5\n" in out
    triangles = 2 * 600 * 1200 + 3 * (2 * 600 + 2 * 1200)
    assert f"3D model: 150.0 x 300.0 mm footprint, 601x1201 grid, {triangles} triangles (" in out
    assert re.search(r"Elevation tiles \(zoom \d+\): 0 cached, \d+ would be downloaded\n", out), out
    assert re.search(r"posters.venice_noir_\d{8}_\d{6}\.stl\n", out)
    assert env.snapshot() == before


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--mesh-resolution-mm", "0.01"), ("--mesh-resolution-mm", "3"), ("--mesh-resolution-mm", "abc"),
        ("--model-width-mm", "0"), ("--model-width-mm", "5000"), ("--model-width-mm", "nan"),
        ("--base-mm", "1"), ("--base-mm", "-3"), ("--base-mm", "inf"),
        ("--z-exaggeration", "0"), ("--z-exaggeration", "-1"), ("--z-exaggeration", "1000"),
    ],
)
def test_stl_flags_reject_bad_values(env: _Env, capsys: pytest.CaptureFixture[str], flag: str, value: str) -> None:
    assert env.run("-c", "Venice", "-C", "Italy", "-f", "stl", "--dryrun", flag, value) == 2
    assert flag in capsys.readouterr().err


def test_stl_grid_size_is_capped(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    assert env.run("-c", "Venice", "-C", "Italy", "-f", "stl", "--dryrun", "--model-width-mm", "1000", "--mesh-resolution-mm", "0.05") == 2
    assert "raise --mesh-resolution-mm" in capsys.readouterr().err


# --- --dpi ---

DPI_ARGS = ("-c", "Venice", "-C", "Italy", "-d", "2000", "-t", "noir", "-W", "4", "-H", "4")


def _png_size(path: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(path) as image:
        return image.size


def _render_png(env: _Env, *args: str) -> tuple[bytes, tuple[int, int]]:
    """Run the CLI once; return the bytes and pixel size of the one poster, then remove it."""
    assert env.run(*args) == 0
    (poster,) = (env.work / "posters").glob("*.png")
    data, size = poster.read_bytes(), _png_size(poster)
    poster.unlink()
    return data, size


@pytest.mark.parametrize("value", ["71", "1201", "0", "-300", "300.5", "abc"])
def test_dpi_rejects_bad_values(env: _Env, capsys: pytest.CaptureFixture[str], value: str) -> None:
    assert env.run("-c", "Venice", "-C", "Italy", "--dryrun", "--dpi", value) == 2
    assert "--dpi" in capsys.readouterr().err


def test_dpi_pixel_cap_is_a_usage_error(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    env.forbid_network()
    # 20 x 20 in at 1200 dpi: 576 million pixels.
    assert env.run("-c", "Venice", "-C", "Italy", "-W", "20", "-H", "20", "--dpi", "1200") == 2
    assert "lower --dpi or the poster size" in capsys.readouterr().err
    assert not env.cache.exists()
    # The cap is for PNG only: svg and pdf ignore --dpi.
    assert env.run("-c", "Venice", "-C", "Italy", "-W", "20", "-H", "20", "--dpi", "1200", "-f", "svg", "--dryrun") == 0
    capsys.readouterr()


def test_dryrun_reports_dpi(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    env.cache_coordinates()
    env.forbid_network()
    assert env.run(*DPI_ARGS, "--dryrun") == 0
    assert "PNG resolution: 300 dpi\n" in capsys.readouterr().out
    assert env.run(*DPI_ARGS, "--dryrun", "--dpi", "150") == 0
    assert "PNG resolution: 150 dpi\n" in capsys.readouterr().out


def test_dpi_sets_the_png_size_and_default_is_300(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    """4 x 4 in plus the 0.05 in padding on each side (as in test_golden): 4.1 in x dpi pixels per side."""
    env.cache_coordinates()
    env.fake_osm()
    default, default_size = _render_png(env, *DPI_ARGS)
    explicit, explicit_size = _render_png(env, *DPI_ARGS, "--dpi", "300")
    low, low_size = _render_png(env, *DPI_ARGS, "--dpi", "150")
    capsys.readouterr()
    assert default_size == explicit_size == (1230, 1230)
    assert default == explicit
    assert low_size == (615, 615)
    assert low != default


# --- --max-quality ---


def _quality(**given: Any) -> tuple[Any, set[str]]:
    """Resolve a namespace with the options in `given` set (the others not given) as main() does."""
    import argparse

    from maptoposter import cli

    fields: dict[str, Any] = {
        "max_quality": False, "format": "png", "topo": False,
        "dpi": None, "road_render": None, "road_twins": None, "mesh_resolution_mm": None,
    }
    args = argparse.Namespace(**{**fields, **given})
    return args, cli._resolve_quality(args)


def test_resolve_quality_defaults_without_max_quality() -> None:
    args, changed = _quality()
    assert (args.dpi, args.road_render, args.road_twins, args.mesh_resolution_mm) == (300, "combined", "drop", 0.25)
    assert changed == set()
    assert not hasattr(args, "terrain_cells"), "no terrain values (no terrain import) without --topo or stl"
    args, changed = _quality(topo=True)
    assert (args.terrain_cells, args.terrain_max_tiles, args.terrain_max_zoom) == (512, 64, 14)
    assert changed == set()


def test_resolve_quality_max_quality_defaults() -> None:
    args, changed = _quality(max_quality=True, topo=True)
    assert (args.dpi, args.road_render, args.road_twins, args.mesh_resolution_mm) == (600, "separate", "keep", 0.1)
    assert (args.terrain_cells, args.terrain_max_tiles, args.terrain_max_zoom) == (1024, 256, 15)
    assert changed == {"dpi", "road_render", "road_twins", "terrain"}, "mesh resolution applies to stl only"
    args, changed = _quality(max_quality=True, format="stl")
    assert args.mesh_resolution_mm == 0.1
    assert changed == {"mesh_resolution_mm", "terrain"}, "stl ignores dpi and the road options"
    _args, changed = _quality(max_quality=True, format="svg")
    assert changed == {"road_render", "road_twins"}


@pytest.mark.parametrize(
    ("name", "value"),
    [("dpi", 300), ("dpi", 150), ("road_render", "combined"), ("road_twins", "drop"), ("mesh_resolution_mm", 0.25)],
)
def test_resolve_quality_explicit_option_wins(name: str, value: Any) -> None:
    output_format = "stl" if name == "mesh_resolution_mm" else "png"
    for max_quality in (False, True):
        args, changed = _quality(max_quality=max_quality, format=output_format, **{name: value})
        assert getattr(args, name) == value
        assert name not in changed


def test_dryrun_reports_max_quality_settings(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    env.cache_coordinates()
    env.forbid_network()
    _refuse_tile_fetch(env)
    args = ("-c", "Venice", "-C", "Italy", "-d", "2000", "-t", "noir", "--dryrun")

    assert env.run(*args, "--max-quality", "--topo") == 0
    out = capsys.readouterr().out
    assert (
        "Max quality: --dpi 600, --road-render separate, --road-twins keep, "
        "elevation grid 1024 cells, up to 256 tiles, zoom 15\n"
    ) in out
    assert "PNG resolution: 600 dpi (--max-quality)\n" in out
    assert "Road render: separate (--max-quality)\n" in out
    assert "Road twins: keep (--max-quality)\n" in out
    assert "Elevation grid: 1024 cells, at most 256 tiles, zoom at most 15 (--max-quality)\n" in out
    assert re.search(r"Elevation tiles \(zoom 15\): 0 cached, \d+ would be downloaded\n", out), out

    assert env.run(*args, "--max-quality", "--dpi", "450", "--road-twins", "drop") == 0
    out = capsys.readouterr().out
    assert "Max quality: --road-render separate\n" in out
    assert "PNG resolution: 450 dpi\n" in out
    assert "Road twins: drop\n" in out

    assert env.run(*args, "--topo") == 0
    out = capsys.readouterr().out
    assert "Max quality" not in out and "(--max-quality)" not in out
    assert "Elevation grid: 512 cells, at most 64 tiles, zoom at most 14\n" in out


def test_dryrun_stl_max_quality_mesh_resolution(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    env.cache_coordinates()
    env.forbid_network()
    _refuse_tile_fetch(env)

    assert env.run(*STL_ARGS, "--dryrun", "--max-quality") == 0
    out = capsys.readouterr().out
    assert "Max quality: --mesh-resolution-mm 0.1, elevation grid 1024 cells, up to 256 tiles, zoom 15\n" in out
    assert "3D model: 150.0 mm wide, mesh resolution 0.1 mm (--max-quality), base 3.0 mm" in out
    assert "3D model: 150.0 x 300.0 mm footprint, 1501x3001 grid, " in out
    assert "PNG resolution" not in out

    assert env.run(*STL_ARGS, "--dryrun", "--max-quality", "--mesh-resolution-mm", "0.25") == 0
    out = capsys.readouterr().out
    assert "3D model: 150.0 mm wide, mesh resolution 0.25 mm, base 3.0 mm" in out
    assert "601x1201 grid" in out


def test_stl_max_quality_grid_cap_names_the_max_quality_value(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    assert env.run(*STL_ARGS, "--dryrun", "--max-quality", "--model-width-mm", "1000") == 2
    err = capsys.readouterr().err
    assert "raise --mesh-resolution-mm or lower --model-width-mm (--max-quality sets --mesh-resolution-mm 0.1)" in err


def test_max_quality_cli_render_uses_600_dpi_separate_keep(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    """--max-quality gives the same poster as its three options given explicitly."""
    env.cache_coordinates()
    env.fake_osm()
    args = ("-c", "Venice", "-C", "Italy", "-d", "2000", "-t", "noir", "-W", "1", "-H", "1")
    best, best_size = _render_png(env, *args, "--max-quality")
    explicit, explicit_size = _render_png(env, *args, "--dpi", "600", "--road-render", "separate", "--road-twins", "keep")
    default, default_size = _render_png(env, *args)
    out = capsys.readouterr().out
    assert "Max quality: --dpi 600, --road-render separate, --road-twins keep\n" in out
    assert best == explicit
    assert best_size == explicit_size
    assert best_size[1] == 660 and default_size[1] == 330, "1 in + 2 x 0.05 in padding, at 600 and 300 dpi"
    assert best != default


def test_max_quality_terrain_parameters_reach_load_terrain(env: _Env, capsys: pytest.CaptureFixture[str]) -> None:
    from maptoposter import terrain

    env.cache_coordinates()
    env.fake_osm()
    fetched = _fake_tile_fetch(env)
    calls: list[tuple[int, int, int]] = []
    load_terrain = terrain.load_terrain

    def record(*args: Any, **kwargs: Any) -> terrain.TerrainGrid:
        grid = load_terrain(*args, **kwargs)
        calls.append((max(len(grid.x), len(grid.y)), kwargs["max_tiles"], kwargs["max_zoom"]))
        return grid

    env.monkeypatch.setattr(terrain, "load_terrain", record)
    args = ("-c", "Venice", "-C", "Italy", "-d", "2000", "-t", "noir", "-W", "1", "-H", "1", "--topo")
    assert env.run(*args) == 0
    assert env.run(*args, "--max-quality") == 0
    out = capsys.readouterr().out
    assert calls == [(512, 64, 14), (1024, 256, 15)]
    assert "✓ Elevation grid ready (zoom 15, 1024x1024 cells)" in out
    assert any(tile[0] == 15 for tile in fetched)
    assert len(list((env.cache / "terrain").glob("grid_v1_*.npz"))) == 2, "the two grids do not share a cache file"
