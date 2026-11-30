"""Offline golden-image regression test for the full render pipeline.

Runs the real prepare_render_data() + render_poster() on committed Venice
fixture data (test/fixtures/venice, written by make_venice_fixture.py) with
the network disabled, once with the legacy osmnx graph (graph.graphml.gz) and
once with the StreetNetwork that street_network builds from the Overpass
response (streets_overpass.json.gz), and requires the PNG to match
test/fixtures/golden/venice_<theme>.png (pixel-identical, except the
tolerance below) with --road-render separate --road-twins keep (the output
of earlier versions), and venice_<theme>_default.png with the default road
options (combined, drop). Any refactor that changes rendered
output fails here.

On failure the actual PNG and a diff image (scripts/compare_images.py
write_diff_image) are left in pytest's tmp_path; the failure message lists
every metric and the paths.

Tolerance: an exact pixel match passes at once. Otherwise every pixel
outside the two gradient-fade bands (top and bottom 25% of the map, drawn by
create_gradient_fade with imshow) must still be identical, and pixels inside
those bands may differ by at most 1 LSB per channel. Reason: matplotlib's
compiled image resampler (_image.resample) rounds differently on x86_64 than
on arm64 and gives +/-1 LSB in the imshow fades; the numpy RGBA image that
feeds it is identical on both. The bottom band also contains the title
text, so text there is covered only to the same 1 LSB tolerance.

Regenerating the golden image (only after an intended output change):

    UPDATE_GOLDEN=1 uv run pytest test/test_golden.py

This writes the golden PNG instead of comparing and then skips the test, so
a regeneration run never reports a pass. Inspect the new image and commit it.
"""

import os
import shutil
import socket
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox
import pytest
from numpy.typing import NDArray

from maptoposter import config
from maptoposter import layers as layers_lib
from maptoposter.options import RenderOptions
from maptoposter import prepare
from maptoposter import road_classes
from maptoposter import themes as theme_lib
from maptoposter.fetch import osm
from maptoposter.fetch import street_network
from maptoposter.render import poster
from maptoposter.render import roads
from street_fixture import load_venice_overpass

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from compare_images import compare, max_channel_diff, write_diff_image  # noqa: E402

FIXTURE_DIR = REPO_ROOT / "test" / "fixtures" / "venice"
GOLDEN_DIR = REPO_ROOT / "test" / "fixtures" / "golden"

POINT = (45.4371908, 12.3345898)
DIST = 666.6666666666666  # compensated dist the fixture was fetched with
# Light theme with clearly separated water (teal), parks (green) and road
# (dark green) colors; farmland/grass/forest fall back to parks.
THEME = "forest"
WIDTH = 4.0
HEIGHT = 16 / 3  # 1200x1600 px at the fixed 300 dpi

# PNG geometry, from render_poster: the axes fill the figure (position
# 0,0,1,1), the PNG is saved at a fixed 300 dpi with bbox
# get_tightbbox(...).padded(0.05) (0.05 in on every side), and
# create_gradient_fade covers the bottom and top 25% of the axes y-range
# across the full x-range. The test asserts the golden size matches this.
DPI = 300
PAD_PX = round(0.05 * DPI)
MAP_W_PX = round(WIDTH * DPI)
MAP_H_PX = round(HEIGHT * DPI)
FADE_FRACTION = 0.25
FADE_H_PX = round(MAP_H_PX * FADE_FRACTION)
EXPECTED_SIZE = (MAP_W_PX + 2 * PAD_PX, MAP_H_PX + 2 * PAD_PX)  # (width, height)
FADE_MAX_DIFF = 1  # max per-channel abs diff allowed inside the fade bands


def _no_network(*_a: object, **_k: object) -> list[tuple[Any, ...]]:
    raise socket.gaierror("network disabled in test_golden")


def _load_features() -> dict[str, gpd.GeoDataFrame]:
    return {p.stem: gpd.read_file(p) for p in sorted(FIXTURE_DIR.glob("*.gpkg"))}


def _fade_band_mask() -> NDArray[np.bool_]:
    """HxW mask, True inside the top and bottom gradient-fade bands of the map."""
    mask = np.zeros((EXPECTED_SIZE[1], EXPECTED_SIZE[0]), dtype=bool)
    cols = slice(PAD_PX, PAD_PX + MAP_W_PX)
    mask[PAD_PX:PAD_PX + FADE_H_PX, cols] = True  # top fade
    mask[PAD_PX + MAP_H_PX - FADE_H_PX:PAD_PX + MAP_H_PX, cols] = True  # bottom fade
    return mask


def _legacy_graph() -> nx.MultiDiGraph:
    graph: nx.MultiDiGraph = ox.load_graphml(FIXTURE_DIR / "graph.graphml.gz")
    return graph


def _built_streets() -> street_network.StreetNetwork:
    polygon, buffered = street_network.query_polygons(POINT, DIST)
    return street_network.build_street_network([load_venice_overpass()], buffered, polygon, road_classes._highway_rank)


# Golden file suffix -> road options (None: render_poster defaults).
ROAD_OPTIONS: dict[str, tuple[roads.RoadRender, roads.RoadTwins] | None] = {"": ("separate", "keep"), "_default": None}


@pytest.mark.parametrize("suffix", ROAD_OPTIONS, ids=["separate-keep", "default"])
@pytest.mark.parametrize("make_streets", [_legacy_graph, _built_streets], ids=["legacy-graph", "builder"])
def test_venice_golden(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, make_streets: Callable[[], osm.Streets], suffix: str
) -> None:
    """The legacy graph pickle path and the street-network builder path both give the golden PNG of each road option set."""
    monkeypatch.setattr(socket, "getaddrinfo", _no_network)
    streets = make_streets()
    features = _load_features()
    assert {"water", "parks"} <= features.keys()

    def fake_streets(point: tuple[float, float], dist: float) -> osm.Streets:
        return streets

    def fake_features(point: tuple[float, float], dist: float, tags: dict[str, Any], name: str) -> gpd.GeoDataFrame | None:
        # Empty frame (no features) for layers with no fixture (forest, rail)
        return features.get(name, gpd.GeoDataFrame(geometry=[], crs="EPSG:4326"))

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    monkeypatch.setattr(config, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(osm, "fetch_streets", fake_streets)
    monkeypatch.setattr(osm, "fetch_features", fake_features)

    layers = layers_lib.load_layers_config()
    prepared = prepare.prepare_render_data(POINT, DIST, layers)
    actual = tmp_path / f"venice_{THEME}{suffix}.png"
    args = (prepared, theme_lib.load_theme(THEME), str(actual))
    options = ROAD_OPTIONS[suffix]
    if options is None:
        poster.render_poster(*args, RenderOptions(POINT, DIST, "png", layers, width=WIDTH, height=HEIGHT, city="Venice", country="Italy"))
    else:
        poster.render_poster(*args, RenderOptions(
            POINT, DIST, "png", layers, width=WIDTH, height=HEIGHT, city="Venice", country="Italy",
            road_render=options[0], road_twins=options[1],
        ))

    golden = GOLDEN_DIR / actual.name
    if os.environ.get("UPDATE_GOLDEN") == "1" and make_streets is _legacy_graph:
        GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(actual, golden)
        pytest.skip(f"golden updated: {golden}")

    assert golden.is_file(), f"missing golden image {golden}; run with UPDATE_GOLDEN=1"
    result = compare(golden, actual)
    assert result.size_a == EXPECTED_SIZE, (
        f"golden size {result.size_a} != expected {EXPECTED_SIZE} from render geometry; "
        "update the geometry constants so the fade bands stay in the right place"
    )
    if result.identical:
        return

    band_info = "  fade-band check: not run (size mismatch)"
    if result.size_a == result.size_b:
        d = max_channel_diff(golden, actual)
        in_band = _fade_band_mask()
        max_out = int(d[~in_band].max())
        max_in = int(d[in_band].max())
        n_out = int(np.count_nonzero(d[~in_band]))
        if max_out == 0 and max_in <= FADE_MAX_DIFF:
            return
        band_info = (
            f"  max diff outside fade bands={max_out} (allowed 0), "
            f"inside fade bands={max_in} (allowed {FADE_MAX_DIFF}); "
            f"pixels differing outside bands={n_out}"
        )
    diff = tmp_path / f"venice_{THEME}{suffix}_diff.png"
    if result.size_a == result.size_b:
        write_diff_image(golden, actual, diff)
    pytest.fail(
        "rendered poster differs from golden image\n"
        f"  golden: {golden}\n  actual: {actual}\n  diff:   {diff if diff.exists() else '(size mismatch, none)'}\n"
        f"  size golden={result.size_a} actual={result.size_b}\n"
        f"  pct_pixels_diff={result.pct_pixels_diff} pct_pixels_diff_gt8={result.pct_pixels_diff_gt8}\n"
        f"  mean_abs={result.mean_abs} max_abs={result.max_abs} psnr_db={result.psnr_db} ssim={result.ssim}\n"
        f"  diff_bbox={result.diff_bbox}\n"
        f"{band_info}"
    )
