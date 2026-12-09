"""make_venice_fixture.py - convert cached Venice OSM pickles into test fixtures.

Intended usage
--------------
One-off PROJECT script (no PEP 723 block: it needs the project env for
osmnx/geopandas). Run from the repo root:

    uv run python test/fixtures/make_venice_fixture.py [-v] [--dryrun]

It reads the raw pickles that create_map_poster.py cached for Venice
(lat 45.4371908, lon 12.3345898, compensated dist 666.6666666666666) and
writes them in stable, version-independent formats for test/test_golden.py:

    <out-dir>/graph.graphml.gz   street graph (osmnx.save_graphml; networkx
                                 gzips by file suffix and osmnx.load_graphml
                                 reads it back directly)
    <out-dir>/<layer>.gpkg       one GeoPackage per cached feature layer

Only the data the pipeline reads is kept: node x/y, edge geometry/highway,
all graph-level attributes (crs, simplified, ...), and the geometry column of
each feature layer (prepare_render_data, _polygon_layer and _line_segments
read nothing else). Layers with no cache file (forest, rail: empty Overpass
results are never cached) are skipped.

GeoPackage rather than GeoJSON: GeoPackage stores geometries as WKB, so
float64 coordinates survive the round trip bit-for-bit. GDAL's GeoJSON
writer rounds coordinates, which could shift rendered edges by sub-pixel
amounts and make the golden image depend on the writer settings. Mixed Polygon /
MultiPolygon layers are written with promote_to_multi=False so every
geometry reads back with its original type and WKB; the spatial index is
skipped (unused, and it adds ~24 KB per file).

The source cache is only read, never modified.

CLI switches
------------
--cache-dir PATH   Source cache directory (default: cache).
--out-dir PATH     Fixture output directory (default: test/fixtures/venice).
-v, --verbose      Print step-level progress and file sizes.
--dryrun           Load and check the pickles, print the plan; write nothing.

Exit codes: 0 ok, 2 a required cache file is missing.
"""

import argparse
import pickle
import sys
from pathlib import Path

import geopandas as gpd
import networkx as nx
import osmnx as ox

LAT = 45.4371908
LON = 12.3345898
DIST = 666.6666666666666

# Layer name -> cache key suffix (joined tag keys, as in fetch_features).
FEATURE_LAYERS: dict[str, str] = {
    "water": "natural_waterway",
    "parks": "leisure_landuse",
    "farmland": "landuse",
    "grass": "landuse_natural",
}
NODE_ATTRS = ("x", "y")
EDGE_ATTRS = ("geometry", "highway")


def log(verbose: bool, msg: str) -> None:
    if verbose:
        print(msg, file=sys.stderr)


def load_pickle(path: Path) -> object:
    # The user's own cache, written by maptoposter.cache.cache_set.
    with path.open("rb") as f:
        return pickle.load(f)


def slim_graph(g: nx.MultiDiGraph) -> nx.MultiDiGraph:
    """Copy of g with only the node/edge attributes the pipeline reads."""
    out = nx.MultiDiGraph(**g.graph)
    for n, d in g.nodes(data=True):
        out.add_node(n, **{a: d[a] for a in NODE_ATTRS})
    for u, v, k, d in g.edges(keys=True, data=True):
        out.add_edge(u, v, key=k, **{a: d[a] for a in EDGE_ATTRS if a in d})
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Convert cached Venice pickles into test fixtures.")
    p.add_argument("--cache-dir", type=Path, default=Path("cache"))
    p.add_argument("--out-dir", type=Path, default=Path("test/fixtures/venice"))
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--dryrun", action="store_true")
    args = p.parse_args(argv)
    v: bool = args.verbose
    cache_dir: Path = args.cache_dir
    out_dir: Path = args.out_dir

    graph_pkl = cache_dir / f"graph_{LAT}_{LON}_{DIST}.pkl"
    if not graph_pkl.is_file():
        print(f"error: missing {graph_pkl}", file=sys.stderr)
        return 2
    g = load_pickle(graph_pkl)
    if not isinstance(g, nx.MultiDiGraph):
        print(f"error: {graph_pkl} is not a MultiDiGraph", file=sys.stderr)
        return 2
    log(v, f"graph: {len(g.nodes)} nodes, {len(g.edges)} edges")

    layers: dict[str, gpd.GeoDataFrame] = {}
    for name, suffix in FEATURE_LAYERS.items():
        pkl = cache_dir / f"{name}_{LAT}_{LON}_{DIST}_{suffix}.pkl"
        if not pkl.is_file():
            print(f"error: missing {pkl}", file=sys.stderr)
            return 2
        gdf = load_pickle(pkl)
        if not isinstance(gdf, gpd.GeoDataFrame):
            print(f"error: {pkl} is not a GeoDataFrame", file=sys.stderr)
            return 2
        layers[name] = gpd.GeoDataFrame(geometry=gdf.geometry.reset_index(drop=True), crs=gdf.crs)
        log(v, f"{name}: {len(gdf)} rows, crs={gdf.crs}")

    targets = [out_dir / "graph.graphml.gz"] + [out_dir / f"{n}.gpkg" for n in layers]
    if args.dryrun:
        print("plan (dryrun, nothing written):\n  " + "\n  ".join(str(t) for t in targets))
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    ox.save_graphml(slim_graph(g), targets[0])
    for name, gdf in layers.items():
        path = out_dir / f"{name}.gpkg"
        path.unlink(missing_ok=True)  # GPKG driver appends to an existing file
        gdf.to_file(path, layer=name, driver="GPKG", promote_to_multi=False, SPATIAL_INDEX="NO")
    for t in targets:
        log(v, f"wrote {t} ({t.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
