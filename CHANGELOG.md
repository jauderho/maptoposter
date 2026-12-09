# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased] - Community Contributions

### Added
- **Optional native PNG encoder** - the `maptoposter-native` Rust extension (`native/`, see README) encodes the PNG image data on up to 4 threads, with no full-size copy of the scanlines. The decoded pixels are the same, and files are about 0.15% larger. Wall time: Boston 0.62 → 0.57 s, Tokyo 0.87 → 0.79 s, San Francisco `--topo --dpi 600` 1.26 → 1.01 s; CPU time and peak memory are not higher. Without the extension, or with `MAPTOPOSTER_NATIVE=0`, the output is the same as before
  - **Native PNG poster drawing** - with the extension, PNG posters are drawn by a Rust port of matplotlib's Agg rasterizer (`maptoposter-rs/`): the map layers from the prepared bundle file, the fades, the divider and the text as matplotlib's own glyph bitmaps. The file is byte-identical to the matplotlib drawing (checked on Boston, Hong Kong, New York and Tokyo, all 17 themes, `--road-twins keep`, `--no-text`, a non-Latin title, `--dpi 600` and a custom `layers.json`). Paired runs (M2, offline, 9 rounds, medians): CPU 57-145 ms lower per poster (Tokyo `--dpi 600`: 289 ms), wall time 0.16-0.35 s lower (Tokyo `--dpi 600`: 0.72 s), peak memory 87-98 MiB lower (Tokyo `--dpi 600`: 310 MiB); Boston `--all-themes`: CPU 13.5 → 11.3 s, wall 2.72 → 2.27 s. `--topo` posters are drawn natively too (hillshade and contours), byte-identical (San Francisco, 4 themes, `--dpi 300` and `600`); paired runs (M2, offline, 9 rounds, medians): San Francisco `--topo` CPU 0.69 → 0.62 s, wall 0.63 → 0.45 s, peak memory 327 → 231 MiB; at `--dpi 600` CPU 1.29 → 1.09 s, wall 0.94 → 0.59 s, peak memory 881 → 497 MiB. `--gpx` routes are drawn natively too, byte-identical (Boston, 2 themes, `--dpi 300` and `600`); paired runs (M2, offline, 7 rounds, medians), Boston `--gpx`: CPU 0.75 → 0.69 s, wall 0.71 → 0.53 s, peak memory 315 → 228 MiB; at `--dpi 600` CPU 1.28 → 1.13 s, wall 1.08 → 0.65 s, peak memory 802 → 498 MiB. `--road-render separate` posters (also `--max-quality`) are drawn natively too, one path per road edge, byte-identical (Boston and Tokyo, 3 themes, `--road-twins keep` and `drop`, `--dpi 600`); paired runs (M2, offline, 7 rounds, medians): Tokyo `--road-render separate` CPU 1.81 → 1.40 s, wall 1.76 → 1.03 s, peak memory 372 → 321 MiB; at `--dpi 600` CPU 2.43 → 1.90 s, wall 2.18 → 1.18 s, peak memory 825 → 557 MiB. SVG, PDF, a transparent theme background and uncached data stay on matplotlib, with the same output as before; a failed native drawing logs a warning and falls back to matplotlib. `MAPTOPOSTER_NATIVE_RENDER=0` draws with matplotlib and keeps the native PNG encoder
  - **`--all-themes` in one process** - with the extension, the native PNG posters of `--all-themes` are rendered in the main process: the main thread builds and captures each theme's figure (about 15 ms per poster), and a thread pool runs the native renders, which release the GIL (one thread per render, one render per CPU, at most two captures waiting). Themes the native renderer does not draw (SVG, PDF, a transparent background) still go to the worker processes; a failed native render logs a warning and matplotlib draws that poster. Same files as before (Boston, Hong Kong, New York and Tokyo, all 17 themes; also with a transparent test theme and with `MAPTOPOSTER_NATIVE_RENDER=0`). Paired runs (M2, offline, 7 rounds, medians, 1-minute load < 2.5): Boston wall 3.48 → 1.97 s, CPU 17.6 → 6.4 s, peak memory of the process tree 2.60 → 1.61 GiB; Tokyo wall 5.79 → 3.29 s, CPU 24.2 → 11.2 s, peak memory 3.07 → 2.35 GiB
  - **Capture cache** - the capture of each native poster (layout JSON, text, fade, divider and route records; the PNG Software text) is kept in `CACHE_DIR/captures` (about 0.24 MB per poster, flat versioned file, never unpickled; `maptoposter/render/CAPTURE_FORMAT.md`). The key is a SHA-256 of every input of the capture: theme, all render options, font files, `--gpx` and `--topo` data, the bundle file, matplotlib and other versions, user `matplotlibrc` files and the maptoposter source. A later run renders from it with no capture; if every poster of the run is cached, matplotlib is not imported. A bad file is a miss with a warning, and is written again. Same file bytes (SHA-256, Boston and Tokyo, all 17 themes, and Boston `noir`). Paired runs (M2, offline, 7 rounds, medians): Boston `--all-themes` wall 1.72 → 0.91 s, CPU 5.97 → 5.01 s; Tokyo `--all-themes` wall 2.41 → 1.55 s, CPU 9.74 → 8.78 s; Boston one poster wall 0.92 → 0.15 s, CPU 1.06 → 0.29 s, peak memory 231 → 164 MiB. A run that captures (cold cache) is the same as before (wall +0.00-0.05 s). `MAPTOPOSTER_CAPTURE_CACHE=0` turns it off
  - **Capture templates** - one capture per map, size and text plus the place of each theme color in it (`CACHE_DIR/capture_templates`, flat versioned file, never unpickled; `maptoposter/render/CAPTURE_FORMAT.md`). A run that captures writes it: it captures the poster once more with a probe theme, and keeps the template only if every difference is a theme color and the template gives back both captures byte for byte. On a capture cache miss, the capture of a theme with the same keys and `#RRGGBB` colors is derived from it with no matplotlib (the fades from matplotlib's nearest resampling in premultiplied float32, tested for every channel value and alpha), and written to the capture cache. A theme with another color form or other keys, `--topo` and `--gpx` are captured as before, each theme on its own. A bad template, or one whose probe capture does not match its recorded SHA-256, is a miss and is written again. Same file bytes (SHA-256 against `MAPTOPOSTER_NATIVE_RENDER=0`: Tokyo and Boston `--all-themes`, Tokyo `--road-render separate`, Boston `--no-text`, a Tokyo poster, Tokyo `--gpx`, and all 17 themes derived from a `noir` template; tests: every theme and random themes, with optional keys). Paired runs (M2, offline, 7 rounds, medians, 1-minute load < 2.5, a busy machine): Tokyo `--all-themes` with the template and no capture 2.08 → 0.91 s wall, 6.06 → 4.57 s CPU; Boston 1.85 → 0.72 s, 4.62 → 3.45 s. A run that captures derives the other themes of the run from the template it writes: Tokyo 2.08 → 2.12 s wall, 6.06 → 5.74 s CPU; Boston 1.85 → 1.72 s, 4.62 → 4.36 s; one Tokyo poster 1.27 → 1.18 s; peak memory +23-33 MiB. A run from the capture cache is the same (9 rounds: Tokyo 0.93 → 0.91 s, Boston 0.73 → 0.73 s)
- **uv package manager support** ([PR #20](https://github.com/originalankur/maptoposter/pull/20))
  - Added `pyproject.toml` with project metadata and dependencies
  - Added `uv.lock` for reproducible builds
  - Added shebang to `create_map_poster.py` for direct execution
  - Updated README with uv installation instructions
- **Python version specification** - `requires-python = ">=3.11"` in pyproject.toml (fixes [#79](https://github.com/originalankur/maptoposter/issues/79))
- **Coordinate override** - `--latitude` and `--longitude` arguments to override the geocoded center point (existing from upstream PR #106, clarifies [#100](https://github.com/originalankur/maptoposter/issues/100))
  - Still requires `--city` and `--country` for display name
  - Useful for precise location control
- **Road rendering options** - `--road-render {combined,separate}` and `--road-twins {drop,keep}` (see README, Road Rendering)
  - Default `combined` + `drop`: one path per road class, each two-way street drawn once, thin roads slightly wider to keep the same visual weight
  - Tokyo (`-d 18000`) render step: about 2.2 s → 0.9 s CPU; warm re-render in total 3.6 s → 1.8 s CPU (with `prepared_v4`)
  - `--road-render separate --road-twins keep` gives the output of earlier versions
- **No-text option** - `--no-text` leaves out the city, country and coordinates text and the divider line; the OpenStreetMap attribution stays
- **GPX route overlay** - `--gpx PATH` (repeatable) draws GPX 1.0/1.1 tracks and routes on the poster, in the optional theme key `route` (fallback `text`). DOCTYPE declarations are rejected, so entity expansion attacks fail fast (idea from upstream [PR #224](https://github.com/originalankur/maptoposter/pull/224))
- **Topographic layer** - `--topo` draws contour lines and a hillshade from AWS Terrain Tiles elevation data (cached in `cache/terrain/`), and `--contour-interval METRES` sets the contour interval (default: automatic). See README, Topographic layer
- **3D-printable model** - `--format stl` writes a watertight binary STL of the map area: terrain relief on a solid base, roads and `--gpx` routes raised, water lowered. `--model-width-mm`, `--mesh-resolution-mm`, `--base-mm` and `--z-exaggeration` set its size and heights. See README, 3D-printable model

- **Overpass fallback endpoints** - `overpass-api.de` stays the primary; failed requests go to `ovp.dresel.systems` (regional), `overpass.private.coffee` and `api.overpass.ch` (with `OVERPASS_CH_TOKEN`)
  - Per-endpoint concurrency and rate limits, `Retry-After` backoff, and a circuit breaker per run
  - `--overpass-url` sets the primary endpoint; `--dryrun` reports the endpoint order
  - Overpass responses and osmnx cache files are decoded and written with `msgspec` (new dependency)
    - Same cache file, `use_cache` and remark rules as osmnx; osmnx reads the files
    - Cache files are compact UTF-8 JSON, not byte-identical to osmnx's `json.dumps` output (Tokyo streets: 48.62 MB → 43.26 MB)
    - A cache file that msgspec cannot decode is read with `json`, as osmnx does; a corrupt file still fails as in osmnx
    - A response that is not UTF-8 or holds `NaN`/`Infinity` is now not a complete result and goes to the next endpoint
- **Geofabrik Postpass as an opt-in last fallback** (`--postpass`, `MAPTOPOSTER_POSTPASS=1`, `--postpass-url`)
  - Off by default; used only after every Overpass endpoint failed
  - One request at a time, its own User-Agent, index-first queries, results in the normal caches
  - Street networks are built from the same node ids as Overpass data; feature layers come from one combined query per area
- **`maptoposter` command** - `uvx --from git+https://github.com/jauderho/maptoposter maptoposter` or `uv tool install` (ideas from upstream [PR #145](https://github.com/originalankur/maptoposter/pull/145) and [PR #212](https://github.com/originalankur/maptoposter/pull/212))
  - The wheel includes the themes, the Roboto fonts and `layers.json`; the same files in the working directory are used in their place
  - Build backend is now hatchling
- **SVG layers** - `--svg-layers` (with `--format svg`) puts each road class, map layer, fade and text item in its own named Inkscape layer with a stable id, for pen plotters, laser cutters and vector editors
- **PNG resolution** - `--dpi N` (72–1200, default 300) sets the PNG resolution; svg and pdf ignore it. A PNG of more than 300 million pixels is a usage error
- **Maximum quality** - `--max-quality` changes the defaults to `--dpi 600`, `--road-render separate --road-twins keep`, a finer elevation grid for `--topo` and `--format stl` (1024 cells, at most 256 tiles, zoom 15) and `--mesh-resolution-mm 0.1`. Options given on the command line still win. `--dryrun` marks the values it set. See README, Maximum quality

### Fixed
- **No hillshade in `--topo` SVG and PDF** - the fast PNG hillshade drawing skipped the plain drawing for other formats
- **Wheel without program modules** - the wheel had only `create_map_poster.py`; it now also has `font_management`, `overpass_fallback`, `postpass` and `street_network` (relates to upstream [PR #237](https://github.com/originalankur/maptoposter/pull/237))
- **Z-order bug** - Roads now render above parks and water features (fixes [#39](https://github.com/originalankur/maptoposter/issues/39), relates to [PR #42](https://github.com/originalankur/maptoposter/pull/42))
  - Water layer: `zorder=1` → `zorder=0.5`
  - Parks layer: `zorder=2` → `zorder=0.8`
  - Roads remain at `zorder=2` (matplotlib default), ensuring proper layering
- **Text scaling for landscape orientations** - Font size now scales based on `min(height, width)` instead of just width (fixes [#112](https://github.com/originalankur/maptoposter/issues/112))
- **Feature cache for empty and failed layers**
  - A layer with no features in the area (e.g. no rail in Venice) is now cached as empty, so it is not fetched from Overpass again
  - A failed layer fetch no longer gets saved in the prepared render cache; the poster renders without it, a warning names it, and the next run retries
  - `--all-themes` renders sequentially from memory when the prepared render cache was not written
- **Atomic cache writes** - a cache entry is written to a temporary file and then renamed into place
  - A crash or a failed write no longer leaves a partial cache file that makes the next run fail; the old entry stays

### Changed
- **Native posters rendered in PNG row chunks** - the native renderer draws each 2 MiB chunk of PNG rows into its own buffer and compresses it at once; the full RGBA canvas is never held. Same file bytes (SHA-256: Tokyo and Boston `--all-themes` and one poster, warm and cold capture cache, `--road-render separate`, `--dpi 72` and `150`, four stress cities at `-d 8000` and `-d 18000`). Paired runs (M2, offline, 7 rounds, medians, 1-minute load < 2.5): Tokyo `--all-themes` peak memory 724 → 304 MiB (warm) and 772 → 348 MiB (cold), Boston 628 → 266 MiB and 650 → 299 MiB, one poster 48-71 MiB less; wall time 0.00-0.04 s lower
- **`maptoposter` package** - `font_management.py`, `terrain.py`, `model3d.py`, `street_network.py`, `overpass_fallback.py` and `postpass.py` moved to `maptoposter/` (`fonts.py`, `terrain.py`, `model3d.py`, `fetch/street_network.py`, `fetch/overpass.py`, `fetch/postpass.py`). Existing caches still load, with no download
- **Core modules** - the `CACHE_DIR` setting, the logging setup and the pickle cache moved from `create_map_poster.py` to `maptoposter/config.py`, `maptoposter/log.py` and `maptoposter/cache.py`. No change to output, log lines or the cache
- **Data modules** - themes, the layer config, road classes, geocoding, the GPX parser, the OSM downloads and the `--ocean` dataset moved from `create_map_poster.py` to `maptoposter/themes.py`, `layers.py`, `road_classes.py`, `geocode.py`, `gpx.py`, `fetch/osm.py` and `fetch/ocean.py`. No change to output, log lines or the cache
- **Prepare module** - projection, the flat road arrays, the reverse twin flags and `prepare_render_data` moved from `create_map_poster.py` to `maptoposter/prepare.py`. No change to output, log lines or the cache
- **Render package** - `render_poster` and the drawing code moved from `create_map_poster.py` to `maptoposter/render/` (`poster.py`, `areas.py`, `roads.py`, `terrain.py`, `routes.py`, `fades.py`, `text.py`, `png.py`, `svg.py`). `render_poster` calls one function per layer, in the same order. No change to output, log lines or the cache
- **CLI module** - the command line moved from `create_map_poster.py` to `maptoposter/cli.py`, and the `--all-themes` worker to `maptoposter/parallel.py`. `python -m maptoposter` runs it too; `python create_map_poster.py` still works; the `maptoposter` command runs `maptoposter.cli:main`. No change to options, output, log lines or the cache
- **Package layout** - the program modules are in the `maptoposter/` package. Run it with `python -m maptoposter`, the `maptoposter` command or `python create_map_poster.py`; the 15-line `create_map_poster.py` shim stays in the repository and the sdist. The wheel no longer has top-level modules, only `maptoposter/` and `maptoposter_data/`
- **Render options** - `render_poster` and the `--all-themes` worker take one frozen `RenderOptions` (`maptoposter/options.py`) with the render settings of the run, not a long list of arguments. No change to options, output, log lines or the cache
- **Prepared render bundle `prepared_v4`** - road edges are stored as flat arrays (coordinates, offsets, class codes) with one reverse-twin flag per edge
  - Tokyo (`-d 18000`): bundle 30.3 MB → 20.5 MB, load 0.61 s → 0.02 s CPU, write 1.25 s → 0.03 s CPU, memory added by the load 304 MB → 29 MB
  - Old `prepared_v3_*` bundles are not read. The next run builds `prepared_v4` from the cached raw data, with no download. You can delete `cache/prepared_v3_*.pkl`
- **Prepared render bundle `prepared_v5`** - the bundle is a flat, versioned file of 64-byte aligned little-endian arrays (`maptoposter/BUNDLE_FORMAT.md`), not a pickle. It is memory-mapped and never unpickled, so a cache file cannot run code. Polygon and line layers are stored as vertex arrays with offsets; the renderers get the same data as before, and the posters are byte-identical
  - Warm load: Tokyo 12.0 → 2.9 ms, Boston 4.1 → 2.6 ms; files about 1-3% smaller
  - A truncated or invalid bundle file is a cache miss: a warning, then a rebuild that replaces it
  - Old `prepared_v4_*` bundles are not read. The next run builds `prepared_v5` from the cached raw data, with no download. You can delete `cache/prepared_v4_*.pkl`
  - `maptoposter-rs` reads the format (`mtp-render bundle-info BUNDLE.mtpb`)
- **Raw feature layer cache `features_v1`** - each feature layer (water, parks, rail, ...) is cached as a flat, versioned file of its geometries (WKB) and CRS (`*.features_v1.mtpf`, format in `maptoposter/features.py`), not as a GeoDataFrame pickle. It is never unpickled
  - A prepare from cached raw data imports neither geopandas nor pandas; the street CRS is found with shapely and pyproj only. Same bundle and same posters
  - First poster from cached raw data (prepared bundle missing, noir): Tokyo (`-d 18000`) 1.21 → 1.02 s CPU, peak memory 579 → 481 MB; Boston (`-d 8000`) 0.87 → 0.73 s CPU, 409 → 361 MB
  - Existing GeoDataFrame pickles are still read, with no download; the first run also writes them as `features_v1` files and keeps the pickles
  - A truncated or invalid `features_v1` file is a cache miss: a warning, then the pickle or a new download
- **Lint with ruff** - CI runs `ruff check` (its default rules) instead of flake8, and the `lint` group has ruff in place of flake8. The code is clean under ruff; each deliberate broad `except Exception` has a `noqa` with its reason
- **Faster, smaller PNG output** - the PNG is encoded with zlib and no PNG row filter, not with Pillow's adaptive filter
  - Same pixels; files are about 35% smaller (Tokyo `-d 18000`, noir: 13.6 MB → 8.7 MB)
  - Encode after the draw: 0.31 s → 0.23 s CPU for Tokyo, 0.26 s → 0.18 s for Boston
- **New dependency `zlib-ng`** - the PNG zlib stream comes from zlib-ng; same pixels, about half the deflate time
  - Encode after the draw for Tokyo: 0.21 s → 0.11 s CPU; files about 30% larger than with the `zlib` module (8.7 MB → 11.4 MB), still smaller than before (13.6 MB)
- **Hillshade blended in bands of rows** - the PNG hillshade upsample and blend work on 64 rows at a time; same pixels, much less temporary memory at high dpi (600 dpi: 0.75 s → 0.26 s CPU)
- **`--ocean` reads the water polygons without GDAL** - a small shapefile reader (`maptoposter/fetch/shapefile.py`, numpy and shapely only) streams the `.shp` out of the cached zip; `pyogrio` is no longer a direct dependency (it is still installed, because geopandas requires it). Same clipped polygons and same pixels
  - Read of the global dataset for one city: about 4.3 s → 2.7 s CPU; first `--ocean` poster for Boston (`-d 8000`) from cached data: 5.5 s → 3.9 s CPU
- Updated `.gitignore` with poster outputs, Python build artifacts, IDE files, and OS-specific files
- **Faster street network build** - `street_network.py` builds the road network directly from the Overpass response, without a networkx graph
  - Same roads, draw order and coordinates as `osmnx.graph_from_point`; the download still goes through osmnx (settings, rate limit, response cache)
  - First poster for Tokyo (`-d 18000`) from cached data: 34.3 s → 5.2 s CPU, peak memory 1.7 GB → 1.1 GB
  - Posters are now reproducible: a road with mixed `highway` tags after simplification gets its highest road class, where osmnx picked one at random per process
  - New raw cache `streets_v1_*`; existing `graph_*` caches are still used, with no new download
  - Falls back to `osmnx.graph_from_point` with a warning if osmnx is not 2.2.x or networkx is not 3.7.x, if osmnx lacks a private function or setting that the builder uses, or if the builder fails with an internal error
  - A partial Overpass response (with a `remark`) is now an error and is not cached; so is an element with a wrongly typed id, coordinate or node list
  - An unreadable street network cache file is ignored with a warning and fetched again
- Removed unused `pytz`, `six` and `scipy` pins; no dependency requires them on Python 3.15
- CI uses `actions/checkout@v7` and `astral-sh/setup-uv@v10`, and installs the locked environment with `uv sync --locked --all-groups` instead of pip
  - Lint and type-check tools (flake8, pylint, mypy, ty, types-requests) are in a locked `lint` dependency group
  - pip-audit checks the exported, hashed lock file
- Dependabot (`.github/dependabot.yml`) updates the uv dependencies and GitHub Actions weekly; Python releases must be at least 2 days old
  - `[tool.uv] exclude-newer = "2 days"` applies the same 2-day gate to `uv lock` and keeps `uv.lock` valid with or without a user uv config
- Dependencies use version ranges instead of exact pins, so minor and patch releases install automatically
  - Packages at 1.0 or later: `>=X.Y.Z,<X+1` (for example `matplotlib>=3.11.2,<4`)
  - 0.x packages: patch releases only, `>=0.Y.Z,<0.(Y+1)` (for example `pyogrio>=0.13.0,<0.14`)
  - Calendar-versioned `certifi` and `tzdata`: no upper bound
  - `uv.lock` still pins exact versions for reproducible local installs

---

## [0.3.0] - 2026-01-27 (Maintainer: @originalankur)

### Added
- **Custom coordinates support** - `--latitude` and `--longitude` arguments ([#106](https://github.com/originalankur/maptoposter/pull/106))
- **Emerald theme** - Lush dark green aesthetic with mint accents ([#114](https://github.com/originalankur/maptoposter/pull/114))
- **GitHub Actions** - PR checks workflow ([#98](https://github.com/originalankur/maptoposter/pull/98))
- **Conflict labeling** - Auto-label PRs with merge conflicts

### Changed
- **Default theme** changed from `feature_based` to `terracotta` ([#131](https://github.com/originalankur/maptoposter/pull/131))
- **Default distance** changed from 12000m to 18000m ([#128](https://github.com/originalankur/maptoposter/pull/128))
- **Max dimensions** enforced at 20 inches for width/height (supports up to 4K resolution) ([#128](https://github.com/originalankur/maptoposter/pull/128), [#129](https://github.com/originalankur/maptoposter/pull/129))

### Removed
- `feature_based` theme ([#131](https://github.com/originalankur/maptoposter/pull/131))

### Fixed
- Cache directory handling ([#109](https://github.com/originalankur/maptoposter/pull/109))
- Dynamic font scaling based on poster width

---

## [0.2.1] - 2026-01-18 (Maintainer: @originalankur)

### Added
- **SVG/PDF export** - `--format` flag for vector output ([#57](https://github.com/originalankur/maptoposter/pull/57))
- **Variable poster dimensions** - `-W` and `-H` arguments ([#59](https://github.com/originalankur/maptoposter/pull/59))
- **Caching** - Downloaded OSM data is now cached locally
- **Rate limiting** - 0.3s delay between API requests

### Fixed
- Map warping issues with variable dimensions ([#59](https://github.com/originalankur/maptoposter/pull/59))
- Edge nodes retention for complete road networks ([#27](https://github.com/originalankur/maptoposter/pull/27))
- Point geometry filtering to prevent dots on maps
- Dynamic font size adjustment for long city names
- Nominatim timeout increased to 10 seconds

### Changed
- Graph projection to linear coordinates for proper aspect ratio
- Improved cache handling with hashed filenames and error handling

---

## [0.2.0] - 2026-01-17 (Tag: v0.2)

### Added
- Example poster images in README
- Initial theme collection

---

## [0.1.0] - 2026-01-17 (Initial Release)

### Added
- Initial maptoposter source code
- README with usage instructions
- 17 built-in themes:
  - autumn, blueprint, contrast_zones, copper_patina
  - forest, gradient_roads, japanese_ink, midnight_blue
  - monochrome_blue, neon_cyberpunk, noir, ocean
  - pastel_dream, sunset, terracotta, warm_beige
- Core features:
  - City/country based map generation
  - Customizable themes via JSON
  - Road hierarchy coloring
  - Water and park feature rendering
  - Typography with Roboto font
  - Coordinate display
  - OSM attribution
