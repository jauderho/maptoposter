# City Map Poster Generator

Generate beautiful, minimalist map posters for any city in the world.

<img src="posters/singapore_neon_cyberpunk_20260118_153328.png" width="250">
<img src="posters/dubai_midnight_blue_20260118_140807.png" width="250">

## Examples

| Country      | City           | Theme           | Poster |
|:------------:|:--------------:|:---------------:|:------:|
| USA          | San Francisco  | sunset          | <img src="posters/san_francisco_sunset_20260118_144726.png" width="250"> |
| Spain        | Barcelona      | warm_beige      | <img src="posters/barcelona_warm_beige_20260118_140048.png" width="250"> |
| Italy        | Venice         | blueprint       | <img src="posters/venice_blueprint_20260118_140505.png" width="250"> |
| Japan        | Tokyo          | japanese_ink    | <img src="posters/tokyo_japanese_ink_20260118_142446.png" width="250"> |
| India        | Mumbai         | contrast_zones  | <img src="posters/mumbai_contrast_zones_20260118_145843.png" width="250"> |
| Morocco      | Marrakech      | terracotta      | <img src="posters/marrakech_terracotta_20260118_143253.png" width="250"> |
| Singapore    | Singapore      | neon_cyberpunk  | <img src="posters/singapore_neon_cyberpunk_20260118_153328.png" width="250"> |
| Australia    | Melbourne      | forest          | <img src="posters/melbourne_forest_20260118_153446.png" width="250"> |
| UAE          | Dubai          | midnight_blue   | <img src="posters/dubai_midnight_blue_20260118_140807.png" width="250"> |
| USA          | Seattle        | emerald         | <img src="posters/seattle_emerald_20260124_162244.png" width="250"> |

## Installation

Requires Python 3.15 or later.

### With uv (Recommended)

Make sure [uv](https://docs.astral.sh/uv/) is installed. Running the script by prepending `uv run` automatically creates and manages a virtual environment.

```bash
# First run will automatically install dependencies
uv run ./create_map_poster.py --city "Paris" --country "France"

# Or sync dependencies explicitly first (using locked versions)
uv sync --locked
uv run ./create_map_poster.py --city "Paris" --country "France"
```

### As a command (uvx)

Run it without a checkout, or install it as the `maptoposter` command:

```bash
uvx --from git+https://github.com/jauderho/maptoposter maptoposter --city "Paris" --country "France"

uv tool install git+https://github.com/jauderho/maptoposter
maptoposter --list-themes
```

The package includes the themes, the Roboto fonts and `layers.json`. A `themes/`, `fonts/` or `layers.json` in the working directory is used in their place. `cache/`, `posters/` and downloaded Google Fonts (`fonts/cache/`) go to the working directory.

### With pip + venv

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Native extension (optional)

`native/` holds `maptoposter-native`, an optional Rust extension (PyO3, maturin) with faster versions of some steps. maptoposter uses it when it is installed, else its pure Python code. The posters look the same. `uv sync` does not install it and does not need a Rust toolchain.

To use it, install [Rust](https://rustup.rs/) 1.98 or later, then build it into the project environment:

```bash
uv sync --all-groups
uv pip install ./native          # builds with cargo; run again after a change in native/ or maptoposter-rs/
uv run --no-sync pytest
```

The extension is not in `uv.lock`: `uv sync` removes it, so install it again after a sync. `uv run --no-sync` runs without a sync.

What it does now:

- It draws PNG posters (`maptoposter-rs/`, a Rust port of matplotlib's Agg rasterizer): the map layers from the prepared bundle file, then the fades, the text (glyph bitmaps from matplotlib's own font rendering) and the divider, on up to 4 threads. The file is byte-identical to the one matplotlib draws with the extension's PNG encoder, in less time and memory (Tokyo `-d 18000`, warm: 0.88 → 0.16 s wall time, 0.85 → 0.36 s CPU, 390 → 137 MB peak memory). It draws `--topo` posters (the hillshade and the contour lines) and `--gpx` routes too. It draws `--road-render separate` posters (`--max-quality`) too, one path per road edge. With `--all-themes` it draws the PNG posters of all themes in one process, one render thread per poster and one poster per CPU at a time (Boston, warm: 2.24 → 0.45 s wall time, 13.0 → 2.9 s CPU; Tokyo: 3.20 → 0.62 s wall time). Posters it does not draw are drawn by matplotlib, as without the extension: SVG and PDF, a theme with a transparent background, and data that is not in the bundle cache (a failed layer fetch). If the native drawing fails, maptoposter logs a warning and matplotlib draws the poster.
- It encodes the PNG image data (opaque backgrounds) on up to 4 threads, without a full-size copy of the image. The pixels are the same; the file bytes are not (the file is about 0.1% larger).
- It keeps the capture of each natively drawn poster (the layout, and the text, fade, divider and route records that matplotlib makes for it) in `CACHE_DIR/captures`, about 0.25 MB per Boston poster. A later run with the same inputs renders from it with no capture. If every poster of the run is in the cache, maptoposter does not import matplotlib at all. The file name is a hash of every input of the capture (theme, options, fonts, `--gpx` and `--topo` data, the bundle file, the matplotlib version and the maptoposter code, see `maptoposter/render/CAPTURE_FORMAT.md`), so a change gives a new capture. Same file bytes. Old captures are not removed: delete `CACHE_DIR/captures` to free the space.
- It keeps one capture template per map, size and text in `CACHE_DIR/capture_templates`: one capture plus the place of each theme color in it. A run that captures writes it, with one more capture (a probe theme with other colors). After that, the capture of any theme with the same theme keys and `#RRGGBB` colors is derived from the template with no matplotlib. So a run of other themes on a map that was drawn before renders as from the capture cache. Tokyo `--all-themes` with no capture cached: 2.08 → 0.91 s wall, 6.06 → 4.57 s CPU (M2, offline, medians of 7 paired runs). The derived capture is written to `CACHE_DIR/captures`. A theme with a named color, other keys, `--topo` and `--gpx` are captured with matplotlib, as before. Same file bytes. Delete `CACHE_DIR/capture_templates` to free the space.

Three switches, for example to compare the results:

| Variable | Effect |
|---|---|
| `MAPTOPOSTER_NATIVE=0` | No part of the extension is used: the pure Python code, as without it. |
| `MAPTOPOSTER_NATIVE_RENDER=0` | matplotlib draws the PNG posters; the PNG encoder stays native. Same file bytes as the native drawing. |
| `MAPTOPOSTER_CAPTURE_CACHE=0` | No capture cache and no capture templates: no reads, no writes. Same file bytes. |

`-v` logs why a poster is not drawn natively ("Native render: off (...)").

The extension uses the renderer library in `maptoposter-rs/` (crate `mtp-render`) for the drawing and the PNG encoder. To check the Rust code: `cd native && cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test` (set `PYO3_PYTHON=../.venv/bin/python` if the default `python3` is older than 3.15), and the same three commands in `maptoposter-rs/`.

## Usage

### Generate Poster

From a source checkout, with `uv`:

```bash
uv run ./create_map_poster.py --city <city> --country <country> [options]
```

Otherwise (pip + venv):

```bash
python create_map_poster.py --city <city> --country <country> [options]
python -m maptoposter --city <city> --country <country> [options]
```

Installed as a package (see [As a command](#as-a-command-uvx)), or run with `uvx`:

```bash
maptoposter --city <city> --country <country> [options]
```

All forms take the same options and give the same output. The examples below use `python create_map_poster.py`.

### Required Options

| Option | Short | Description |
|--------|-------|-------------|
| `--city` | `-c` | City name (used for geocoding) |
| `--country` | `-C` | Country name (used for geocoding) |

### Optional Flags

| Option | Short | Description | Default |
|--------|-------|-------------|---------|
| **OPTIONAL:** `--latitude` | `-lat` | Override latitude center point (use with --longitude) | |
| **OPTIONAL:** `--longitude` | `-long` | Override longitude center point (use with --latitude) | |
| **OPTIONAL:** `--country-label` | | Override country text displayed on poster | |
| **OPTIONAL:** `--theme` | `-t` | Theme name | terracotta |
| **OPTIONAL:** `--distance` | `-d` | Map radius in meters | 18000 |
| **OPTIONAL:** `--list-themes` | | List all available themes | |
| **OPTIONAL:** `--all-themes` | | Generate posters for all available themes | |
| **OPTIONAL:** `--width` | `-W` | Image width in inches | 12 (max: 20) |
| **OPTIONAL:** `--height` | `-H` | Image height in inches | 16 (max: 20) |
| **OPTIONAL:** `--dpi` | | PNG resolution in dots per inch (72–1200). Ignored for `svg` and `pdf`. A PNG of more than 300 million pixels (width × height × dpi²) is an error | 300 |
| **OPTIONAL:** `--max-quality` | | Best quality, more time and larger files: changes the defaults of `--dpi`, `--road-render`, `--road-twins`, `--mesh-resolution-mm` and the elevation grid. Options you give still win. See [Maximum quality](#maximum-quality---max-quality) | off |
| **OPTIONAL:** `--format` | `-f` | Output format: `png`, `svg`, `pdf`, or `stl` (a 3D-printable model, see [3D-printable model](#3d-printable-model---format-stl)) | png |
| **OPTIONAL:** `--model-width-mm` | | With `--format stl`: model width in mm (10–1000). The depth follows the `--width`/`--height` aspect | 150 |
| **OPTIONAL:** `--mesh-resolution-mm` | | With `--format stl`: grid spacing in mm (0.05–2) | 0.25 (0.1 with `--max-quality`) |
| **OPTIONAL:** `--base-mm` | | With `--format stl`: solid base under the lowest point, in mm (2–50) | 3 |
| **OPTIONAL:** `--z-exaggeration` | | With `--format stl`: vertical exaggeration of the relief (0.1–100) | 1.5 |
| **OPTIONAL:** `--svg-layers` | | With `--format svg` only: put each road class and map layer in its own named Inkscape layer. See [Output](#output) | off |
| **OPTIONAL:** `--ocean` | | Fill open sea/ocean areas (downloads a ~800MB dataset to `cache/` on first use) | off |
| **OPTIONAL:** `--topo` | | Draw contour lines and a subtle hillshade from AWS Terrain Tiles elevation data (tiles cached in `cache/terrain/`). See [Topographic layer](#topographic-layer---topo) | off |
| **OPTIONAL:** `--contour-interval` | | Contour interval in meters for `--topo` (must be > 0) | automatic (about 10–25 contours) |
| **OPTIONAL:** `--road-render` | | Road drawing: `combined` (one path per road class) or `separate` (one path per road edge). See [Road Rendering](#road-rendering) | combined |
| **OPTIONAL:** `--gpx` | | Draw the tracks and routes of a GPX file on the map. Repeat it for more files. See [GPX Routes](#gpx-routes---gpx) | |
| **OPTIONAL:** `--road-twins` | | Two-way streets: `drop` (draw each street once, thin roads slightly wider) or `keep` (draw once per direction). See [Road Rendering](#road-rendering) | drop |
| **OPTIONAL:** `--no-text` | | Leave out the city, country and coordinates text and the divider line. The "© OpenStreetMap contributors" attribution stays | off |
| **OPTIONAL:** `--verbose` | `-v` | Log DEBUG detail: coordinate source, cache hits/misses, CRS, feature counts, per-stage timings | off |
| **OPTIONAL:** `--overpass-url` | | Primary Overpass API endpoint (a URL ending in `/interpreter` is accepted). The fallback endpoints stay in place. See [Overpass Endpoints](#overpass-endpoints) | `https://overpass-api.de/api` |
| **OPTIONAL:** `--postpass` | | Opt in to Geofabrik Postpass as the last fallback (also `MAPTOPOSTER_POSTPASS=1`). See [Postpass (opt-in)](#postpass-opt-in) | off |
| **OPTIONAL:** `--postpass-url` | | Postpass interpreter URL, for example a self-hosted instance. Does not enable Postpass by itself | `https://postpass.geofabrik.de/api/interpreter` |
| **OPTIONAL:** `--dryrun` | | Validate arguments and report which cache entries exist, what would be fetched or written, the Overpass endpoint order and whether Postpass is on, then exit. No network access, cache writes, or poster writes | off |

### Multilingual Support - i18n

Display city and country names in your language with custom fonts from google fonts:

| Option | Short | Description |
|--------|-------|-------------|
| `--display-city` | `-dc` | Custom display name for city (e.g., "東京") |
| `--display-country` | `-dC` | Custom display name for country (e.g., "日本") |
| `--font-family` | | Google Fonts family name (e.g., "Noto Sans JP") |

**Examples:**

```bash
# Japanese
python create_map_poster.py -c "Tokyo" -C "Japan" -dc "東京" -dC "日本" --font-family "Noto Sans JP"

# Korean
python create_map_poster.py -c "Seoul" -C "South Korea" -dc "서울" -dC "대한민국" --font-family "Noto Sans KR"

# Arabic
python create_map_poster.py -c "Dubai" -C "UAE" -dc "دبي" -dC "الإمارات" --font-family "Cairo"
```

**Note**: Fonts are automatically downloaded from Google Fonts and cached locally in `fonts/cache/`.

### Resolution Guide (300 DPI)

Use these values for `-W` and `-H` to target specific resolutions:

| Target | Resolution (px) | Inches (-W / -H) |
|--------|-----------------|------------------|
| **Instagram Post** | 1080 x 1080 | 3.6 x 3.6 |
| **Mobile Wallpaper** | 1080 x 1920 | 3.6 x 6.4 |
| **HD Wallpaper** | 1920 x 1080 | 6.4 x 3.6 |
| **4K Wallpaper** | 3840 x 2160 | 12.8 x 7.2 |
| **A4 Print** | 2480 x 3508 | 8.3 x 11.7 |

### Usage Examples

#### Basic Examples

```bash
# Simple usage with default theme
python create_map_poster.py -c "Paris" -C "France"

# With custom theme and distance
python create_map_poster.py -c "New York" -C "USA" -t noir -d 12000
```

#### Multilingual Examples (Non-Latin Scripts)

Display city names in their native scripts:

```bash
# Japanese
python create_map_poster.py -c "Tokyo" -C "Japan" -dc "東京" -dC "日本" --font-family "Noto Sans JP" -t japanese_ink

# Korean
python create_map_poster.py -c "Seoul" -C "South Korea" -dc "서울" -dC "대한민국" --font-family "Noto Sans KR" -t midnight_blue

# Thai
python create_map_poster.py -c "Bangkok" -C "Thailand" -dc "กรุงเทพมหานคร" -dC "ประเทศไทย" --font-family "Noto Sans Thai" -t sunset

# Arabic
python create_map_poster.py -c "Dubai" -C "UAE" -dc "دبي" -dC "الإمارات" --font-family "Cairo" -t terracotta

# Chinese (Simplified)
python create_map_poster.py -c "Beijing" -C "China" -dc "北京" -dC "中国" --font-family "Noto Sans SC"

# Khmer
python create_map_poster.py -c "Phnom Penh" -C "Cambodia" -dc "ភ្នំពេញ" -dC "កម្ពុជា" --font-family "Noto Sans Khmer"
```

#### Advanced Examples

```bash
# Iconic grid patterns
python create_map_poster.py -c "New York" -C "USA" -t noir -d 12000           # Manhattan grid
python create_map_poster.py -c "Barcelona" -C "Spain" -t warm_beige -d 8000   # Eixample district

# Waterfront & canals
python create_map_poster.py -c "Venice" -C "Italy" -t blueprint -d 4000       # Canal network
python create_map_poster.py -c "Amsterdam" -C "Netherlands" -t ocean -d 6000  # Concentric canals
python create_map_poster.py -c "Dubai" -C "UAE" -t midnight_blue -d 15000     # Palm & coastline

# Radial patterns
python create_map_poster.py -c "Paris" -C "France" -t pastel_dream -d 10000   # Haussmann boulevards
python create_map_poster.py -c "Moscow" -C "Russia" -t noir -d 12000          # Ring roads

# Organic old cities
python create_map_poster.py -c "Tokyo" -C "Japan" -t japanese_ink -d 15000    # Dense organic streets
python create_map_poster.py -c "Marrakech" -C "Morocco" -t terracotta -d 5000 # Medina maze
python create_map_poster.py -c "Rome" -C "Italy" -t warm_beige -d 8000        # Ancient layout

# Coastal cities
python create_map_poster.py -c "San Francisco" -C "USA" -t sunset -d 10000    # Peninsula grid
python create_map_poster.py -c "Sydney" -C "Australia" -t ocean -d 12000      # Harbor city
python create_map_poster.py -c "Mumbai" -C "India" -t contrast_zones -d 18000 # Coastal peninsula

# River cities
python create_map_poster.py -c "London" -C "UK" -t noir -d 15000              # Thames curves
python create_map_poster.py -c "Budapest" -C "Hungary" -t copper_patina -d 8000  # Danube split

# Override center coordinates
python create_map_poster.py --city "New York" --country "USA" -lat 40.776676 -long -73.971321 -t noir

# List available themes
python create_map_poster.py --list-themes

# Generate posters for every theme
python create_map_poster.py -c "Tokyo" -C "Japan" --all-themes

# Road drawing of earlier versions (slower; see Road Rendering)
python create_map_poster.py -c "Tokyo" -C "Japan" -t noir --road-render separate --road-twins keep
```

### Distance Guide

| Distance | Best for |
|----------|----------|
| 4000-6000m | Small/dense cities (Venice, Amsterdam center) |
| 8000-12000m | Medium cities, focused downtown (Paris, Barcelona) |
| 15000-20000m | Large metros, full city view (Tokyo, Mumbai) |

## Map Layers

Non-road layers are declared in `layers.json` (edit it to add layers, change OSM tags, z-order, or colors — no code changes needed). The defaults render:

| Layer | OSM tags | Theme color key (fallback) |
|-------|----------|----------------------------|
| `water` | `natural=water/bay/strait`, `waterway=riverbank` | `water` |
| `farmland` | `landuse=farmland/orchard/vineyard` | `farmland` (`parks`) |
| `forest` | `landuse=forest`, `natural=wood` | `forest` (`parks`) |
| `grass` | `landuse=meadow/village_green/recreation_ground`, `natural=grassland` | `grass` (`parks`) |
| `parks` | `leisure=park`, `landuse=grass` | `parks` |
| `rail` | `railway=rail/subway/tram/light_rail` | `rail` (`road_secondary`) |

Existing themes don't define the new keys, so those layers fall back to the colors shown in parentheses. If neither the color key nor the fallback resolves, the layer is skipped.

### Ocean Fill (`--ocean`)

OSM's water tags don't cover the open sea, so coastal posters normally leave the ocean empty. `--ocean` fills it using OpenStreetMap's [pre-built water polygons](https://osmdata.openstreetmap.de/data/water-polygons.html):

```bash
python create_map_poster.py -c "San Francisco" -C "USA" -t blueprint -d 8000 --ocean
```

On first use this downloads a ~800MB global dataset into `cache/` (kept for future runs). The ocean is colored with the theme's `ocean` key, falling back to `water`.

### GPX Routes (`--gpx`)

`--gpx PATH` draws the GPS tracks and routes of a GPX 1.0 or 1.1 file (a run, a ride, a trip) on top of the roads. Give it more than once for more files:

```bash
python create_map_poster.py -c "Venice" -C "Italy" -t noir -d 3000 --gpx morning_run.gpx --gpx evening_walk.gpx
```

Each track segment and each route is one line. Waypoints are ignored. The line color is the theme's optional `route` key, or its `text` color. A bad file (no track or route points, a bad `lat`/`lon`, not XML, or a `DOCTYPE`) stops the run with a one-line error. If no route point is inside the map area, a warning is logged and the poster is still rendered.

### Topographic layer (`--topo`)

`--topo` draws contour lines and a subtle hillshade under the roads:

```bash
python create_map_poster.py -c "San Francisco" -C "USA" -t terracotta -d 8000 --topo
python create_map_poster.py -c "San Francisco" -C "USA" -t terracotta -d 8000 --topo --contour-interval 20
```

- **Data:** the free [AWS Terrain Tiles](https://registry.opendata.aws/terrain-tiles/) dataset (Terrarium PNG tiles, no API key). The program uses at most 64 tiles per map, never above zoom 14 (256 tiles and zoom 15 with `--max-quality`), and at most 4 downloads at a time. The full set of source credits is in the [Terrain Tiles attribution](https://github.com/tilezen/joerd/blob/master/docs/attribution.md): Mapzen / AWS Terrain Tiles; contains SRTM, GMTED, ETOPO1 and other data. With `--topo` the poster credit line also shows "Elevation: Terrain Tiles".
- **Contours:** one contour every `--contour-interval` meters. The default interval is automatic: a value of 1, 2, 2.5 or 5 × 10ⁿ m that gives about 10–25 contours across the elevation range in view (1 m minimum). Every 5th contour is slightly thicker. No contours are drawn at or below 0 m (sea).
- **Colors:** the theme keys `contour` and `hillshade`. If a theme does not have them, both use the theme's `text` color (contours at 35% opacity).
- **Cache:** tiles go to `cache/terrain/terrarium/{z}/{x}/{y}.png` (or `$CACHE_DIR/terrain/...`) and are never downloaded again. The elevation grid for each map is also cached there, so a warm run with `--topo` works offline. `--dryrun --topo` shows how many tiles are cached and how many would be downloaded.

### 3D-printable model (`--format stl`)

`--format stl` writes a 3D-printable terrain model of the map area instead of a poster: one watertight binary STL with the terrain relief on a solid base, the roads raised above the terrain and the water lowered into it. It prints in one colour.

```bash
python create_map_poster.py -c "San Francisco" -C "USA" -d 8000 -f stl
python create_map_poster.py -c "San Francisco" -C "USA" -d 8000 -f stl --model-width-mm 200 --z-exaggeration 3
```

- **Area:** the poster's map area only (no text, fades or margins). The model is `--model-width-mm` wide (default 150 mm); the depth follows the `--width`/`--height` aspect (12 × 16 in gives 150 × 200 mm).
- **Heights:** `--base-mm` (default 3 mm) under the lowest point in view, plus the elevation above it at map scale × `--z-exaggeration` (default 1.5). Sea and elevations below 0 m count as 0 m. Elevation comes from AWS Terrain Tiles, as for `--topo` (it is implied, and the tiles and grid are cached in the same place).
- **Features:** roads are raised 0.6 mm, at a printable width per class (motorway 1.2 mm, primary 1.0, secondary 0.8, tertiary 0.6, other roads 0.45 mm; never below 0.4 mm). Water (the `water` layer, plus the sea with `--ocean`) is lowered 0.6 mm, but never below 1.5 mm above the bottom of the model. Roads over water stay raised (bridges). `--gpx` routes are raised 1.0 mm at 1.0 mm width, above the roads.
- **Mesh:** `--mesh-resolution-mm` (default 0.25 mm) between grid points. The default model has about 1 million triangles (about 48 MB). At a coarse resolution a line is at least one grid cell wide, so roads can be wider than their nominal width. `--dryrun -f stl` shows the model size, grid, triangle count and the elevation tiles to download.
- **Flags:** the theme, the text, `--no-text`, `--road-render`, `--road-twins` and `--contour-interval` do not change the model (the theme name is only in the file name). `--all-themes` and `--svg-layers` are errors with `--format stl`.
- **Print tips:** the units are millimetres; import at 100% scale. The model needs no supports: it is a solid with a flat bottom and nothing overhangs. Use a layer height of 0.1–0.12 mm so the 0.6 mm roads show as 5–6 layers (0.2 mm layers give only 3). A 0.4 mm nozzle prints the thinnest roads; use a finer nozzle for more detail, or a larger `--model-width-mm`.
- **Data credit:** if you share the print or the file, credit "© OpenStreetMap contributors" (roads and water, ODbL) and the [Terrain Tiles](https://github.com/tilezen/joerd/blob/master/docs/attribution.md) elevation sources.

### Maximum quality (`--max-quality`)

`--max-quality` changes these defaults. An option that you give on the command line keeps your value (for example `--max-quality --dpi 450`).

| Setting | Default | With `--max-quality` |
|---------|---------|----------------------|
| `--dpi` (PNG) | 300 | 600 |
| `--road-render` / `--road-twins` | `combined` / `drop` | `separate` / `keep` (every road edge drawn on its own) |
| Elevation grid (`--topo`, `--format stl`) | 512 cells, at most 64 tiles, zoom 14 | 1024 cells, at most 256 tiles, zoom 15 |
| `--mesh-resolution-mm` (`--format stl`) | 0.25 | 0.1 |

Cost: at 600 dpi a PNG has 4x the pixels, so the render takes about 4x the time and the file is about 4x larger. On first use the finer elevation grid downloads more tiles (they are cached as usual). An STL at 0.1 mm has about 6x the triangles (and file size) of 0.25 mm. The program prints the settings that `--max-quality` changed when it starts; `--dryrun` shows the effective values and marks them "(--max-quality)".

### Overpass Endpoints

Map data comes from the Overpass API. `overpass-api.de` is the primary endpoint. When a request to it fails (connection error, timeout, HTTP 429 or 5xx after one retry, or an error in the response body), the same query goes to the next endpoint:

| Order | Endpoint | Client-side limit | Notes |
|-------|----------|-------------------|-------|
| 1 | `overpass-api.de/api` | osmnx `/status` slot check | Primary. Change it with `--overpass-url` |
| 2 | `ovp.dresel.systems/api…` | 4 parallel per region, `/status` check | Regional data (Europe, North/Central/South America, Asia, Africa, Oceania). Used only when the map area is clearly inside one region. Updated nightly |
| 3 | `overpass.private.coffee/api` | 3 parallel | |
| 4 | `api.overpass.ch/v1` | 1 parallel, 30 requests/min | Needs a free API key (see below). Skipped without one |

An empty result is real data and does not fall back. After a hard failure, an endpoint is skipped for the rest of the run. A 429 response waits for its `Retry-After` header. Data from a fallback endpoint is cached like primary data; mirrors can lag the primary by about a day.

To use Overpass.ch, set `OVERPASS_CH_TOKEN` in the environment, or put it in a `.env` file in the working directory (`.env` is in `.gitignore`):

```bash
OVERPASS_CH_TOKEN=your-api-key
```

The key is sent only in the `X-API-Key` header. It is never logged or written to the cache. `--dryrun` shows the endpoint order and where the key came from, never the key. `--verbose` logs each request's endpoint, attempt, status and time.

### Postpass (opt-in)

[Postpass](https://github.com/woodpeck/postpass) is a free SQL service for OSM data run by Geofabrik. It is **off by default**. With `--postpass` (or `MAPTOPOSTER_POSTPASS=1`) it becomes the last fallback: it is used only for a download that failed on every Overpass endpoint.

```bash
python create_map_poster.py -c "Venice" -C "Italy" --postpass
```

Postpass is a shared, volunteer-run service. Its terms are binding, and this program keeps to them:

- **One request at a time.** No parallel requests: all Postpass requests are serialized process-wide.
- **Identify your client.** Requests send a maptoposter User-Agent.
- **Cache the results.** Postpass data goes into the normal `cache/` entries, so a later run does not ask again.
- **Use the indexes.** Every query filters on the geometry index (`geom && envelope`) first.
- **No mass-market or default use.** Postpass is opt-in, and it is never the primary source.

Please respect these terms: enable Postpass only when you need it, and do not use it for bulk runs. For heavy use, run your own instance and point `--postpass-url` at it.

On HTTP 429 or 503, Postpass requests wait for `Retry-After` (60 s if absent). After 3 failures in a row, Postpass is not used for the rest of the run. Street networks from Postpass match Overpass node for node (tested on Venice); `maptoposter/fetch/postpass.py` lists the rare exceptions. Feature layers (water, parks, rail, ...) come from one combined query per area; a closed way's area/line choice follows Postpass's import rules, which can differ from osmnx's for unusual tags.

## Road Rendering

Two options control how roads are drawn. The defaults are the fast ones.

| Option | Value | What it does |
|--------|-------|--------------|
| `--road-render` | `combined` (default) | Draws all roads of one class (motorway, primary, ..., residential) as one path. Minor classes are drawn first, so major roads are on top. |
| | `separate` | Draws one path per road edge, in street-network order. Slower: on Tokyo (`-d 18000`) the render step takes about 2.2 s CPU with `--road-render separate --road-twins keep`, against about 0.9 s with the defaults. |
| `--road-twins` | `drop` (default) | The street network has one edge per direction of a two-way street. `drop` draws each two-way street once. Thin roads are drawn wider (residential x1.18, tertiary/secondary x1.04, primary/motorway x1.00), so the roads have the same visual weight as with `keep`. |
| | `keep` | Draws a two-way street once per direction. Its anti-aliased edges blend twice, so it looks slightly heavier. |

`--road-render separate --road-twins keep` gives the same output as earlier versions.
The default poster is not pixel-identical to it: edges blend once where roads meet or cross, and major roads are always on top of minor roads.

## Themes

17 themes available in `themes/` directory:

| Theme | Style |
|-------|-------|
| `gradient_roads` | Smooth gradient shading |
| `contrast_zones` | High contrast urban density |
| `noir` | Pure black background, white roads |
| `midnight_blue` | Navy background with gold roads |
| `blueprint` | Architectural blueprint aesthetic |
| `neon_cyberpunk` | Dark with electric pink/cyan |
| `warm_beige` | Vintage sepia tones |
| `pastel_dream` | Soft muted pastels |
| `japanese_ink` | Minimalist ink wash style |
| `emerald`      | Lush dark green aesthetic |
| `forest` | Deep greens and sage |
| `ocean` | Blues and teals for coastal cities |
| `terracotta` | Mediterranean warmth |
| `sunset` | Warm oranges and pinks |
| `autumn` | Seasonal burnt oranges and reds |
| `copper_patina` | Oxidized copper aesthetic |
| `monochrome_blue` | Single blue color family |

## Output

Posters are saved to `posters/` directory with format:

```text
{city}_{theme}_{YYYYMMDD_HHMMSS}.{png|svg|pdf}
```

For pen plotters, laser cutters, Inkscape and Illustrator, use `--format svg --svg-layers`.
The SVG then has one layer per road class (for example `Roads: motorway`, id `roads-motorway`), per map layer (`water`, `parks`, `rail`, `rail-core`, ...), per fade and per text item.
The layers are Inkscape layers (`inkscape:groupmode="layer"`); Illustrator shows the ids.
You can then hide, select or plot each layer with its own pen.
With `--road-render separate`, each road class is one group of per-edge paths, minor classes first.

```bash
python create_map_poster.py -c "Paris" -C "France" -t blueprint -f svg --svg-layers
```

## Post-Processing Scripts

Standalone scripts in `scripts/` (run with `uv run`, no install needed):

```bash
# Add a neon/bloom glow effect to a poster
uv run scripts/add_glow.py posters/my_poster.png --intensity 1.2 --radius 10

# Stripe the same city in different themes into one comparison image
uv run scripts/merge_bands.py noir.png blueprint.png sunset.png -o merged.png
```

Both support `--dryrun`, `--verbose`, and `--force`; see each script's `--help` for all options.

## Adding Custom Themes

Create a JSON file in `themes/` directory:

```json
{
  "name": "My Theme",
  "description": "Description of the theme",
  "bg": "#FFFFFF",
  "text": "#000000",
  "gradient_color": "#FFFFFF",
  "water": "#C0C0C0",
  "parks": "#F0F0F0",
  "road_motorway": "#0A0A0A",
  "road_primary": "#1A1A1A",
  "road_secondary": "#2A2A2A",
  "road_tertiary": "#3A3A3A",
  "road_residential": "#4A4A4A",
  "road_default": "#3A3A3A"
}
```

### Optional Theme Keys

Themes may additionally style the configurable layers (see [Map Layers](#map-layers)):

```json
{
  "rail": "#00FFFF",
  "rail_core": "#FFFFFF",
  "forest": "#1A3A2A",
  "farmland": "#2A3A1A",
  "grass": "#22442A",
  "ocean": "#0A1A2A",
  "route": "#FF3366"
}
```

`rail_core` enables a dual-stroke "neon" look: a narrower line in the core color is drawn on top of the rail line — great for cyberpunk-style themes. `route` is the color of `--gpx` routes (fallback: `text`). All keys are optional; missing keys use the fallbacks described in [Map Layers](#map-layers).

## Project Structure

```text
map_poster/
├── create_map_poster.py    # Runs maptoposter.cli (same as python -m maptoposter)
├── maptoposter/            # Package
│   ├── __main__.py         # python -m maptoposter
│   ├── cli.py              # Command line: options, checks, main() flow, --dryrun
│   ├── parallel.py         # --all-themes: native render threads, process-pool worker
│   ├── fonts.py            # Font loading and Google Fonts integration
│   ├── themes.py           # Theme loading and the theme list
│   ├── layers.py           # layers.json types, loader and embedded default
│   ├── road_classes.py     # OSM highway tag → road class, base road widths
│   ├── geocode.py          # City → lat/lon via Nominatim
│   ├── gpx.py              # GPX file parser (--gpx)
│   ├── prepare.py          # Projection, flat road arrays, twin flags; the prepared bundle
│   ├── terrain.py          # Elevation tiles (--topo)
│   ├── model3d.py          # 3D-printable model (--format stl)
│   ├── render/
│   │   ├── poster.py       # render_poster: figure, layer order, save
│   │   ├── areas.py        # Polygon and line layers
│   │   ├── roads.py        # Road artists (--road-render, --road-twins)
│   │   ├── terrain.py      # Hillshade and contours (--topo)
│   │   ├── routes.py       # GPX routes (--gpx)
│   │   ├── fades.py        # Top/bottom gradient fades
│   │   ├── text.py         # City, country, coordinates and credit text
│   │   ├── png.py          # RGB PNG writer
│   │   └── svg.py          # Inkscape layers (--svg-layers)
│   └── fetch/
│       ├── osm.py          # Street network and feature layer downloads
│       ├── ocean.py        # OSM water-polygons dataset (--ocean)
│       ├── street_network.py  # Road network from the Overpass response
│       ├── overpass.py     # Overpass fallback endpoints, rate limits, circuit breaker
│       └── postpass.py     # Opt-in Geofabrik Postpass fallback (SQL)
├── layers.json             # Declarative non-road layer config (tags, colors, z-order)
├── themes/                 # Theme JSON files
├── scripts/                # Standalone post-processing scripts (glow, band merge)
├── fonts/                  # Font files
│   ├── Roboto-*.ttf        # Default Roboto fonts
│   └── cache/              # Downloaded Google Fonts (auto-generated)
├── cache/                  # Cached OSM data + prepared render bundles (auto-generated)
├── posters/                # Generated posters
└── README.md
```


## Hacker's Guide

Quick reference for contributors who want to extend or modify the script.

### Contributors Guide

- Bug fixes are welcomed
- Don't submit user interface (web/desktop)
- Don't Dockerize for now
- If you vibe code any fix please test it and see before and after version of poster
- Before embarking on a big feature please ask in Discussions/Issue if it will be merged

### Architecture Overview

The script is a three-stage pipeline, built for speed on repeat runs:

```text
┌──────────────────┐   ┌───────────────────────┐   ┌──────────────────────┐
│  fetch_layers()  │──▶│ prepare_render_data() │──▶│    render_poster()   │
│ concurrent OSMnx │   │ project + classify +  │   │  pure matplotlib     │
│ fetches, pickle- │   │ convert to matplotlib │   │  (LineCollection /   │
│ cached per layer │   │ primitives; cached as │   │  PathCollection),    │
│                  │   │ one "prepared" bundle │   │  theme passed in     │
└──────────────────┘   └───────────────────────┘   └──────────────────────┘
```

Warm runs (cached prepared bundle) skip stages 1-2 entirely — they never even import osmnx/geopandas. `--all-themes` prepares once and renders every theme in parallel: with the native extension, the PNG posters in one process (each figure captured on the main thread, the native renders on a thread pool); the other posters in parallel worker processes. Delete `cache/` (or set `CACHE_DIR`) to force a refetch.

### Key Functions

| Function | Purpose | Modify when... |
|----------|---------|----------------|
| `geocode.get_coordinates()` | City → lat/lon via Nominatim | Switching geocoding provider |
| `fetch.osm.fetch_layers()` | Concurrent OSM downloads (street network + every configured layer) | Changing how data is fetched/cached |
| `maptoposter/fetch/street_network.py` | Builds the road network from the Overpass response, as `ox.graph_from_point(..., network_type='all')` would, without networkx | Changing which roads are kept (other network types need `ox.graph_from_point`) |
| `prepare.prepare_render_data()` | Projection, road classification, polygon/line extraction; builds the cached bundle | Adding data that rendering needs |
| `render.poster.render_poster()` | Pure matplotlib rendering from the bundle, one function per layer | Changing visual output |
| `road_classes._classify_highway()` | Road class label by OSM highway tag | Changing road hierarchy |
| `render.roads._theme_road_colors()` / `road_classes._BASE_ROAD_WIDTHS` | Road class → color / width | Changing road styling or weights |
| `render.fades.create_gradient_fade()` | Top/bottom fade effect | Modifying gradient overlay |
| `themes.load_theme()` | JSON theme → dict | Adding new theme properties |
| `layers.load_layers_config()` | Loads `layers.json` (embedded fallback) | Changing layer config handling |
| `render.text.is_latin_script()` | Detects script for typography | Supporting new scripts |
| `load_fonts()` | Load custom/default fonts | Changing font loading logic |

### Rendering Layers (z-order)

```text
z=11    Text labels (city, country, coords)
z=10    Gradient fades (top & bottom)
z=9     GPX routes (--gpx)
z=1.05  Rail lines (+0.01 for the optional core stroke)
z=1     Roads (one path per road class; --road-render separate: one LineCollection)
z=0.8   Parks          ┐
z=0.75  Grass          │ polygon layers; z-order set
z=0.65  Forest         │ per layer in layers.json
z=0.6   Farmland       │
z=0.5   Water          │
z=0.45  Ocean (--ocean)┘
z=0     Background color
```

### OSM Highway Types → Road Hierarchy

```python
# In maptoposter/road_classes.py: _classify_highway() and _BASE_ROAD_WIDTHS
motorway, motorway_link     → Thickest (1.2), darkest
trunk, primary              → Thick (1.0)
secondary                   → Medium (0.8)
tertiary                    → Thin (0.6)
residential, living_street  → Thinnest (0.4), lightest
```

### Typography & Script Detection

The script automatically detects text scripts to apply appropriate typography:

- **Latin scripts** (English, French, Spanish, etc.): Letter spacing applied for elegant "P  A  R  I  S" effect
- **Non-Latin scripts** (Japanese, Arabic, Thai, Korean, etc.): Natural spacing for "東京" (no gaps between characters)

Script detection uses Unicode ranges (U+0000-U+024F for Latin). If >80% of alphabetic characters are Latin, spacing is applied.

### Adding New Features

**New map layer (e.g., beaches):** no code needed — add an entry to `layers.json`:

```json
{"name": "beach", "tags": {"natural": ["beach"]}, "color_key": "beach", "fallback_key": "parks", "zorder": 0.7}
```

Polygon layers go in `polygon_layers`; line layers go in `line_layers` and also take `"linewidth"`, plus optional `"core_key"`/`"core_width_ratio"` for a dual-stroke effect. Editing `layers.json` automatically invalidates the prepared-data cache (its hash is part of the cache key), so the next run refetches/rebuilds as needed.

**New theme property:**

1. Add to theme JSON: `"beach": "#F0E0B0"`
2. Reference it as the layer's `color_key` in `layers.json`
3. Themes without the key use the layer's `fallback_key` (or the layer is skipped)

### Typography Positioning

All text uses `transform=ax.transAxes` (0-1 normalized coordinates):

```text
y=0.14  City name (spaced letters for Latin scripts)
y=0.125 Decorative line
y=0.10  Country name
y=0.07  Coordinates
y=0.02  Attribution (bottom-right)
```

### Useful OSMnx Patterns

```python
# Get all buildings
buildings = ox.features_from_point(point, tags={'building': True}, dist=dist)

# Get specific amenities
cafes = ox.features_from_point(point, tags={'amenity': 'cafe'}, dist=dist)

# Different network types
G = ox.graph_from_point(point, dist=dist, network_type='drive')  # roads only
G = ox.graph_from_point(point, dist=dist, network_type='bike')   # bike paths
G = ox.graph_from_point(point, dist=dist, network_type='walk')   # pedestrian
```

### Performance Tips

- **Cache:** everything is cached in `cache/` (override with `CACHE_DIR`): the raw OSM data per layer, plus one prepared render bundle per (location, distance, layers.json). A repeat run in another theme loads only the bundle: no download, no osmnx, geopandas or networkx.
- **Precompiled bytecode:** run `uv sync --compile-bytecode` once. Without `.pyc` files, Python compiles about 260 modules on every run (about +0.5 s). Do not set `PYTHONDONTWRITEBYTECODE`.
- **Street network:** built directly from the Overpass response with numpy (`maptoposter/fetch/street_network.py`), not as a networkx graph. Cached as a compact `streets_v1` entry. It falls back to osmnx if the osmnx/networkx versions are not the verified ones.
- **Feature layers (`features_v1`):** each raw layer is cached as its geometries (WKB) and CRS in a flat file, not a GeoDataFrame pickle, so a rebuild of the bundle from cached raw data does not import geopandas or pandas. Older pickles are still read, and converted on first use.
- **Render bundle (`prepared_v5`):** one flat file of 64-byte aligned arrays ([`maptoposter/BUNDLE_FORMAT.md`](maptoposter/BUNDLE_FORMAT.md)): roads as coordinates, offsets, class codes and twin flags; polygon and line layers as vertex arrays with offsets. It is memory-mapped, not unpickled. Tokyo: 20 MB, loads in 3 ms. After an update from `prepared_v4`, the first run of each area builds the new bundle from the cached raw data once, with no download.
- **Roads:** the default `--road-render combined --road-twins drop` draws one path per road class and each two-way street once. This makes the road draw about 2x faster. `--road-render separate --road-twins keep` gives the old output (see [Road Rendering](#road-rendering)).
- **Imports:** a warm render does not import osmnx, geopandas, shapely, networkx, requests or pyplot. They are imported only when data must be fetched or built.
- **PNG:** written with filter type 0 and zlib-ng at level 1. Same pixels as Pillow's encoder, about 3x faster to encode, and smaller files.
- **Cache writes are atomic** (temporary file, then rename), so an interrupted run never leaves a broken cache entry. No fsync: the cache can always be rebuilt.
- **Disk IO:** on an SSD, no stage is IO-bound. Bundle and PNG IO take milliseconds; the time is CPU (draw, PNG compression, imports).
- **`--all-themes`** prepares the data once and renders all themes in parallel. With the native extension, PNG posters are rendered in one process: the main thread builds and captures each figure (about 15 ms per poster), and a thread pool runs the native renders, one thread each and one per CPU, so the captures overlap the renders. At most two captures wait for a thread. The other posters (SVG, PDF, a transparent background, no extension) are rendered in parallel worker processes.
- **Overpass JSON:** responses and osmnx cache files are parsed and written with msgspec, not `json`: about 2x faster to parse and 4x faster to write (first poster only).
- **Large `dist` values** (>20 km) mean slow downloads and high memory use.
- Use `network_type='drive'` instead of `'all'` for faster renders.
- Reduce `dpi` from 300 to 150 for quick previews.

### Performance: upstream vs current

Warm re-render: the data is already cached and the run makes no download. `-t noir`, 300 dpi. CPU seconds (user + sys), median of separate processes; peak RSS of the main process. **Current** is pure Python (`MAPTOPOSTER_NATIVE=0`, or the extension not installed); **+ native** has the optional native extension (with the capture cache warm).

| City (args) | Upstream CPU s | Current CPU s | Speed-up | + native CPU s | Speed-up | Upstream peak RSS | Current peak RSS | + native peak RSS | Cache read: upstream / current | PNG: upstream / current |
|---|---|---|---|---|---|---|---|---|---|---|
| Boston (`-d 8000`) | 5.62 | 0.62 | 9.1x | 0.23 | 24.4x | 930 MB | 325 MB | 113 MB | 21.5 / 12.6 MB | 6.0 / 8.1 MB |
| Hong Kong (`-d 18000`) | 8.10 | 0.65 | 12.5x | 0.23 | 35.2x | 1087 MB | 325 MB | 103 MB | 27.1 / 13.0 MB | 4.7 / 6.5 MB |
| New York (`-d 12000`) | 8.19 | 0.64 | 12.8x | 0.23 | 35.6x | 1079 MB | 326 MB | 92 MB | 24.4 / 8.7 MB | 5.8 / 7.8 MB |
| Tokyo (`-d 18000 -W 12 -H 16`) | 18.37 | 0.85 | 21.6x | 0.36 | 51.0x | 1805 MB | 390 MB | 137 MB | 54.6 / 20.1 MB | 8.4 / 11.4 MB |

- **Wall time:** pure Python 0.64–0.88 s; with the native extension 0.11–0.12 s (Boston, Hong Kong, New York) and 0.16 s (Tokyo).
- **Upstream:** [originalankur/maptoposter](https://github.com/originalankur/maptoposter) `6d03069` (2026-03-01), Python 3.11, from its own `uv.lock`. Upstream re-projects the street graph and rebuilds the edge tables on every run; that is 70-85% of its time.
- **Current:** `main` at `59e7baf` (2026-12-21, the merge of #61), Python 3.15, defaults (`--road-render combined --road-twins drop`). 7 paired runs per city and configuration, 1-minute load average 2.0-2.4, network blocked. The data of all four cities was fetched again on 2026-12-24. The pure Python numbers are 5-8% higher than in the 2026-12-09 table, but the code did not get slower: `cf06b2a` (before #61), measured in the same runs, gives the same numbers.
- **Same data:** both use the same Overpass queries and the same fetch radius. Current also draws farmland, forest, grass and rail, so it does more work per poster and its PNGs are larger.
- **Machine:** Apple M2 with background load. Use the ratios more than the absolute numbers.
- **Updating this table:** after a performance change, re-run the 4 cities above (warm cache, precompiled bytecode, network blocked), with and without the native extension, and replace the Current and + native columns. Change the Upstream columns only when upstream changes.
