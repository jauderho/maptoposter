# Poster map layout (layout JSON), version 1

The layout tells the Rust renderer how to draw the map part of a poster from
a prepared bundle (`maptoposter/BUNDLE_FORMAT.md`): the canvas, and for each
map layer in draw order, where its paths come from, the data-to-pixel affine
and the Agg drawing style. `maptoposter/render/native_poster.py` writes it
from the real matplotlib figure of a poster, as its savefig draws it
(nothing is drawn); `export_layout.py` writes that layout to a file.
`src/layout.rs` reads it; `src/map.rs` builds the paths and
`src/cleanup.rs` cleans them as Agg does. The built paths are scene PATH
records (FORMAT.md), equal to the recorded ones (`mtp-render check-bundle`).

The map part is the start of the display list: figure background, axes
background, then the axes' polygon, road and line collections by zorder.
Everything after it (fades, text, the divider, the attribution) is in the
extra records, a scene (FORMAT.md) that `native_poster.py` writes with the
layout; `src/poster.rs` renders the map and then the extra records.

## Top level

| Key | Type | Meaning |
|---|---|---|
| `format` | string | `"maptoposter-layout"` |
| `version` | int | 1 |
| `width`, `height` | int | canvas pixels after the savefig crop (`int(fig.bbox.size)`) |
| `dpi` | float | savefig dpi |
| `layers` | array | the map layers in draw order (below) |
| `crop_inches` | [4 floats] | information: the savefig `bbox_inches` (figure inches, y up) |
| `bundle` | string | information: the bundle file of the run |
| `cli_args` | [strings] | information (`export_layout.py`): the maptoposter CLI arguments |
| `png_software` | string | `export_layout.py`: the PNG tEXt "Software" text that `mtp-render from-bundle` writes |

The crop is in the affines: they map data coordinates to pixels of the
cropped canvas, origin top-left, y down (matplotlib's transform, then
Agg's flip `y -> height - y`), composed exactly as Agg receives them.
JSON numbers are Python `repr` floats, so they read back bit for bit.

## Layer

| Key | Type | Meaning |
|---|---|---|
| `label` | string | information (`path 0` for a background, `water`, `roads residential`, `rail`, ...) |
| `geometry` | object | the paths (below) |
| `source` | string | `draw_path` (a patch) or `draw_path_collection` |
| `affine` | [6 floats] | `[a, b, c, d, e, f]`: `x' = a x + c y + e`, `y' = b x + d y + f` (matplotlib matrix `[[a, c, e], [b, d, f]]`) |
| `fill` | [4 floats] or null | straight RGBA in [0, 1], float64 as matplotlib passes it to Agg |
| `stroke` | [4 floats] or null | as `fill`; null for line width 0 |
| `stroke_width` | float | pixels (points x dpi / 72); also sets the snap offset |
| `cap` | string | `butt`, `round` or `projecting` |
| `join` | string | `miter`, `round` or `bevel` |
| `antialiased` | bool | |
| `clip_rect` | [4 floats] or null | x0, y0, x1, y1 in canvas pixels, y down (Agg rounds it, FORMAT.md) |
| `snap` | bool or null | `gc.get_snap()`: null is auto |
| `simplify` | bool | Agg would simplify the path; must be false (not implemented) |

Every path of a layer has the layer's style (`native_poster.py` refuses a
collection with per-path colors, widths, transforms or dashes).

### Geometry

| `kind` | Keys | Paths |
|---|---|---|
| `path` | `vertices` ([[x, y], ...]), `codes` (list or null) | one path given in the layout (backgrounds); null codes: a Path without codes |
| `polygons` | `layer` | bundle `polygons/<layer>/*`: one path per polygon, with its codes |
| `lines` | `layer` | bundle `lines/<layer>/*`: one path per line, without codes (as a LineCollection) |
| `roads` | `road_class` (index into `ROAD_CLASSES`), `twins` (`keep` or `drop`) | one combined path (render/roads.py `_combined_road_paths`): the class's edges in edge order, twin edges left out with `drop`, each edge a MOVETO and LINETOs |

## Cleanup (as Agg)

For each path, in this order (cleanup.rs, checked against `Path.cleaned`):
transform (CLOSEPOLY vertices stay as they are); NaN removal (the codes
algorithm for `path`-with-codes, `polygons` and `roads`, the fast one for
`lines` and `path` without codes); clip to the canvas grown by 1 px when
`fill` is null; snap (auto: at most 1024 source vertices and only
horizontal or vertical LINETO segments).

## Not supported (matplotlib draws the poster)

`native_poster.ineligible_reason` sends these posters to matplotlib before
any capture: SVG and PDF, `--road-render separate`, `--topo`, `--gpx`, a
non-opaque theme background, data that is not in a bundle file. The capture
refuses (UnsupportedDrawError: matplotlib draws the poster) dashed lines,
hatches, clip paths, curves after the map, per-path styles inside a
collection, a collection that is not a map layer of the bundle, a map
layer after the fades or text, images other than the fades, mathtext and
rotated text. `export_layout.py` exits 1 for all of them.
