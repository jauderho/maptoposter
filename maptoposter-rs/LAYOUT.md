# Poster map layout (layout JSON), version 3

The layout tells the Rust renderer how to draw the map part of a poster from
a prepared bundle (`maptoposter/BUNDLE_FORMAT.md`): the canvas, and for each
map layer in draw order, where its paths come from, the data-to-pixel affine
and the Agg drawing style. `maptoposter/render/native_poster.py` writes it
from the real matplotlib figure of a poster, as its savefig draws it
(nothing is drawn); `export_layout.py` writes that layout to a file.
`src/layout.rs` reads it; `src/map.rs` builds the paths and
`src/cleanup.rs` cleans them as Agg does. The built paths are scene PATH
records (FORMAT.md), equal to the recorded ones (`mtp-render check-bundle`).

The map layers are the figure background, the axes background, then the
axes' polygon, road and line collections by zorder. Every other drawing is
in the extra records, a scene (FORMAT.md) that `native_poster.py` writes
with the layout: the `--topo` hillshade (after the backgrounds) and
contours (after the polygon layers), then the fades, text, the divider and
the attribution after the map. `extras_at` places each extra record
between the map layers; `src/poster.rs` renders both in that order.

## Top level

| Key | Type | Meaning |
|---|---|---|
| `format` | string | `"maptoposter-layout"` |
| `version` | int | 3 (version 1, without `extras_at`, and version 2, without `roads_separate`, are still read) |
| `width`, `height` | int | canvas pixels after the savefig crop (`int(fig.bbox.size)`) |
| `dpi` | float | savefig dpi |
| `layers` | array | the map layers in draw order (below) |
| `extras_at` | [ints] or absent | version 2 and later: for each extra record, in order, the number of map layers drawn before it (not decreasing, at most the layer count; one value per extra record). Absent: every extra record after the map |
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
collection with per-path colors, widths, transforms or dashes), except in
a `roads_separate` layer: each edge has the stroke and stroke width of its
road class (the layer's `stroke` and `stroke_width` are those of class 0,
information only).

### Geometry

| `kind` | Keys | Paths |
|---|---|---|
| `path` | `vertices` ([[x, y], ...]), `codes` (list or null) | one path given in the layout (backgrounds); null codes: a Path without codes |
| `polygons` | `layer` | bundle `polygons/<layer>/*`: one path per polygon, with its codes |
| `lines` | `layer` | bundle `lines/<layer>/*`: one path per line, without codes (as a LineCollection) |
| `roads` | `road_class` (index into `ROAD_CLASSES`), `twins` (`keep` or `drop`) | one combined path (render/roads.py `_combined_road_paths`): the class's edges in edge order, twin edges left out with `drop`, each edge a MOVETO and LINETOs |
| `roads_separate` | `twins` (`keep` or `drop`), `strokes` (6 × [4 floats] or null), `stroke_widths` (6 floats, pixels) | version 3, `--road-render separate`: one path per road edge without codes (as the LineCollection of render/roads.py), in edge order, twin edges left out with `drop`. Edge i is drawn with `strokes[c]` and `stroke_widths[c]`, c = `road_classes[i]` (null: line width 0, no stroke); the width also sets the snap offset. Edges of fewer than two points draw nothing and are left out |

## Cleanup (as Agg)

For each path, in this order (cleanup.rs, checked against `Path.cleaned`):
transform (CLOSEPOLY vertices stay as they are); NaN removal (the codes
algorithm for `path`-with-codes, `polygons` and `roads`, the fast one for
`lines`, `roads_separate` and `path` without codes); clip to the canvas grown by 1 px when
`fill` is null; snap (auto: at most 1024 source vertices and only
horizontal or vertical LINETO segments).

## Not supported (matplotlib draws the poster)

`native_poster.ineligible_reason` sends these posters to matplotlib before
any capture: SVG and PDF, a non-opaque theme background, data that is not in a bundle file. The capture
refuses (UnsupportedDrawError: matplotlib draws the poster) dashed lines,
hatches, clip paths, curves after the map, per-path styles inside a
collection (the `--topo` contours and the `--gpx` routes excepted: a
PATH extra record per path), a collection that is not a map layer of the
bundle, the contours or the routes,
images other than the fades and the hillshade, mathtext and
rotated text. `export_layout.py` exits 1 for all of them.
