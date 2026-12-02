# Poster display list (scene.bin), version 1

The scene is every drawing call that matplotlib's Agg renderer receives for one
poster, in draw order, written by `export_scene.py` (recorder: `recorder.py`,
reference reader and writer: `scene_format.py`). `replay_check.py` redraws it
with matplotlib's own Agg primitives and compares it to the poster PNG.

The native renderer uses the same format for the extra records of a poster
(the records after the map, LAYOUT.md): `maptoposter/render/native_poster.py`
writes them (float64 coordinates, one layer named `extras`, no IMAGE
records, HILLSHADE records for `--topo`) and `src/poster.rs` renders them
at their places between the map layers (LAYOUT.md `extras_at`).

## Conventions

- Little-endian. No alignment padding beyond what is listed. No compression.
- **Coordinates** (vertices, clip rectangles, text anchors): pixels of the
  final, cropped canvas; origin at the top-left corner, x right, y down. Pixel
  `(i, j)` covers `[i, i + 1) x [j, j + 1)`, its centre is `(i + 0.5, j + 0.5)`.
  The crop (savefig `bbox_inches`) and the y flip are already applied.
- Coordinate values are type `C`: float32, or float64 with `export_scene.py --f64`
  (header field `coord_bytes`).
- Style values (colors, widths, dashes, alpha, font sizes) are float64. Colors are
  straight (not premultiplied) RGBA in `[0, 1]`. Agg converts them to 8 bits
  (`(int)(v * 255 + 0.5)`); float32 would move some values (0.7 * 255 = 178.5)
  across a rounding step.
- Integer pixel positions (images, fades, glyphs) are int32.
- Strings: `u32` byte length, then UTF-8 bytes.
- Pixel arrays: `u8`, row-major, top row first.

## File layout

```
Header      32 bytes
  [u8; 8]  magic        "MTPSCENE"
  u16      version      1
  u16      coord_bytes  4 (float32) or 8 (float64)
  u32      width        canvas pixels
  u32      height       canvas pixels
  f32      dpi
  u32      n_layers
  u32      n_records
Layer table  n_layers x string           layer names (index = layer id)
Records      n_records x (record header, payload)
```

Record header, 8 bytes:

```
  u8   tag          1 PATH, 2 IMAGE, 3 FADE, 4 TEXT, 5 HILLSHADE
  u8   sub          PATH: source (0 draw_path, 1 draw_path_collection, 2 draw_markers); else 0
  u16  layer        layer id
  u32  payload_len  bytes of the payload that follows (a reader can skip unknown tags)
```

The canvas starts transparent (0, 0, 0, 0). Draw the records in file order.

## PATH (tag 1)

One filled and/or stroked path, *as Agg rasterizes it*: transformed, y flipped,
NaN vertices removed (the next vertex becomes a MOVETO), clipped to the canvas
for stroke-only paths, snapped and simplified with Agg's own rules (the
recorder runs `Path.cleaned`, the same C++ code as Agg's `draw_path`). Do not
snap, simplify or clip again. A `draw_path_collection` or `draw_markers` call
is expanded to one PATH per path drawn, in Agg's order.

```
  u8      flags          bit 0 FILL, 1 STROKE, 2 ANTIALIASED, 3 CLIP_RECT, 4 CLIP_PATH,
                         5 SIMPLIFIED (information: Agg simplified this path)
  u8      cap            0 butt, 1 round, 2 projecting (square)
  u8      join           0 miter, 1 round, 2 bevel
  u8      0
  u32     source_vertices  vertex count before the cleanup (information)
  f64[4]  fill RGBA      (valid with FILL)
  f64[4]  stroke RGBA    (valid with STROKE)
  f64     stroke_width   pixels (points * dpi / 72)
  C[4]    clip_rect      x0, y0, x1, y1 (valid with CLIP_RECT)
  f64     dash_offset    pixels
  u32     n_dashes
  f64[n]  dashes         pixels, on/off lengths (none: solid)
  u32     n              vertices
  C[2n]   xy             x0, y0, x1, y1, ...
  u8[n]   codes          1 MOVETO, 2 LINETO, 3 CURVE3, 4 CURVE4, 79 CLOSEPOLY
  if CLIP_PATH:
    u32 m, C[2m] xy, u8[m] codes   the clip path, same conventions
```

Rendering rules (matplotlib's Agg backend):

- Fill first, then stroke. Fill rule: **non-zero winding** (measured: a hole
  with the same orientation as its outline is filled).
- Curves: a CURVE3 segment uses 2 vertices (control, end), CURVE4 uses 3
  (control, control, end), each coded 3 or 4. The vertex of a CLOSEPOLY is
  meaningless (it may be (0, 0)); it closes the current subpath.
- Stroke: Agg `conv_stroke` with the width, cap and join. With ANTIALIASED off,
  Agg uses a binary (aliased) scanline (in the posters: only the two background
  fills). Not checked here: Agg's handling of non-antialiased strokes and the
  miter limit (no poster stroke uses either).
- Clip rectangle: Agg rounds it to whole pixels and the box is inclusive:
  columns `floor(x0 + 0.5) ..= floor(x1 + 0.5)`, rows likewise, limited to the
  canvas (as `fades.py` documents for the fade fast path). In the posters every
  clipped record has the axes box (15, 15, 3615, 4815).
- Blend: 8-bit straight-alpha RGBA (`pixfmt_rgba32_plain`), coverage from Agg's
  anti-aliased scanline rasterizer (24.8 fixed point: 1/256 px subpixel cells).
  float32 vertices move some vertices across a subpixel cell: the float32
  scene replays with differences of at most 2 levels (`replay_check.py`).

## IMAGE (tag 2)

An RGBA image blended with Agg's `draw_image`. Not used by the noir posters
(their fades take the fast path, FADE below); the recorder writes it when the
fade falls back to the plain drawing.

```
  u8      flags          bit 0 CLIP_RECT
  u8[3]   0
  i32     x, y           top-left pixel (Agg truncates the float position)
  u32     w, h
  f64     alpha          multiplies the image alpha
  C[4]    clip_rect
  u8[h*w*4]  RGBA, straight alpha, top row first
```

## FADE (tag 3)

maptoposter's gradient fade (`maptoposter/render/fades.py`, `_FadeImage._draw_agg`):
blended directly into the pixel buffer, not through a renderer call. The
recorder recomputes what the fast path blends and checks the record against
the pixels the fast path wrote (an error if they differ).

```
  u8      flags          bit 0 CLIP_RECT (information: already applied to the region)
  u8[3]   0
  i32     x0, y0, x1, y1 region [x0, x1) x [y0, y1)
  C[4]    clip_rect
  u8[(y1-y0)*4]          rows: the source RGBA of each region row (row y0 + i)
  i32     left_x;  u32 left_w;  u8[(y1-y0)*left_w*4]    left edge columns [left_x, left_x + left_w)
  i32     right_x; u32 right_w; u8[(y1-y0)*right_w*4]   right edge columns
```

Every region pixel takes its source `(r, g, b, a)` from its edge block if its
column is in one, else from its row. The region is opaque (the fast path only
runs over opaque pixels). Each color channel `p` becomes, in integers
(Agg's `draw_image` result for a straight-alpha source over an opaque pixel):

```
  a == 255:  out = c
  else:      out = ((c * 256 - p * 255) * a + p * 65280) / (65280 + a)   (integer division, all values >= 0)
```

Alpha stays 255. In the posters the color is the theme's gradient color, the
alpha runs 0..255 over a quarter of the canvas height, and the edge columns
are 2 px wide.

## HILLSHADE (tag 5)

maptoposter's `--topo` hillshade (`maptoposter/render/terrain.py`,
`_HillshadeImage._draw_agg`): blended directly into the pixel buffer, not
through a renderer call. Only the native renderer's extra records have it
(`export_scene.py` does not record it).

```
  u8[4]   0
  i32     x0, y0, x1, y1 region [x0, x1) x [y0, y1)
  u8[3]   rgb            the hillshade color
  u8      0
  u32     grid_width, grid_height
  f32[grid_height*grid_width]   alpha grid (0..1), row-major, rows in grid order
  f64[x1-x0]             u: the fractional grid column of each region column (pixel centre)
  f64[y1-y0]             v: the fractional grid row of each region row (row y0 + i)
```

The region must be opaque (matplotlib draws an image otherwise; the native
renderer fails). Each pixel takes the bilinear sample of the grid at
(u, v) (clipped to the grid, float32 as numpy's `_upsample_bilinear`),
alpha = trunc(sample * 256 + 0.5), and each color channel `p` becomes
`p + (((c - p) * alpha) >> 8)` (arithmetic shift). Alpha stays 255.
`src/hillshade.rs` is the blend, shared with the extension's `blend_hillshade`.

## TEXT (tag 4)

One `draw_text` call: the string and font as laid out by matplotlib, and the
glyph bitmaps Agg blended for it (matplotlib 3.11 draws each glyph as its own
bitmap at an integer position).

```
  u8      flags          bit 0 CLIP_RECT, bit 1 ANTIALIASED
  u8[3]   0
  f64     size_pt, size_px (size_pt * dpi / 72), angle (degrees; the recorder refuses rotated text)
  C[2]    x, y           anchor: left of the laid-out text, on its baseline
  f64[4]  color RGBA     alpha included (for example 0.7 for the coordinates line)
  C[4]    clip_rect
  string  text
  string  font_path      as matplotlib resolved it (may be relative to the working directory)
  u32     n_glyphs
  n_glyphs x:
    i32 x, i32 y         top-left pixel of the bitmap
    u32 w, u32 h
    u8[w*h]              coverage 0..255 (FreeType, hinted: see scene.json rcParams)
```

Blend each glyph as a solid-color span with per-pixel coverage (Agg
`blend_solid_hspan(color, covers)` on the straight-alpha RGBA buffer: the
color's 8-bit alpha scaled by the coverage). The replay check reproduces the
poster glyph pixels exactly through Agg's `draw_text_image`; the exact integer
rounding of that blend is not written out here. Spaces have no bitmap and no glyph
entry. The poster's letter spacing of Latin city names is in the string itself
(two spaces between letters: `"B  O  S  T  O  N"`); there is no per-glyph
spacing. To render from the font instead of the bitmaps (rustybuzz), lay out
`text` at `size_px` from the anchor; the bitmaps are the reference
(matplotlib: FreeType with `text.hinting` and `text.hinting_factor`).

## scene.json (sidecar)

Canvas, dpi, the savefig crop (`save.bbox_inches`, inches, matplotlib's
y-up figure coordinates), facecolor, the CLI arguments, matplotlib version and
the rcParams that change the drawing, whether the native extension was
active, the layer names and record statistics.
