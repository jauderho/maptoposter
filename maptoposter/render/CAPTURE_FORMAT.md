# Capture cache file (`captures/<key>.mtpc`), format version 1

The capture of one native PNG poster (`maptoposter/render/native_poster.py`):
what `maptoposter_native.render_poster_png` needs besides the prepared bundle
file. Cached in `CACHE_DIR/captures`, one file per poster. Writer and
reader: `maptoposter/render/capture_cache.py`.

The file holds only numbers, UTF-8 JSON and bytes. It is never unpickled or
executed. A file that fails any check (truncated, wrong magic, version,
header size, key, length or checksum) is a miss: the poster is captured again
and the file is written again. Files are written atomically (a temporary
file in the same directory, then a rename).

`MAPTOPOSTER_CAPTURE_CACHE=0` turns the cache off (no reads, no writes).
Old files are not removed: delete `CACHE_DIR/captures` to free the space.

## Key

The file name is the key: the SHA-256 (64 hex digits) of all that changes
the bytes of the capture (`capture_key`):

- the format version (below);
- Python (`sys.version`), the platform and the CPU type;
- the versions of matplotlib, numpy, pyproj, contourpy, Pillow, kiwisolver
  and fontTools;
- the path, size and modification time of the native extension;
- the source of the `maptoposter` package (SHA-256 of every `.py` file):
  a code change gives new keys with no version to change;
- the user `matplotlibrc` files that matplotlib can read (their paths and
  contents), and `PROJ_DATA`, `PROJ_LIB` and `PROJ_NETWORK`;
- the prepared bundle file: its path, device, inode, size, modification
  time and the SHA-256 of its first 64 KiB (header, array table, metadata).
  A rebuilt bundle is a new file, so a new key;
- the full theme (every key and value);
- every field of the run's `RenderOptions` (center point, radius, format,
  the layers configuration, size, city and country text, labels, fonts,
  road render and twins, `--no-text`, `--svg-layers`, the `--gpx` route
  points, the `--topo` elevation grid, the contour interval, dpi). A new
  field is in the key with no code change;
- the path and SHA-256 of each font file: the default Roboto fonts (the
  attribution always uses them) and the `--font-family` fonts.

No key (no cache) if one of these cannot be read or held: a value of an
unknown type, a missing font file, or missing default fonts (matplotlib then
picks a monospace font from the system).

## Conventions

- Little-endian. No compression.
- Integers in the header are unsigned.

## File layout

```
Header     112 bytes, at offset 0
Layout     UTF-8 JSON (maptoposter-rs/LAYOUT.md)
Software   the PNG tEXt "Software" text (Latin-1)
Extras     the extra records, a scene file (maptoposter-rs/FORMAT.md)
```

### Header (112 bytes)

| Offset | Type | Field | Value |
|---|---|---|---|
| 0 | `[u8; 8]` | magic | `MTPCAPT\0` |
| 8 | `u32` | format version | 1 |
| 12 | `u32` | header size | 112 |
| 16 | `[u8; 32]` | key | the key as bytes (the file name is its hex) |
| 48 | `[u8; 32]` | checksum | SHA-256 of the layout, software and extras bytes |
| 80 | `u32` | width | canvas pixels |
| 84 | `u32` | height | canvas pixels |
| 88 | `u64` | layout length | bytes |
| 96 | `u64` | software length | bytes |
| 104 | `u64` | extras length | bytes |

The file length is 112 plus the three lengths.

# Capture template file (`capture_templates/<key>.mtpt`), format version 1

One capture of a map plus its color slots. The capture of any theme with the
same keys is derived from it with no matplotlib import. Writer and reader:
`maptoposter/render/capture_template.py`. Stored in
`CACHE_DIR/capture_templates` (not in `captures/`), one file per template
key. The rules of a capture file apply: numbers, UTF-8 JSON and bytes only,
never unpickled or executed, written atomically; any failed check is a miss.
`MAPTOPOSTER_CAPTURE_CACHE=0` turns templates off too.

## When it is written and used

- Written after a native capture (a run that captures), when its template
  key has no valid file yet. The poster is captured again with a probe
  theme: the same keys, each `#RRGGBB` color another unique color that
  differs by at least 2 in every channel, each other text another text.
  Every byte that differs between the two captures must be a color of one
  theme key, and the template must give back both captures byte for byte.
  Else no file is written.
- Used on a capture cache miss: the capture is derived from the template,
  written to `captures/` and rendered. A theme whose slot keys are not all
  `#RRGGBB` colors is captured with matplotlib, alone.
- Not used for `--topo` or `--gpx`.

## Key

The capture key (above) with the theme replaced by its shape, and the
template format version in place of the capture format version. The shape
has each theme key, with the marker `#RRGGBB` for a `#RRGGBB` color, `text`
for any other text, and any other value as is. Themes with the same keys
share a template. A theme with another key (`rail_core`, `farmland`, ...)
or a color in another form (a name, `#RRGGBBAA`) has its own key.

## Derive

- Layout slot: the JSON value at the slot path becomes
  `[r/255, g/255, b/255, alpha]` (matplotlib's `to_rgba` of `#RRGGBB`).
- Color slot: 4 little-endian doubles RGBA at the offset in the extras
  (the color of a TEXT record, the fill or stroke of a PATH record).
- Fade slot: RGBA pixels at the offset in the extras. The alpha bytes stay;
  each color byte becomes `fade_table(channel)[alpha]` (matplotlib's
  nearest resampling in premultiplied float32; tested against matplotlib
  for every channel value and alpha).

## File layout

```
Header     120 bytes, at offset 0
Slots      UTF-8 JSON (below)
Layout     the capture's layout JSON, UTF-8
Software   the PNG tEXt "Software" text (Latin-1)
Extras     the capture's extra records, a scene file
```

### Header (120 bytes)

| Offset | Type | Field | Value |
|---|---|---|---|
| 0 | `[u8; 8]` | magic | `MTPTMPL\0` |
| 8 | `u32` | format version | 1 |
| 12 | `u32` | header size | 120 |
| 16 | `[u8; 32]` | key | the key as bytes (the file name is its hex) |
| 48 | `[u8; 32]` | checksum | SHA-256 of the slots, layout, software and extras bytes |
| 80 | `u32` | width | canvas pixels |
| 84 | `u32` | height | canvas pixels |
| 88 | `u64` | slots length | bytes |
| 96 | `u64` | layout length | bytes |
| 104 | `u64` | software length | bytes |
| 112 | `u64` | extras length | bytes |

The file length is 120 plus the four lengths.

### Slots JSON

```
{"layout": [{"path": ["layers", 3, "fill"], "key": "water", "alpha": 1.0}, ...],
 "colors": [{"offset": 1234, "key": "text", "alpha": 0.5}, ...],
 "fades":  [{"offset": 5678, "length": 4000, "key": "gradient_color"}, ...],
 "probe":  {"bg": "#rrggbb", ...},
 "probe_sha256": "<64 hex digits>"}
```

`probe` holds the probe theme's colors, and `probe_sha256` the SHA-256 of its
capture (canvas, then layout, extras and software, each after its length).
On read, the probe capture is derived and must have this SHA-256, else the
file is a miss: slots that do not fit the capture are never used.
