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
