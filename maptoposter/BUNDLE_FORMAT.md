# Prepared render bundle (`prepared_v5_*.mtpb`), format version 1

The theme-independent render data (`PreparedData`, `maptoposter/prepare.py`)
of one map area, cached in `CACHE_DIR`. Writer and reader:
`maptoposter/bundle.py` (the header, table and metadata reader without
matplotlib: `maptoposter/bundle_format.py`). Rust reader: `maptoposter-rs/src/bundle.rs`. Small
example: `test/fixtures/bundle/small.mtpb` (`scripts/make_bundle_fixture.py`).

The file holds only numbers, UTF-8 names and a small JSON object. It is
never unpickled. A reader maps it once (read-only) and uses the arrays in
place.

## Conventions

- Little-endian. No compression.
- Every array starts at a file offset that is a multiple of 64.
- Padding bytes are zero.
- Integers in the header and the table are unsigned.

## File layout

```
Header        80 bytes, at offset 0
Array table   48 bytes per array, at offset 80
Names         UTF-8 array names, concatenated, no separators
Metadata      UTF-8 JSON object
(zero padding to the next multiple of 64)
Array data    each array at its table offset, 64-byte aligned
```

### Header (80 bytes)

| Offset | Type | Field | Value |
|---|---|---|---|
| 0 | `[u8; 8]` | magic | `MTPBNDL\0` |
| 8 | `u32` | format version | 1 |
| 12 | `u32` | header size | 80 |
| 16 | `u64` | layout fingerprint | FNV-1a 64 of the layout string (below) |
| 24 | `u32` | array count | N |
| 28 | `u32` | reserved | 0 |
| 32 | `u64` | table offset | 80 |
| 40 | `u64` | names offset | 80 + 48 N |
| 48 | `u64` | names length | bytes |
| 56 | `u64` | metadata offset | names offset + names length |
| 64 | `u64` | metadata length | bytes |
| 72 | `u64` | file length | the size of the file |

### Array table entry (48 bytes)

| Offset | Type | Field |
|---|---|---|
| 0 | `u64` | name offset, in the names blob |
| 8 | `u32` | name length, bytes |
| 12 | `u8` | dtype code: 1 `f64`, 2 `i64`, 3 `u8`, 4 `bool` (one byte, 0 or 1) |
| 13 | `u8` | ndim: 1 or 2 |
| 14 | `u16` | reserved, 0 |
| 16 | `u64` | dim 0 |
| 24 | `u64` | dim 1 (0 when ndim is 1) |
| 32 | `u64` | data offset (multiple of 64) |
| 40 | `u64` | data length, bytes (= dim 0 x max(dim 1, 1) x item size) |

Arrays are C order (row-major). Names are unique.

## Arrays

| Name | dtype | Shape | Meaning |
|---|---|---|---|
| `road_coords` | f64 | (V, 2) | road vertices, map CRS metres |
| `road_offsets` | i64 | (E + 1,) | edge i is `road_coords[road_offsets[i]:road_offsets[i + 1]]`; starts at 0, ends at V, not decreasing |
| `road_classes` | u8 | (E,) | index into `ROAD_CLASSES` |
| `road_twins` | bool | (E,) | reverse twin flag (`--road-twins drop`) |
| `polygons/<layer>/vertices` | f64 | (N, 2) | vertices of every polygon path of the layer |
| `polygons/<layer>/codes` | u8 | (N,) | matplotlib path code per vertex (1 MOVETO, 2 LINETO, 79 CLOSEPOLY): one MOVETO per ring |
| `polygons/<layer>/offsets` | i64 | (P + 1,) | polygon j is `vertices[offsets[j]:offsets[j + 1]]` (exterior ring, then holes) |
| `lines/<layer>/coords` | f64 | (N, 2) | vertices of every line of the layer |
| `lines/<layer>/offsets` | i64 | (L + 1,) | line j is `coords[offsets[j]:offsets[j + 1]]` |

A layer whose value is `None` in `PreparedData` (no data) has no arrays.

## Metadata (JSON)

```json
{"crs": {"type": "pyproj", "srs": "EPSG:32619"},
 "polygons": [["water", true], ["farmland", false], ...],
 "lines": [["rail", true]],
 "center_xy": [334321.0, 4521090.5]}
```

- `crs`: `{"type": "pyproj", "srs": ...}` (the `pyproj.CRS` input string, as
  pickle keeps it) or `{"type": "str", "value": ...}`.
- `polygons`, `lines`: layer names in `PreparedData` order; `false` means `None`.
- `center_xy` (optional): the map center `[x, y]` in the map CRS, from
  `Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon, lat)`.
  Two finite JSON numbers written with `repr`, so they read back bit for bit.
  A file without the key is valid (a reader projects the center itself); a
  present key that is not two finite numbers makes the file invalid. The key
  is not part of the layout fingerprint and needs no version bump.

## Layout fingerprint

FNV-1a 64 (offset basis `0xcbf29ce484222325`, prime `0x100000001b3`) of the
UTF-8 string `bundle_format.LAYOUT`, which names the arrays, their dtypes and shapes,
the metadata keys and the `ROAD_CLASSES` order. A change to any of them changes
the fingerprint, so an old file is a cache miss even at the same format version.

## Readers

A reader rejects the file (the Python cache treats it as a miss, logs a
warning, rebuilds and overwrites it) when any of these fails: size at least
80 bytes; magic; format version; header size; fingerprint; file length equal
to the size; table, names and metadata in bounds and in this order; names
UTF-8 and unique; known dtype code; ndim 1 or 2; data offset a multiple of 64,
after the metadata and in bounds; data length equal to the shape. The Python
reader then checks the schema: the arrays above with their dtypes, matching
lengths, offsets from 0 to the vertex count and not decreasing, road classes
in range, bool bytes 0 or 1.

## Versions

Bump `FORMAT_VERSION` for a change to the header, table or encoding; bump
`PREPARED_CACHE_VERSION` (`maptoposter/cache.py`) for any change, so old files
are not looked up at all.
