from collections.abc import Buffer

def encode_idat(rgba: Buffer, width: int, height: int, level: int, threads: int) -> list[bytes]:
    """
    The data of the PNG IDAT chunks, one bytes object per chunk: the zlib stream
    of the 8-bit RGB scanlines (filter type 0) of rgba, a C-contiguous buffer of height rows of width RGBA
    pixels (alpha is dropped). level is the zlib level (0-9); up to threads row
    chunks are compressed at the same time. The GIL is released while it works;
    do not change rgba during the call. Raises ValueError for a bad argument.
    """

def blend_hillshade(
    region: Buffer, grid: Buffer, u: Buffer, v: Buffer, rgb: tuple[int, int, int], band_rows: int, threads: int
) -> None:
    """
    Blend the hillshade color rgb into region, in place: the bilinear upsample
    of the float32 alpha grid (shape (rows, columns), values 0 to 1) at the
    float64 grid columns u and rows v of the pixel centres, then for each of
    R, G and B p + (((c - p) * trunc(alpha * 256 + 0.5)) >> 8), as
    render.terrain's numpy blend. region is a writable (len(v), len(u), 4)
    uint8 buffer, for example a view of the Agg canvas; its rows can be apart,
    its pixels must be contiguous in each row. Bands of band_rows rows run on
    up to threads threads. The GIL is released while it works; do not use
    region during the call. Raises ValueError for a bad argument.
    """

def blend_fade(region: Buffer, tables: Buffer, starts: Buffer, band_rows: int, threads: int) -> None:
    """
    Apply one lookup table per run of rows to the R, G and B bytes of region,
    in place, as render.fades's numpy blend. Run i is the rows starts[i] to
    starts[i + 1] (int64, from 0, increasing); tables is a uint8 buffer of
    shape (len(starts), 256, 3): the new (R, G, B) of each 8-bit value. region
    is a writable (rows, columns, 4) uint8 buffer, for example a view of the
    Agg canvas; its rows can be apart, its pixels must be contiguous in each
    row. Bands of band_rows rows run on up to threads threads. The GIL is
    released while it works; do not use region during the call. Raises
    ValueError for a bad argument.
    """

def render_poster_png(
    bundle_path: str,
    layout_json: str,
    extras: bytes,
    out_path: str,
    software: bytes | None,
    threads: int,
    png_threads: int,
) -> None:
    """
    Render a poster and write it as an RGB PNG to out_path: the map layers of
    layout_json (maptoposter-rs/LAYOUT.md) built from the prepared bundle file
    bundle_path (memory-mapped) and the records of extras (a
    maptoposter-rs/FORMAT.md scene for the same canvas: the --topo hillshade,
    fades, glyph bitmaps, other paths) at their places between the map layers
    (the layout's extras_at; after the map without it), drawn as matplotlib's
    Agg draws them. The PNG has the chunks
    of maptoposter.render.png: IHDR, a tEXt "Software" chunk with the Latin-1
    bytes software (None: no chunk), pHYs at the layout dpi, IDAT, IEND. The
    map is rendered on threads threads and the PNG compressed on png_threads
    threads; the bytes do not depend on either. The GIL is released while it
    works. Raises ValueError for an invalid layout, bundle, extras or thread
    count, OSError when a file cannot be read or written, RuntimeError for a
    failure in the renderer (a panic included).
    """

# macOS arm64 builds only: the module has no utm_forward on other targets.
def utm_forward(lon: Buffer, lat: Buffer, x: Buffer, y: Buffer, zone: int, south: bool, threads: int) -> None:
    """
    macOS arm64 builds only (other builds do not define it; maptoposter uses
    pyproj there).
    Project the points (lon[i], lat[i]) (float64 degrees) to WGS 84 / UTM zone
    zone (1 to 60; south for a southern zone), writing the easting to x[i] and
    the northing to y[i] (writable float64 buffers of the same length, not
    overlapping lon or lat). The arithmetic follows PROJ 9.8.1's Poder/Engsager
    transverse Mercator as compiled for macOS arm64, so the result is
    bit-identical to pyproj's Transformer.from_crs("epsg:4326", <UTM CRS>,
    always_xy=True) there; another PROJ build can differ in the last bits, so
    compare a sample with PROJ. NaN in gives NaN, a point PROJ cannot project
    gives inf. All buffers must be C-contiguous. Runs on threads threads; the
    result does not depend on them. The GIL is released while it works; do not
    use the buffers during the call. Raises ValueError for a bad argument.
    """

def road_twin_flags(coords: Buffer, offsets: Buffer, classes: Buffer, out: Buffer, threads: int) -> None:
    """
    Write the reverse twin flag (0 or 1) of each road edge to out, as
    maptoposter.prepare._road_twin_flags: coords is the (V, 2) float64 vertex
    array, edge i the vertices offsets[i] to offsets[i + 1] (int64, from 0 to
    V, not decreasing), classes its uint8 road class; out is a writable uint8
    buffer of one byte per edge (a bool array's view). All buffers must be
    C-contiguous. Runs on threads threads; the result does not depend on them.
    The GIL is released while it works; do not use the buffers during the
    call. Raises ValueError for a bad argument.
    """
