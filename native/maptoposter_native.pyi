from collections.abc import Buffer

def encode_idat(rgba: Buffer, width: int, height: int, level: int, threads: int) -> list[bytes]:
    """
    The data of the PNG IDAT chunks, one bytes object per chunk: the zlib stream
    of the 8-bit RGB scanlines (filter type 0) of rgba, a C-contiguous buffer of height rows of width RGBA
    pixels (alpha is dropped). level is the zlib level (0-9); up to threads row
    chunks are compressed at the same time. The GIL is released while it works;
    do not change rgba during the call. Raises ValueError for a bad argument.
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
    poster is rendered and compressed in row chunks of about 2 MiB of RGBA
    (never the whole canvas at once) on one pool of max(threads, png_threads)
    threads; the bytes do not depend on either. out_path is not created when
    the render fails. The GIL is released while it works. Raises ValueError for an invalid layout, bundle, extras or thread
    count, OSError when a file cannot be read or written, RuntimeError for a
    failure in the renderer (a panic included).
    """
