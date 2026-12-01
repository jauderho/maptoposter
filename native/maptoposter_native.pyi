from collections.abc import Buffer

def encode_idat(rgba: Buffer, width: int, height: int, level: int, threads: int) -> list[bytes]:
    """
    The data of the PNG IDAT chunks, one bytes object per chunk: the zlib stream
    of the 8-bit RGB scanlines (filter type 0) of rgba, a C-contiguous buffer of height rows of width RGBA
    pixels (alpha is dropped). level is the zlib level (0-9); up to threads row
    chunks are compressed at the same time. The GIL is released while it works;
    do not change rgba during the call. Raises ValueError for a bad argument.
    """
