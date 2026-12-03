"""
PNG output: the RGB PNG writer for posters with an opaque background.

render_poster saves through _save_png_rgb when the theme background is
opaque, else through matplotlib's PNG writer at PNG_COMPRESS_LEVEL.
"""

import io
import struct
import zlib
from collections.abc import Buffer, Callable
from functools import cache
from pathlib import Path
from typing import override

# Lazy: the warm run from the capture cache (render.capture_cache) reads
# png_threads only, with no matplotlib import.
lazy import matplotlib
lazy import numpy as np
lazy from matplotlib.figure import Figure
lazy from matplotlib.transforms import Bbox
lazy from PIL import Image
lazy from zlib_ng import zlib_ng

from maptoposter.render import bands
from maptoposter.render.native import native_module

# Fast (but still lossless) PNG compression: pixel content is identical, this
# only trades a slightly larger file for materially faster encoding.
PNG_COMPRESS_LEVEL = 1

# Rows per RGBA -> RGB step in _save_png_rgb: the RGB copy of a step is
# small next to the full image (256 rows x 7200 px is 5.5 MB) and stays in
# the CPU cache, so the steps are also a little faster than one full convert.
PNG_CONVERT_ROWS = 256

# Threads of the native IDAT encoder at most (bands.thread_count() is the
# other limit). Measured on an Apple M2 (4 performance and 4 efficiency cores),
# encode of a 3630x4830 poster (Tokyo -d 18000): 93 ms wall and CPU on 1
# thread, 27 ms wall and 101 ms CPU on 4, 18 ms wall and 130 ms CPU on 8. More
# than 4 threads run on the slower efficiency cores and add CPU time.
PNG_MAX_THREADS = 4

type _EncodeIdat = Callable[[Buffer, int, int, int, int], list[bytes]]


@cache
def _native_encode_idat() -> _EncodeIdat | None:
    """maptoposter_native.encode_idat, or None for the Python encoder (render.native.native_module)."""
    native = native_module()
    if native is None:
        return None
    encode_idat: _EncodeIdat = native.encode_idat
    return encode_idat


class _RawView(io.BytesIO):
    """
    File for savefig(format="raw"): keeps a view of the Agg buffer, not a copy.

    matplotlib's print_raw writes the whole buffer in one write() call; the
    view keeps the buffer alive after the renderer is dropped.
    """

    view = memoryview(b"")

    @override
    def write(self, buffer: Buffer, /) -> int:
        self.view = memoryview(buffer)
        return self.view.nbytes


def _save_png_rgb(fig: Figure, output_file: str, facecolor: str, bbox: Bbox, dpi: int) -> None:
    """
    Save the figure as an RGB PNG (no alpha channel).

    Only for an opaque facecolor: then every pixel is opaque and dropping alpha
    is lossless. An RGB PNG encodes faster and is smaller than matplotlib's
    RGBA PNG. Same single draw pass and crop as savefig(bbox_inches=bbox), and
    the same pixels, dpi and "Software" text chunk as matplotlib's PNG writer.

    Encoded here with zlib, not with Pillow's PNG encoder: every row has PNG filter
    type 0 (None), then one zlib stream at PNG_COMPRESS_LEVEL. Pillow picks a
    filter per row (adaptive), which costs time and on these posters (flat
    areas, thin anti-aliased lines) gives larger files. Tokyo -d 18000, noir,
    encode after the draw: 0.31 s CPU and 13.6 MB with Pillow, 0.23 s and
    8.7 MB here (zlib 1.2.12). The pixels are the same.

    The zlib stream comes from zlib-ng (the zlib_ng package), not from the
    zlib module: same format, about half the CPU time at level 1 (Tokyo:
    0.20 s -> 0.10 s), files about 30% larger (8.7 MB -> 11.4 MB).

    Memory: the scanlines are the only full-size copy. savefig(format="raw")
    gives a view of the Agg buffer (_RawView, no copy), Pillow converts it to
    RGB in steps of PNG_CONVERT_ROWS rows into the scanlines, then the view
    is released before the compress. The stream is compressed in one call:
    a zlib-ng compressobj fed in steps gives different (valid) bytes.
    Tokyo -d 18000 peak RSS: 543 MB -> 388 MB, --dpi 600: 1.64 GB -> 0.93 GB.

    With the optional native extension (_native_encode_idat), Rust makes the
    same scanlines from the Agg buffer view in chunks of rows and compresses
    the chunks on threads (zlib-rs, a port of zlib-ng) as one zlib stream:
    same pixels, no full-size scanlines copy, the GIL is released. The bytes
    differ from zlib-ng's (each chunk starts with an empty window), the file
    is about 0.1% larger. Each chunk of rows is its own IDAT chunk, so the
    compressed data is not joined into one more copy. Encode only, 1 thread: Tokyo 104 ms -> 93 ms CPU,
    San Francisco --topo --dpi 600 (7260x9660): 325 ms -> 285 ms.
    """
    buf = _RawView()
    fig.savefig(buf, format="raw", facecolor=facecolor, bbox_inches=bbox, dpi=dpi)
    # The pixel size the Agg canvas used for the cropped figure: same rounding
    # as matplotlib's FigureCanvasBase.get_width_height (truncate, +1e-8 tolerance).
    width, height = int(bbox.width * dpi + 1e-8), int(bbox.height * dpi + 1e-8)
    if buf.view.nbytes != width * height * 4:
        raise RuntimeError(f"raw buffer is {buf.view.nbytes} bytes, expected {width}x{height} RGBA")
    encode_idat = _native_encode_idat()
    if encode_idat is not None:
        idat = encode_idat(buf.view, width, height, PNG_COMPRESS_LEVEL, png_threads())
        del buf
    else:
        raw = np.frombuffer(buf.view, dtype=np.uint8).reshape(height, 4 * width)  # No copy.
        del buf
        # One scanline per row: the filter type byte (0), then the RGB bytes.
        scanlines = np.empty((height, 1 + 3 * width), dtype=np.uint8)
        scanlines[:, 0] = 0
        for top in range(0, height, PNG_CONVERT_ROWS):
            rows = min(PNG_CONVERT_ROWS, height - top)
            rgba = Image.frombuffer("RGBA", (width, rows), raw[top:top + rows], "raw", "RGBA", 0, 1)
            # Pillow drops alpha about 6x faster than a strided numpy copy.
            scanlines[top:top + rows, 1:] = np.asarray(rgba.convert("RGB")).reshape(rows, 3 * width)
        del raw, rgba
        idat = [zlib_ng.compress(scanlines, PNG_COMPRESS_LEVEL)]
        del scanlines
    pixels_per_meter = int(dpi / 0.0254 + 0.5)  # Same rounding as Pillow's pHYs chunk.
    with Path(output_file).open("wb") as f:
        f.write(_PNG_SIGNATURE)
        f.write(_png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)))  # 8-bit RGB
        f.write(_png_chunk(b"tEXt", b"Software\0" + png_software()))
        f.write(_png_chunk(b"pHYs", struct.pack(">IIB", pixels_per_meter, pixels_per_meter, 1)))  # 1: per meter
        # One IDAT chunk per part of the zlib stream.
        f.writelines(_png_chunk(b"IDAT", data) for data in idat)
        f.write(_png_chunk(b"IEND", b""))


_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def png_software() -> bytes:
    """The text of the tEXt "Software" chunk (Latin-1), as matplotlib's PNG writer writes it."""
    return f"Matplotlib version{matplotlib.__version__}, https://matplotlib.org/".encode("latin-1")


def png_threads() -> int:
    """Threads of the native PNG encoder: bands.thread_count(), at most PNG_MAX_THREADS."""
    return min(bands.thread_count(), PNG_MAX_THREADS)


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    """One PNG chunk: length, type, data and the CRC-32 of type and data."""
    crc = zlib.crc32(data, zlib.crc32(chunk_type))
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)
