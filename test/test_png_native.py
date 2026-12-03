"""render.png with and without the optional native IDAT encoder (maptoposter_native).

The tests that call the extension skip when it is not installed.
"""

import multiprocessing
import struct
import sys
import zlib
from collections.abc import Buffer, Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from matplotlib.figure import Figure
from matplotlib.transforms import Bbox
from PIL import Image

from maptoposter.render import bands, png
from maptoposter.render import native as render_native

# 1000 x 1260 px at DPI: the RGBA buffer (5 MB) is more than two native row chunks.
WIDTH_IN, HEIGHT_IN, DPI = 5.0, 6.3, 200


@pytest.fixture(autouse=True)
def _fresh_lookup() -> Iterator[None]:
    """Each test looks up the native encoder again (the lookup is cached per process)."""
    png._native_encode_idat.cache_clear()
    yield
    png._native_encode_idat.cache_clear()


@pytest.fixture
def native() -> ModuleType:
    module: ModuleType = pytest.importorskip("maptoposter_native")
    return module


def _save(path: Path) -> None:
    """Draw a small poster-like figure and save it through _save_png_rgb."""
    fig = Figure(figsize=(WIDTH_IN, HEIGHT_IN))
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_axis_off()
    x = np.linspace(0.0, 10.0, 400)
    for k in range(12):
        ax.plot(x, np.sin(x + k) * (k + 1), linewidth=0.3 + 0.2 * k, color=f"C{k % 10}")
    ax.text(0.5, 0.1, "Venice", transform=ax.transAxes, fontsize=30)
    png._save_png_rgb(fig, str(path), "#f5f0e6", Bbox([[0.0, 0.0], [WIDTH_IN, HEIGHT_IN]]), DPI)


def _chunks(path: Path) -> list[tuple[bytes, bytes]]:
    """(type, data) of each chunk of a PNG file."""
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    chunks, pos = [], 8
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        chunks.append((data[pos + 4:pos + 8], data[pos + 8:pos + 8 + length]))
        pos += 12 + length
    return chunks


def _scanlines(rgba: np.ndarray) -> bytes:
    """RGB scanlines with filter type 0 of an (height, width, 4) uint8 array."""
    height = rgba.shape[0]
    rows = np.concatenate([np.zeros((height, 1), np.uint8), rgba[:, :, :3].reshape(height, -1)], axis=1)
    return rows.tobytes()


def test_native_and_python_encoders_give_the_same_pixels_and_chunks(
    native: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert png._native_encode_idat() is native.encode_idat
    _save(tmp_path / "native.png")
    monkeypatch.setenv(render_native.NATIVE_ENV, "0")
    png._native_encode_idat.cache_clear()
    _save(tmp_path / "python.png")

    native_chunks, python_chunks = _chunks(tmp_path / "native.png"), _chunks(tmp_path / "python.png")
    # The native encoder writes one IDAT chunk per chunk of rows (consecutive, as PNG requires).
    idat_count = sum(kind == b"IDAT" for kind, _ in native_chunks)
    assert idat_count >= 1
    assert [kind for kind, _ in native_chunks] == [b"IHDR", b"tEXt", b"pHYs"] + [b"IDAT"] * idat_count + [b"IEND"]
    assert [kind for kind, _ in python_chunks] == [b"IHDR", b"tEXt", b"pHYs", b"IDAT", b"IEND"]
    assert [c for c in native_chunks if c[0] != b"IDAT"] == [c for c in python_chunks if c[0] != b"IDAT"]
    with Image.open(tmp_path / "native.png") as a, Image.open(tmp_path / "python.png") as b:
        assert a.mode == b.mode == "RGB"
        assert a.size == b.size == (1000, 1260)
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_native_env_zero_forces_the_python_encoder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(render_native.NATIVE_ENV, "0")
    assert png._native_encode_idat() is None


def test_python_encoder_without_the_extension(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv(render_native.NATIVE_ENV, raising=False)
    monkeypatch.setitem(sys.modules, "maptoposter_native", None)  # import raises ImportError
    assert png._native_encode_idat() is None
    _save(tmp_path / "python.png")
    with Image.open(tmp_path / "python.png") as image:
        assert image.size == (1000, 1260)


def _record_threads(path: str) -> list[int]:
    """Save through _save_png_rgb with a recording encoder; the thread counts it got."""
    threads: list[int] = []

    def encode_idat(rgba: Buffer, width: int, height: int, level: int, thread_count: int) -> list[bytes]:
        threads.append(thread_count)
        return [zlib.compress(_scanlines(np.frombuffer(rgba, np.uint8).reshape(height, width, 4)), level)]

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(png, "_native_encode_idat", lambda: encode_idat)
        _save(Path(path))
    return threads


def test_thread_count_in_the_main_process(tmp_path: Path) -> None:
    assert _record_threads(str(tmp_path / "main.png")) == [min(bands.thread_count(), png.PNG_MAX_THREADS)]
    with Image.open(tmp_path / "main.png") as image:
        assert image.size == (1000, 1260)


def test_thread_count_is_one_in_a_spawned_worker(tmp_path: Path) -> None:
    """An --all-themes style worker (spawned process) encodes on one thread."""
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
        assert pool.submit(_record_threads, str(tmp_path / "child.png")).result() == [1]


def test_native_stream_is_the_scanlines_for_any_thread_count(native: ModuleType) -> None:
    rng = np.random.default_rng(7)
    for height, width in ((1, 1), (1, 500), (700, 1), (1300, 900)):
        rgba = rng.integers(0, 256, (height, width, 4), dtype=np.uint8)
        rgba[: height // 2] = 40  # A flat area.
        one = native.encode_idat(rgba, width, height, 1, 1)
        assert zlib.decompress(b"".join(one)) == _scanlines(rgba)
        assert native.encode_idat(memoryview(rgba), width, height, 1, 8) == one


@pytest.mark.parametrize(
    ("size", "width", "height", "level", "threads", "message"),
    [
        (15, 2, 2, 1, 1, "buffer is 15 bytes, expected 16"),
        (16, 2, 2, 10, 1, "compression level"),
        (16, 2, 2, 1, 0, "thread count"),
        (16, 0, 2, 1, 1, "at least 1x1"),
        (16, 2, 0, 1, 1, "at least 1x1"),
    ],
)
def test_native_bad_arguments_raise_value_error(
    native: ModuleType, size: int, width: int, height: int, level: int, threads: int, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        native.encode_idat(bytes(size), width, height, level, threads)


def test_native_rejects_a_strided_buffer(native: ModuleType) -> None:
    strided = np.zeros((2, 4, 4), np.uint8)[:, ::2]
    with pytest.raises(ValueError, match="C-contiguous"):
        native.encode_idat(strided, 2, 2, 1, 1)
