"""
Capture cache: the captures of the native PNG renderer as files in CACHE_DIR/captures.

A native poster (render.native_poster) is drawn in two steps: the capture
(matplotlib builds the figure and records the layout JSON and the extra
records: text glyph bitmaps, fades, divider, attribution, hillshade,
contours and --gpx paths) and the render (maptoposter_native.render_poster_png
draws the map from the prepared bundle file and the extra records). A
capture takes 13-57 ms per poster on an Apple M2, and the matplotlib import
about 0.5 s per run. This module keeps each capture in a file, so a warm run
renders with no capture; when every poster of the run is cached, the cli
renders them with no matplotlib import (cli._render_from_captures).

The file name is the cache key (capture_key): a SHA-256 of all that changes
the bytes of a capture. See CAPTURE_FORMAT.md for the list and the file
format. Nothing in a file is ever unpickled or executed. A file that fails
any check (missing, truncated, corrupt, another version or key) is a miss:
the poster is captured again and the file written again (atomically).

This module also has the parts of the native render that need no matplotlib
(NativeRender, NativeJob and their log lines), for that warm run.

Environment:
  MAPTOPOSTER_CAPTURE_CACHE   "0": no capture cache (no reads, no writes).
"""

import dataclasses
import functools
import hashlib
import importlib.metadata
import importlib.util
import json
import logging
import os
import platform
import struct
import sys
import time
from collections.abc import Buffer, Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, Final, Protocol
lazy from concurrent.futures import ThreadPoolExecutor

lazy import numpy as np

from maptoposter import config
from maptoposter.cache import _atomic_write
from maptoposter.fonts import default_font_paths
from maptoposter.render.native import NATIVE_RENDER_ENV, native_module

if TYPE_CHECKING:
    # Only used for type hints.
    from maptoposter.options import RenderOptions
    from maptoposter.themes import Theme

logger = logging.getLogger(__name__)
# NativeRender and NativeJob log the lines of the native renderer and of
# render_poster: under those modules' logger names, as before they moved here.
_native_logger = logging.getLogger("maptoposter.render.native_poster")
_poster_logger = logging.getLogger("maptoposter.render.poster")

CAPTURE_CACHE_ENV: Final = "MAPTOPOSTER_CAPTURE_CACHE"
CAPTURES_DIR: Final = "captures"
MAGIC: Final = b"MTPCAPT\0"
# Bump when the file format changes. A change of the capture code needs no
# bump: the key has a hash of the package source (_code_digest).
FORMAT_VERSION: Final = 1
# Header: magic, format version, header size, key (SHA-256), SHA-256 of the
# payload, canvas width and height, layout, software and extras lengths.
_HEADER: Final = struct.Struct("<8sII32s32sIIQQQ")
HEADER_SIZE: Final = _HEADER.size
# Distributions whose code makes or shapes a capture (in the key by version).
_DISTRIBUTIONS: Final = ("matplotlib", "numpy", "pyproj", "contourpy", "pillow", "kiwisolver", "fonttools")
# Environment variables that change the PROJ data (get_crop_limits, --gpx routes).
_PROJ_ENV: Final = ("PROJ_DATA", "PROJ_LIB", "PROJ_NETWORK")
# The maptoposter package directory (its source is in the key).
_PACKAGE: Final = Path(__file__).resolve().parent.parent
# The bundle header, array table and metadata are at the start of the file.
_BUNDLE_HEAD_BYTES: Final = 64 * 1024


class _Hasher(Protocol):
    def update(self, data: Buffer, /) -> None: ...


class CaptureFileError(Exception):
    """A capture cache file that is not valid for this reader."""


class _Uncacheable(Exception):
    """A poster input that the cache key cannot hold: the poster is not cached."""


@dataclass(frozen=True, slots=True)
class CapturedPoster:
    """What render_poster_png needs besides the bundle file: the capture's canvas, layout JSON and extra records, and the PNG Software text."""

    width: int
    height: int
    layout_json: str
    extras: bytes
    software: bytes


class RenderPosterPng(Protocol):
    """maptoposter_native.render_poster_png."""

    def __call__(
        self, bundle_path: str, layout_json: str, extras: bytes, out_path: str, software: bytes | None,
        threads: int, png_threads: int,
    ) -> None: ...


def render_function() -> RenderPosterPng | None:
    """
    maptoposter_native.render_poster_png for a warm run with no matplotlib import.

    None as native_poster.ineligible_reason gives a reason: MAPTOPOSTER_NATIVE_RENDER=0,
    MAPTOPOSTER_NATIVE=0, no extension or an extension without render_poster_png.
    """
    if os.environ.get(NATIVE_RENDER_ENV) == "0":
        return None
    module = native_module()
    if module is None:
        return None
    render: RenderPosterPng | None = getattr(module, "render_poster_png", None)
    return render


class _MapCoverage(Protocol):
    """maptoposter_native.MapCoverage."""

    def render_poster_png(
        self, layout_json: str, extras: bytes, out_path: str, software: bytes | None, threads: int, png_threads: int,
    ) -> None: ...


def shared_render_function(
    render_png: RenderPosterPng, map_bundle: str, map_layout: str, threads: int
) -> RenderPosterPng:
    """
    render_png with the map of map_bundle and map_layout computed once, for the posters of a run (--all-themes).

    The themes of a run differ in colors only: the map paths, strokes and
    Agg coverage are the same. maptoposter_native.MapCoverage computes them
    on threads threads; the result renders each poster of map_bundle with
    them, with the bytes of render_png (a poster with other map geometry is
    rendered from the bundle file), and any other poster with render_png.
    render_png itself when it is not the extension's render_poster_png (only
    that one gives the bytes of MapCoverage), when the extension has no
    MapCoverage, or when MapCoverage fails (debug log): each poster is then
    rendered on its own, and fails on its own.
    """
    module = native_module()
    coverage_class: Callable[[str, str, int], _MapCoverage] | None = getattr(module, "MapCoverage", None)
    own_render: object = getattr(module, "render_poster_png", None)
    if coverage_class is None or render_png is not own_render:
        return render_png
    try:
        coverage = coverage_class(map_bundle, map_layout, threads)
    except (OSError, ValueError, RuntimeError) as e:
        _native_logger.debug("Shared map coverage failed (%s: %s); rendering each poster on its own", type(e).__name__, e)
        return render_png

    def render(
        bundle_path: str, layout_json: str, extras: bytes, out_path: str, software: bytes | None,
        threads: int, png_threads: int,
    ) -> None:
        if bundle_path != map_bundle:
            render_png(bundle_path, layout_json, extras, out_path, software, threads, png_threads)
            return
        coverage.render_poster_png(layout_json, extras, out_path, software, threads, png_threads)

    return render


def shared_render_function_later(
    render_png: RenderPosterPng, map_bundle: str, map_layout: str, threads: int
) -> RenderPosterPng:
    """
    shared_render_function computed on a thread of its own: returns at once, and each render waits for it.

    The caller goes on meanwhile (render_all_themes: the capture template
    and the next captures). The renders have the bytes of render_png either way.
    """
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="maptoposter-map")
    shared = executor.submit(shared_render_function, render_png, map_bundle, map_layout, threads)
    executor.shutdown(wait=False)

    def render(
        bundle_path: str, layout_json: str, extras: bytes, out_path: str, software: bytes | None,
        threads: int, png_threads: int,
    ) -> None:
        shared.result()(bundle_path, layout_json, extras, out_path, software, threads, png_threads)

    return render


@dataclass(frozen=True, slots=True)
class NativeRender:
    """A captured poster, ready for maptoposter_native.render_poster_png."""

    render_png: RenderPosterPng
    bundle_path: str
    poster: CapturedPoster

    def render(self, output_file: str, threads: int, png_threads: int) -> None:
        """Render and write the PNG. No Python work: safe on a worker thread (the extension releases the GIL)."""
        p = self.poster
        self.render_png(self.bundle_path, p.layout_json, p.extras, output_file, p.software, threads, png_threads)

    def log_rendered(self) -> None:
        if not _native_logger.isEnabledFor(logging.DEBUG):
            return
        layers = json.loads(self.poster.layout_json).get("layers")
        _native_logger.debug(
            "Native render: %dx%d, %d map layers, %d bytes of extra records", self.poster.width, self.poster.height,
            len(layers) if isinstance(layers, list) else 0, len(self.poster.extras),
        )


def log_render_failure(error: Exception) -> None:
    """The warning of a failed native render (matplotlib draws the poster instead)."""
    _native_logger.warning("⚠ Native render failed (%s: %s); drawing with matplotlib", type(error).__name__, error)


def log_start(theme: Theme, output_file: str, options: RenderOptions) -> float:
    """render_poster's first lines; returns the start time of the render stage."""
    render_start = time.perf_counter()
    _poster_logger.info("Rendering '%s' poster for %s, %s...", theme.get("name", "theme"), options.city, options.country)
    _poster_logger.debug(
        "Render: format=%s size=%sx%s in output=%s", options.output_format, options.width, options.height, output_file
    )
    return render_start


def log_saving(output_file: str) -> None:
    _poster_logger.info("Saving to %s...", output_file)


def log_done(output_file: str, render_start: float) -> None:
    _poster_logger.info("✓ Done! Poster saved as %s", output_file)
    _poster_logger.debug("Render stage took %.2fs", time.perf_counter() - render_start)


@dataclass(slots=True)
class NativeJob:
    """
    A poster ready for the native renderer, not yet rendered (render_poster with defer_native, or a cached capture).

    render runs on any thread; finish runs on the thread that made the job,
    after render: on a render error it logs the warning and draws the poster
    with matplotlib (fallback), as save_png's fallback does. after_capture,
    if any, is work of the capture that the poster does not need (the
    capture template, render.poster): the thread that made the job runs it
    once the render is on its way.
    """

    output_file: str
    native_render: NativeRender
    fallback: Callable[[], None]
    render_start: float
    after_capture: Callable[[], None] | None = None

    def render(self, threads: int, png_threads: int) -> str:
        """Render and write the poster; returns its output file."""
        self.native_render.render(self.output_file, threads, png_threads)
        return self.output_file

    def finish(self, error: Exception | None) -> None:
        if error is None:
            self.native_render.log_rendered()
        else:
            log_render_failure(error)
            self.fallback()
        log_done(self.output_file, self.render_start)

    def render_now(self, threads: int, png_threads: int) -> None:
        """Render on this thread, then finish."""
        try:
            self.render(threads, png_threads)
        except Exception as e:  # noqa: BLE001 - never lose a poster: matplotlib draws it instead.
            self.finish(e)
            return
        self.finish(None)


def cached_job(
    render_png: RenderPosterPng, bundle_path: str, theme: Theme, output_file: str, options: RenderOptions,
    poster: CapturedPoster, fallback: Callable[[], None],
) -> NativeJob:
    """The NativeJob of a cached capture, with the log lines of render_poster up to the render."""
    render_start = log_start(theme, output_file, options)
    log_saving(output_file)
    return NativeJob(output_file, NativeRender(render_png, bundle_path, poster), fallback, render_start)


# --- Cache key -------------------------------------------------------------------


def enabled() -> bool:
    """False with MAPTOPOSTER_CAPTURE_CACHE=0."""
    return os.environ.get(CAPTURE_CACHE_ENV) != "0"


def capture_key(bundle_path: str, theme: Theme, options: RenderOptions) -> str | None:
    """
    The cache key of a native poster's capture (64 hex digits), or None for no caching.

    None with MAPTOPOSTER_CAPTURE_CACHE=0, or when an input cannot be read
    (the bundle or a font file) or held by the key (a value of an unknown
    type, the monospace font that matplotlib picks when the default fonts
    are missing); debug log.
    """
    return cache_key(bundle_path, theme, options, FORMAT_VERSION)


def cache_key(bundle_path: str | None, theme: object, options: RenderOptions, version: object) -> str | None:
    """
    capture_key with theme (any value _feed takes) and version (the file format) as given.

    render.capture_template keys its templates with the theme's shape instead
    of the theme; render.cross_template with no bundle (bundle_path None).
    """
    if not enabled():
        return None
    h = hashlib.sha256()
    try:
        _feed(h, (
            version, _runtime_digest(), _matplotlibrc_files(), [os.environ.get(name) for name in _PROJ_ENV],
            None if bundle_path is None else _file_identity(bundle_path), theme, options, _font_digests(options.fonts),
        ))
    except (OSError, _Uncacheable) as e:
        logger.debug("Capture cache: not used for this poster (%s)", e)
        return None
    return h.hexdigest()


def _tagged(h: _Hasher, tag: bytes, data: bytes) -> None:
    h.update(tag + struct.pack("<Q", len(data)))
    h.update(data)


def _feed(h: _Hasher, value: object) -> None:
    """Hash value, with its type and length, so that no two values give the same bytes."""
    match value:
        case None:
            h.update(b"N")
        case bool():
            h.update(b"T" if value else b"F")
        case int():
            _tagged(h, b"I", str(value).encode())
        case float():
            _tagged(h, b"D", value.hex().encode())
        case str():
            _tagged(h, b"S", value.encode("utf-8", "surrogatepass"))
        case bytes():
            _tagged(h, b"B", value)
        case list() | tuple():
            h.update(b"L" + struct.pack("<Q", len(value)))
            for item in value:
                _feed(h, item)
        case dict():
            h.update(b"M" + struct.pack("<Q", len(value)))
            keys = list(value)
            if not all(isinstance(k, str) for k in keys):
                raise _Uncacheable("a mapping with keys that are not strings")
            for k in sorted(keys):
                _feed(h, k)
                _feed(h, value[k])
        case _ if dataclasses.is_dataclass(value) and not isinstance(value, type):
            # Every field, so a new field of RenderOptions is in the key at once.
            _tagged(h, b"C", f"{type(value).__module__}.{type(value).__qualname__}".encode())
            for f in dataclasses.fields(value):
                _feed(h, f.name)
                _feed(h, getattr(value, f.name))
        case _:
            _feed_array(h, value)


def _feed_array(h: _Hasher, value: object) -> None:
    # numpy is imported here only: a poster without arrays (no --gpx, no --topo) needs none.
    if not isinstance(value, (np.ndarray, np.generic)):
        raise _Uncacheable(f"a value of type {type(value).__name__}")
    array = np.ascontiguousarray(value)
    if array.dtype.hasobject:
        raise _Uncacheable("an array of objects")
    # dtype and shape give the length of the data.
    _tagged(h, b"A", f"{array.dtype.str}{array.shape}".encode())
    h.update(array.data)


@functools.cache
def _runtime_digest() -> bytes:
    """The inputs of a capture that do not change while the process runs: Python, the platform, versions, code."""
    h = hashlib.sha256()
    versions = [_version(name) for name in _DISTRIBUTIONS]
    spec = importlib.util.find_spec("maptoposter_native")
    extension = None if spec is None or spec.origin is None else _file_identity(spec.origin, head=False)
    _feed(h, (sys.version, sys.platform, platform.machine(), versions, extension, _code_digest()))
    return h.digest()


def _version(name: str) -> str | None:
    """
    importlib.metadata.version(name), or None if the distribution is not installed.

    The Version field of the first distribution found is read from its
    METADATA file directly: version() parses the file with the email
    package, whose import takes about 10 ms on an Apple M2 (each run
    computes the cache key). Anything else (no METADATA file, no Version
    field) is left to version().

    The search skips the sys.path entries that do not exist (such as the
    lib/python3XX.zip of a standard install): they hold no distribution,
    and importlib.metadata imports zipfile (about 1 ms) to try each as a zip
    file. The other entries are searched in order, as version() does.
    """
    path = [entry for entry in sys.path if os.path.exists(entry or ".")]
    dist = next(iter(importlib.metadata.Distribution.discover(name=name, path=path)), None)
    text = None if dist is None else dist.read_text("METADATA")
    # The header fields end at the first empty line.
    for line in (text or "").splitlines():
        if not line:
            break
        field, colon, value = line.partition(":")
        if colon and field.lower() == "version":
            return value.lstrip(" \t")
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


@functools.cache
def _code_digest(package: Path = _PACKAGE) -> bytes:
    """SHA-256 of the maptoposter package source: any code change is a new key, with no version to bump."""
    h = hashlib.sha256()
    for name in sorted(_python_files(str(package))):
        _feed(h, (name, (package / name).read_bytes()))
    return h.digest()


def _python_files(directory: str, prefix: str = "") -> Iterator[str]:
    """
    The paths (relative to directory, with "/") of the *.py entries under directory: those of Path.rglob("*.py").

    os.scandir: about 0.7 ms less than rglob on an Apple M2. As rglob, it
    does not follow symlinks to directories, and matches the suffix with
    the case rule of the platform (os.path.normcase). Unlike rglob, it
    raises OSError for a directory it cannot read (no cache key).
    """
    with os.scandir(directory) as entries:
        for entry in entries:
            name = prefix + entry.name
            if os.path.normcase(entry.name).endswith(".py"):
                yield name
            if entry.is_dir(follow_symlinks=False):
                yield from _python_files(entry.path, name + "/")


def _matplotlibrc_files() -> list[tuple[str, bytes]]:
    """
    The user matplotlibrc files matplotlib may read (matplotlib.matplotlib_fname), with their contents.

    Each candidate that exists, not only the one matplotlib picks: a file
    more is only a new key. The matplotlibrc of matplotlib itself goes with
    its version.
    """
    home = Path(os.path.expanduser("~"))
    candidates = [Path.cwd() / "matplotlibrc"]
    if rc := os.environ.get("MATPLOTLIBRC"):
        candidates += [Path(rc), Path(rc) / "matplotlibrc"]
    if config_dir := os.environ.get("MPLCONFIGDIR"):
        candidates.append(Path(config_dir) / "matplotlibrc")
    xdg = os.environ.get("XDG_CONFIG_HOME") or str(home / ".config")
    candidates += [Path(xdg) / "matplotlib" / "matplotlibrc", home / ".matplotlib" / "matplotlibrc"]
    return [(str(path), path.read_bytes()) for path in candidates if path.is_file()]


def _file_identity(path: str, head: bool = True) -> tuple[str, int, int, int, int, bytes]:
    """The path, device, inode, size and mtime of a file, and a hash of its first bytes (head)."""
    st = os.stat(path)
    digest = b""
    if head:
        with Path(path).open("rb") as f:
            digest = hashlib.sha256(f.read(_BUNDLE_HEAD_BYTES)).digest()
    return (path, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, digest)


# Font file digests by (path, device, inode, size, mtime): read once per process.
_FONT_DIGESTS: dict[tuple[str, int, int, int, int], bytes] = {}


def _font_digests(fonts: dict[str, str] | None) -> list[tuple[str, str, bytes]]:
    """
    (weight, path, SHA-256) of the font files a capture reads: --font-family and the defaults.

    render.text draws the attribution with the default fonts always. Without
    them it uses matplotlib's monospace family, which depends on the fonts
    of the system: not cached.
    """
    defaults = default_font_paths()
    if not all(Path(path).is_file() for path in defaults.values()):
        raise _Uncacheable("the default fonts are missing")
    out: list[tuple[str, str, bytes]] = []
    for weight, path in [*sorted(defaults.items()), *sorted((fonts or {}).items())]:
        st = os.stat(path)
        stamp = (path, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
        digest = _FONT_DIGESTS.get(stamp)
        if digest is None:
            digest = _FONT_DIGESTS[stamp] = hashlib.sha256(Path(path).read_bytes()).digest()
        out.append((weight, path, digest))
    return out


# --- Cache files -----------------------------------------------------------------


def capture_path(key: str) -> Path:
    """The cache file of a capture_key."""
    return Path(config.CACHE_DIR) / CAPTURES_DIR / f"{key}.mtpc"


def write_capture(f: BinaryIO, key: str, poster: CapturedPoster) -> None:
    """Write a capture file (CAPTURE_FORMAT.md) to an open binary file."""
    layout = poster.layout_json.encode()
    payload = (layout, poster.software, poster.extras)
    digest = hashlib.sha256()
    for part in payload:
        digest.update(part)
    f.write(_HEADER.pack(
        MAGIC, FORMAT_VERSION, HEADER_SIZE, bytes.fromhex(key), digest.digest(), poster.width, poster.height,
        len(layout), len(poster.software), len(poster.extras),
    ))
    f.writelines(payload)


def read_capture(data: bytes, key: str) -> CapturedPoster:
    """The CapturedPoster of the bytes of a capture file of key; raises CaptureFileError for any problem."""
    if len(data) < HEADER_SIZE:
        raise CaptureFileError(f"truncated: {len(data)} bytes, header needs {HEADER_SIZE}")
    (magic, version, header_size, file_key, digest, width, height, layout_length, software_length,
     extras_length) = _HEADER.unpack_from(data)
    if magic != MAGIC:
        raise CaptureFileError("bad magic")
    if version != FORMAT_VERSION:
        raise CaptureFileError(f"format version {version}, expected {FORMAT_VERSION}")
    if header_size != HEADER_SIZE:
        raise CaptureFileError(f"header size {header_size}, expected {HEADER_SIZE}")
    if file_key != bytes.fromhex(key):
        raise CaptureFileError("the file is for another key")
    if HEADER_SIZE + layout_length + software_length + extras_length != len(data):
        raise CaptureFileError(f"file is {len(data)} bytes, the header says otherwise")
    payload = memoryview(data)[HEADER_SIZE:]
    if hashlib.sha256(payload).digest() != digest:
        raise CaptureFileError("payload checksum does not match")
    if width == 0 or height == 0:
        raise CaptureFileError("empty canvas")
    software_start = layout_length
    extras_start = software_start + software_length
    try:
        layout_json = bytes(payload[:software_start]).decode()
    except UnicodeDecodeError as e:
        raise CaptureFileError("bad layout text") from e
    return CapturedPoster(
        width, height, layout_json, bytes(payload[extras_start:]), bytes(payload[software_start:extras_start])
    )


def load(key: str, report: bool = True) -> CapturedPoster | None:
    """
    The cached capture of key, or None on a miss.

    An unreadable file is a miss with a warning (a debug line without
    report: the caller reads it again with report): it is written again
    after the capture.
    """
    path = capture_path(key)
    try:
        data = path.read_bytes()
        poster = read_capture(data, key)
    except FileNotFoundError:
        logger.debug("cache miss: capture")
        return None
    except (OSError, CaptureFileError) as e:
        if report:
            logger.warning("⚠ Capture cache file unreadable (%s); capturing again.", e)
        else:
            logger.debug("Capture cache file unreadable (%s)", e)
        return None
    logger.debug("cache hit: capture")
    return poster


def store(key: str, poster: CapturedPoster) -> None:
    """Write the capture of key atomically. A failure is a warning: the poster is still rendered."""
    try:
        _atomic_write(capture_path(key), lambda f: write_capture(f, key, poster))
    except OSError as e:
        logger.warning("⚠ Capture cache write failed (%s)", e)
