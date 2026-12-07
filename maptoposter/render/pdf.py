"""
PDF output: matplotlib's PDF stream compression on a second thread.

matplotlib's PdfFile compresses every small write to a PDF stream on the
drawing thread: about 30,000 zlib compress() calls (0.4 s) for the page
content of a large poster, in series with the path formatting. In
threaded_pdf_streams, each stream batches its writes into PDF_CHUNK_BYTES
chunks and a worker thread gives them, in order, to matplotlib's own
Stream.write (the same compressor object and the same input bytes). zlib
releases the GIL while it compresses, so the compression runs while the
drawing thread formats the next paths.

The PDF bytes are the same as matplotlib's: deflate output depends on the
input bytes, the level and the flush points, not on how the input is split
into compress() calls (test/test_pdf.py checks this on real poster streams).
"""

import logging
import threading
from collections import deque
from collections.abc import Callable, Generator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any

import matplotlib
from matplotlib.backends import backend_pdf

logger = logging.getLogger(__name__)

# The matplotlib series whose PdfFile and Stream this module was checked
# against (test/test_pdf.py). On another series PDF saves use matplotlib's
# own streams until the identity tests pass there and this is widened.
VERIFIED_MATPLOTLIB = (3, 11)

# Bytes of stream input per worker task. compress() takes the GIL again after
# each output block, and the drawing thread gives it up only at the switch
# interval (5 ms), so small chunks make the worker wait. Measured on an Apple
# M2 (Tokyo noir, a 9.9 MB page content stream), savefig: 0.72 s on the
# drawing thread; 0.60 s with 256 KiB chunks, 0.58 s with 1 MiB, 0.61 s with
# 2 MiB (more of the compression is left after the drawing).
PDF_CHUNK_BYTES = 1024 * 1024
# Chunks queued for the worker at most (2 to 16 give the same time).
PDF_MAX_QUEUED_CHUNKS = 2

# One patch of backend_pdf.Stream at a time (threads that save PDFs wait).
_patch_lock = threading.RLock()


class _ThreadedStream:
    """
    A backend_pdf.Stream whose write() calls run in order on a worker thread.

    PdfFile uses only write() and end() of its current stream. The worker
    starts at the first full chunk, so a small stream never starts a thread.
    end() waits for the worker and stops it, writes the rest, then ends the
    stream. The first error of the worker is raised again in write() or end();
    the worker writes no chunk after it and the rest of the input is dropped,
    so a second end() (PdfFile.close after the error) ends the stream as
    matplotlib would after a failed write. Stream.end writes the stream length
    object through PdfFile.write while this is still the current stream: from
    end() on, write() goes straight to the matplotlib stream.
    """

    def __init__(self, stream: Any) -> None:
        self._stream = stream
        self._pending: list[bytes] = []
        self._pending_bytes = 0
        self._worker: ThreadPoolExecutor | None = None
        self._queued: deque[Future[None]] = deque()
        self._failed = False  # set and read on the worker thread only
        self._ending = False

    def write(self, data: bytes) -> None:
        """Add data to the stream (written by the worker in chunks of PDF_CHUNK_BYTES)."""
        if self._ending:
            self._stream.write(data)
            return
        self._pending.append(data)
        self._pending_bytes += len(data)
        if self._pending_bytes < PDF_CHUNK_BYTES:
            return
        chunk = self._take_pending()
        if self._worker is None:
            self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="maptoposter-pdf")
        self._queued.append(self._worker.submit(self._write_chunk, chunk))
        if len(self._queued) > PDF_MAX_QUEUED_CHUNKS:
            self._wait(len(self._queued) - PDF_MAX_QUEUED_CHUNKS)

    def end(self) -> None:
        """Write the rest of the stream after the queued chunks, then end it (Stream.end)."""
        self._wait(len(self._queued))
        self._stop()
        self._ending = True
        if self._pending:
            self._stream.write(self._take_pending())
        self._stream.end()

    def _write_chunk(self, chunk: bytes) -> None:
        """Worker task: Stream.write of one chunk; nothing after a failed chunk."""
        if self._failed:
            return
        try:
            self._stream.write(chunk)
        except BaseException:
            self._failed = True
            raise

    def _take_pending(self) -> bytes:
        chunk = b"".join(self._pending)
        self._pending.clear()
        self._pending_bytes = 0
        return chunk

    def _wait(self, count: int) -> None:
        """Wait for the first count queued chunks; on an error, stop the worker, drop the input and raise it."""
        try:
            for _ in range(count):
                self._queued.popleft().result()
        except BaseException:
            self._stop()
            self._take_pending()
            raise

    def _stop(self) -> None:
        """Cancel the queued chunks and join the worker thread (it ends after its current chunk)."""
        self._queued.clear()
        if self._worker is not None:
            self._worker.shutdown(wait=True, cancel_futures=True)
            self._worker = None


def unavailable_reason() -> str | None:
    """Why the PDF streams cannot compress on a worker thread, or None if they can."""
    installed = tuple(matplotlib.__version_info__[:2])
    if installed != VERIFIED_MATPLOTLIB:
        verified = ".".join(map(str, VERIFIED_MATPLOTLIB))
        return f"matplotlib {matplotlib.__version__} is installed; verified only against matplotlib {verified}.x"
    stream = getattr(backend_pdf, "Stream", None)
    if not (isinstance(stream, type) and callable(getattr(stream, "write", None)) and callable(getattr(stream, "end", None))):
        return "backend_pdf.Stream with write() and end() is missing"
    begin_stream = getattr(getattr(backend_pdf, "PdfFile", None), "beginStream", None)
    if "Stream" not in getattr(getattr(begin_stream, "__code__", None), "co_names", ()):
        return "backend_pdf.PdfFile.beginStream does not make a backend_pdf.Stream"
    return None


@contextmanager
def threaded_pdf_streams() -> Generator[None]:
    """
    PDF streams of matplotlib compress on a worker thread while the block runs.

    Replaces backend_pdf.Stream and puts it back on exit, also on an error.
    If the installed matplotlib is not the verified one (unavailable_reason),
    the block runs with matplotlib's own streams, as before.
    """
    reason = unavailable_reason()
    if reason is not None:
        logger.debug("PDF compression on the drawing thread: %s", reason)
        yield
        return
    with _patch_lock:
        stock_stream: Callable[..., Any] = backend_pdf.Stream

        def threaded_stream(*args: Any, **kwargs: Any) -> _ThreadedStream:
            return _ThreadedStream(stock_stream(*args, **kwargs))

        # setattr: the type checkers type the attribute as the Stream class.
        setattr(backend_pdf, "Stream", threaded_stream)  # noqa: B010 - patches a matplotlib class with a function
        try:
            yield
        finally:
            setattr(backend_pdf, "Stream", stock_stream)  # noqa: B010 - restores the matplotlib class
