"""PDF stream compression on a worker thread (render/pdf.py).

The threaded save must give the bytes of matplotlib's own save, raise the
errors of the worker and of the drawing as before, join its thread, and put
backend_pdf.Stream back. The posters are rendered from the committed Venice
fixture (as test_golden), with the network disabled.
"""

import random
import socket
import threading
import zlib
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib
import networkx as nx
import osmnx as ox
import pytest
from matplotlib.artist import Artist
from matplotlib.backends import backend_pdf
from matplotlib.figure import Figure

from maptoposter import config, prepare
from maptoposter import layers as layers_lib
from maptoposter import themes as theme_lib
from maptoposter.fetch import osm
from maptoposter.options import RenderOptions
from maptoposter.prepare import PreparedData
from maptoposter.render import pdf, poster

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_DIR = REPO_ROOT / "test" / "fixtures" / "venice"
POINT = (45.4371908, 12.3345898)
DIST = 666.6666666666666
STOCK_STREAM = backend_pdf.Stream
SHIPPED_SERIES = pdf.VERIFIED_MATPLOTLIB
INSTALLED_SERIES = tuple(matplotlib.__version_info__[:2])


def _no_network(*_a: object, **_k: object) -> list[tuple[Any, ...]]:
    raise socket.gaierror("network disabled in test_pdf")


@pytest.fixture(scope="module")
def venice(tmp_path_factory: pytest.TempPathFactory) -> PreparedData:
    """Prepared data of the Venice fixture."""
    graph: nx.MultiDiGraph = ox.load_graphml(FIXTURE_DIR / "graph.graphml.gz")
    features = {p.stem: gpd.read_file(p) for p in sorted(FIXTURE_DIR.glob("*.gpkg"))}

    def fake_streets(point: tuple[float, float], dist: float) -> nx.MultiDiGraph:
        return graph

    def fake_features(point: tuple[float, float], dist: float, tags: dict[str, Any], name: str) -> gpd.GeoDataFrame:
        return features.get(name, gpd.GeoDataFrame(geometry=[], crs="EPSG:4326"))

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(socket, "getaddrinfo", _no_network)
        patch.setattr(config, "CACHE_DIR", tmp_path_factory.mktemp("cache"))
        patch.setattr(osm, "fetch_streets", fake_streets)
        patch.setattr(osm, "fetch_features", fake_features)
        return prepare.prepare_render_data(POINT, DIST, layers_lib.load_layers_config())


@pytest.fixture(autouse=True)
def _threaded_on_installed_matplotlib(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Run the threaded path on the installed matplotlib, with a fixed PDF creation date.

    test_installed_matplotlib_is_the_verified_series is the test that fails on a
    new matplotlib series (widen VERIFIED_MATPLOTLIB once these tests pass there).
    """
    monkeypatch.setattr(pdf, "VERIFIED_MATPLOTLIB", INSTALLED_SERIES)
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "0")
    yield
    assert backend_pdf.Stream is STOCK_STREAM
    assert not _pdf_threads()


def _pdf_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name.startswith("maptoposter-pdf")]


def _render(prepared: PreparedData, out: Path, **options: Any) -> bytes:
    poster.render_poster(prepared, theme_lib.load_theme("noir"), str(out), RenderOptions(
        POINT, DIST, "pdf", layers_lib.load_layers_config(), width=4.0, height=16 / 3, city="Venice", country="Italy", **options
    ))
    return out.read_bytes()


def _render_stock(monkeypatch: pytest.MonkeyPatch, prepared: PreparedData, out: Path, **options: Any) -> bytes:
    """The poster saved with matplotlib's own streams (the version gate closed)."""
    with monkeypatch.context() as patch:
        patch.setattr(pdf, "VERIFIED_MATPLOTLIB", (0, 0))
        return _render(prepared, out, **options)


class _WorkerWrites:
    """Counts the Stream.write calls that run on the worker thread."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.count = 0
        stock_write: Callable[[Any, bytes], None] = STOCK_STREAM.write

        def write(stream: Any, data: bytes) -> None:
            if threading.current_thread() is not threading.main_thread():
                self.count += 1
            stock_write(stream, data)

        monkeypatch.setattr(STOCK_STREAM, "write", write)


OPTIONS: dict[str, dict[str, Any]] = {
    "default": {},
    "separate-keep": {"road_render": "separate", "road_twins": "keep"},
    "no-text": {"no_text": True},
}


@pytest.mark.parametrize("chunk", [512, 4096, pdf.PDF_CHUNK_BYTES])
@pytest.mark.parametrize("name", OPTIONS)
def test_threaded_pdf_has_the_bytes_of_matplotlib(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, venice: PreparedData, name: str, chunk: int
) -> None:
    """Same PDF bytes for chunks of every size; small chunks run on the worker and fill the queue."""
    stock = _render_stock(monkeypatch, venice, tmp_path / "stock.pdf", **OPTIONS[name])
    monkeypatch.setattr(pdf, "PDF_CHUNK_BYTES", chunk)
    monkeypatch.setattr(pdf, "PDF_MAX_QUEUED_CHUNKS", 1)
    worker = _WorkerWrites(monkeypatch)
    assert _render(venice, tmp_path / "threaded.pdf", **OPTIONS[name]) == stock
    assert b"CreationDate (D:19700101" in stock
    if chunk < 10_000:
        assert worker.count > 10  # many chunks went through the worker


def _compress_calls(monkeypatch: pytest.MonkeyPatch) -> list[list[bytes]]:
    """From now on, the input of each compress() call of each compressed Stream, in order, one list per stream."""
    streams: list[list[bytes]] = []
    stock_init: Callable[..., None] = STOCK_STREAM.__init__

    class _Recorder:
        def __init__(self, compressobj: Any, calls: list[bytes]) -> None:
            self._compressobj = compressobj
            self._calls = calls

        def compress(self, data: bytes) -> bytes:
            self._calls.append(bytes(data))
            result: bytes = self._compressobj.compress(data)
            return result

        def flush(self, *args: Any) -> bytes:
            result: bytes = self._compressobj.flush(*args)
            return result

    def init(stream: Any, *args: Any, **kwargs: Any) -> None:
        stock_init(stream, *args, **kwargs)
        if stream.compressobj is not None:
            streams.append([])
            stream.compressobj = _Recorder(stream.compressobj, streams[-1])

    monkeypatch.setattr(STOCK_STREAM, "__init__", init)
    return streams


@pytest.mark.parametrize("name", OPTIONS)
def test_threaded_pdf_makes_the_compress_calls_of_matplotlib(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, venice: PreparedData, name: str
) -> None:
    """
    Each compressor gets the same compress() calls (same input bytes, same splits, same order) as with matplotlib's own streams.

    The splits matter: with zlib-ng (the zlib of the Windows Python builds),
    deflate output depends on how the input is split into compress() calls.
    """
    with monkeypatch.context() as patch:
        stock_calls = _compress_calls(patch)
        _render_stock(monkeypatch, venice, tmp_path / "stock.pdf", **OPTIONS[name])
    with monkeypatch.context() as patch:
        threaded_calls = _compress_calls(patch)
        patch.setattr(pdf, "PDF_CHUNK_BYTES", 4096)
        worker = _WorkerWrites(patch)
        _render(venice, tmp_path / "threaded.pdf", **OPTIONS[name])
    assert worker.count > 10, "the worker made the compress() calls"
    assert len(stock_calls) > 5
    assert max(sum(map(len, calls)) for calls in stock_calls) > 100_000
    assert threaded_calls == stock_calls


class _FailingArtist(Artist):
    def draw(self, renderer: Any) -> None:
        raise RuntimeError("drawing failed")


def _many_paths_figure(fail: bool) -> Figure:
    """A figure of many paths (several chunks); fail: its drawing raises after them."""
    fig = Figure(figsize=(2, 2))
    ax = fig.add_subplot()
    rng = random.Random(1)
    for _ in range(2000):
        ax.plot([rng.random() for _ in range(5)], [rng.random() for _ in range(5)])
    if fail:
        ax.add_artist(_FailingArtist()).set_zorder(10)
    return fig


def test_drawing_error_is_raised_and_leaves_the_stock_partial_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A drawing error propagates as before; the file holds what matplotlib's own save leaves; no thread is left."""
    monkeypatch.setattr(pdf, "PDF_CHUNK_BYTES", 4096)
    with monkeypatch.context() as patch:
        patch.setattr(pdf, "VERIFIED_MATPLOTLIB", (0, 0))
        with pytest.raises(RuntimeError, match="drawing failed"), pdf.threaded_pdf_streams():
            _many_paths_figure(fail=True).savefig(tmp_path / "stock.pdf", format="pdf")
    worker = _WorkerWrites(monkeypatch)
    with pytest.raises(RuntimeError, match="drawing failed"), pdf.threaded_pdf_streams():
        _many_paths_figure(fail=True).savefig(tmp_path / "threaded.pdf", format="pdf")
    assert worker.count > 0
    assert backend_pdf.Stream is STOCK_STREAM
    assert not _pdf_threads()
    assert (tmp_path / "threaded.pdf").read_bytes() == (tmp_path / "stock.pdf").read_bytes()


def test_worker_error_is_raised_and_the_worker_stops(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A compress error on the worker is raised in the save, the worker is joined and Stream is put back."""
    monkeypatch.setattr(pdf, "PDF_CHUNK_BYTES", 4096)
    stock_write: Callable[[Any, bytes], None] = STOCK_STREAM.write
    calls = {"worker": 0}

    def write(stream: Any, data: bytes) -> None:
        if threading.current_thread() is not threading.main_thread():
            calls["worker"] += 1
            if calls["worker"] == 3:
                raise zlib.error("Error -2 while compressing data")
        stock_write(stream, data)

    monkeypatch.setattr(STOCK_STREAM, "write", write)
    with pytest.raises(zlib.error, match="while compressing"), pdf.threaded_pdf_streams():
        _many_paths_figure(fail=False).savefig(tmp_path / "threaded.pdf", format="pdf")
    assert calls["worker"] == 3  # the worker wrote no chunk after the error
    assert backend_pdf.Stream is STOCK_STREAM
    assert not _pdf_threads()


def test_worker_error_at_the_end_of_a_stream_is_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    """The last chunk fails while end() waits for it: end() raises and the worker is joined."""
    raised = threading.Event()

    class FakeStream:
        def __init__(self) -> None:
            self.written: list[bytes] = []
            self.ended = False

        def write(self, data: bytes) -> None:
            if threading.current_thread() is not threading.main_thread():
                raised.set()
                raise zlib.error("Error -2 while compressing data")
            self.written.append(data)

        def end(self) -> None:
            self.ended = True
            stream.write(b"length")  # Stream.end writes the length object through PdfFile.write

    monkeypatch.setattr(pdf, "PDF_CHUNK_BYTES", 4)
    fake = FakeStream()
    stream = pdf._ThreadedStream(fake)
    stream.write(b"abcd")
    stream.write(b"ef")  # not written: the stream failed
    with pytest.raises(zlib.error):
        stream.end()
    assert raised.is_set()
    assert not fake.ended
    assert not _pdf_threads()
    stream.end()  # PdfFile.close ends the stream again: it then ends like matplotlib's
    assert fake.ended
    assert fake.written == [b"length"]


def test_small_stream_starts_no_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    """Writes below one chunk are written on the calling thread at end(), in order, one Stream.write each."""
    order: list[tuple[str, bytes]] = []

    class FakeStream:
        def write(self, data: bytes) -> None:
            order.append(("write", data))

        def end(self) -> None:
            order.append(("end", b""))
            stream.write(b"length")  # Stream.end writes the length object through PdfFile.write

    stream = pdf._ThreadedStream(FakeStream())
    stream.write(b"a")
    stream.write(b"b")
    assert order == []
    assert stream._worker is None
    stream.end()
    assert order == [("write", b"a"), ("write", b"b"), ("end", b""), ("write", b"length")]


def test_stream_is_restored_after_the_block(tmp_path: Path) -> None:
    with pdf.threaded_pdf_streams():
        assert backend_pdf.Stream is not STOCK_STREAM
        Figure().savefig(tmp_path / "a.pdf", format="pdf")
    assert backend_pdf.Stream is STOCK_STREAM
    with pytest.raises(KeyError), pdf.threaded_pdf_streams():
        raise KeyError("x")
    assert backend_pdf.Stream is STOCK_STREAM


@pytest.mark.parametrize(
    ("patch", "reason"),
    [
        (lambda p: p.setattr(pdf, "VERIFIED_MATPLOTLIB", (3, 0)), "verified only against matplotlib 3.0.x"),
        (lambda p: p.delattr(backend_pdf, "Stream"), "backend_pdf.Stream with write() and end() is missing"),
        (lambda p: p.delattr(STOCK_STREAM, "end"), "backend_pdf.Stream with write() and end() is missing"),
        (lambda p: p.setattr(backend_pdf.PdfFile, "beginStream", lambda self, *a: None), "does not make a backend_pdf.Stream"),
    ],
    ids=["version", "no-stream", "no-end", "begin-stream"],
)
def test_unsupported_matplotlib_uses_its_own_streams(
    monkeypatch: pytest.MonkeyPatch, patch: Callable[[pytest.MonkeyPatch], None], reason: str
) -> None:
    """Without the verified series or the internals, the block leaves backend_pdf as it is."""
    with monkeypatch.context() as p:
        patch(p)
        assert reason in (pdf.unavailable_reason() or "")
        before = getattr(backend_pdf, "Stream", None)
        with pdf.threaded_pdf_streams():
            assert getattr(backend_pdf, "Stream", None) is before
    assert pdf.unavailable_reason() is None


def test_unsupported_matplotlib_gives_the_same_pdf(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, venice: PreparedData) -> None:
    """The fallback save is matplotlib's own: no worker thread, the same bytes."""
    worker = _WorkerWrites(monkeypatch)
    monkeypatch.setattr(pdf, "PDF_CHUNK_BYTES", 512)
    stock = _render_stock(monkeypatch, venice, tmp_path / "stock.pdf")
    assert worker.count == 0
    assert _render(venice, tmp_path / "threaded.pdf") == stock
    assert worker.count > 0


def test_installed_matplotlib_is_the_verified_series() -> None:
    """Fails on a new matplotlib series: run this file there, then widen VERIFIED_MATPLOTLIB."""
    assert INSTALLED_SERIES == SHIPPED_SERIES
