"""Offline tests for overpass_fallback: endpoint order, regions, token handling, limits, breaker, threads.

requests.post, osmnx's /status check and its DNS pinning are replaced by fakes;
the conftest blocks sockets as a safety net.
"""

import hashlib
import importlib.metadata
import json
import logging
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import osmnx as ox
import pytest
import requests
from osmnx import _http, _overpass
from osmnx._errors import InsufficientResponseError
from requests.structures import CaseInsensitiveDict

from maptoposter import layers as layers_lib
from maptoposter.fetch import overpass as of
from maptoposter.fetch import street_network

TOKEN = "tok-SECRET-1234567890"
PRIMARY = "https://overpass-api.de/api/interpreter"
DRESEL_EU = "https://ovp.dresel.systems/api/interpreter"
COFFEE = "https://overpass.private.coffee/api/interpreter"
CH = "https://api.overpass.ch/v1/interpreter"

# A small square in Berlin (lat lon pairs, as osmnx writes them).
BERLIN = "52.500000 13.300000 52.500000 13.500000 52.600000 13.500000 52.600000 13.300000 52.500000 13.300000"
# Honolulu: inside no dresel region.
HONOLULU = "21.250000 -157.900000 21.250000 -157.800000 21.350000 -157.800000 21.350000 -157.900000 21.250000 -157.900000"

EMPTY_RESULT: dict[str, object] = {"version": 0.6, "generator": "Overpass API", "elements": []}
NODE_RESULT: dict[str, object] = {"version": 0.6, "elements": [{"type": "node", "id": 1, "lat": 52.5, "lon": 13.4}]}


def _query(coords: str = BERLIN, value: str = "park") -> str:
    return _overpass._create_overpass_features_query(coords, {"leisure": value})


def _data(coords: str = BERLIN, value: str = "park") -> OrderedDict[str, str]:
    return OrderedDict(data=_query(coords, value))


def _response(status: int, body: object, headers: dict[str, str] | None = None, url: str = PRIMARY) -> requests.Response:
    r = requests.Response()
    r.status_code = status
    r._content = body if isinstance(body, bytes) else json.dumps(body).encode()
    r.headers = CaseInsensitiveDict(headers or {})
    r.url = url
    r.reason = "fake"
    return r


type Reply = requests.Response | BaseException
type Script = Callable[[str, str], Reply]


@dataclass
class _Call:
    url: str
    query: str
    headers: dict[str, str]
    kwargs: dict[str, object]


@dataclass
class FakePost:
    """requests.post stand-in: script(url, query) gives the reply; every call is recorded."""

    script: Script
    calls: list[_Call] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def __call__(self, url: str, data: dict[str, str], headers: dict[str, str], **kwargs: object) -> requests.Response:
        with self.lock:
            self.calls.append(_Call(url, data["data"], dict(headers), kwargs))
        reply = self.script(url, data["data"])
        if isinstance(reply, BaseException):
            raise reply
        reply.url = url
        return reply

    def urls(self) -> list[str]:
        return [c.url for c in self.calls]


class FakeClock:
    """monotonic/sleep pair: sleeping advances the clock instantly."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


WALL = datetime(2026, 11, 28, 12, 0, 0, tzinfo=UTC)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def runtime(clock: FakeClock) -> of.Runtime:
    return of.Runtime(monotonic=clock.monotonic, sleep=clock.sleep, wall=lambda: WALL)


def _status_page(line: str) -> str:
    """An Overpass /status page; osmnx reads its 5th line."""
    return f"Connected as: 1\nCurrent time: 2026-11-28T12:00:00Z\nAnnounced endpoint: none\nRate limit: 2\n{line}\n"


@dataclass
class FakeGet:
    """requests.get stand-in for /status checks: script(url) gives the reply; calls are recorded."""

    script: Callable[[str], str | BaseException]
    calls: list[tuple[str, object]] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def __call__(self, url: str, headers: dict[str, str], timeout: object, **_kwargs: object) -> requests.Response:
        with self.lock:
            self.calls.append((url, timeout))
        reply = self.script(url)
        if isinstance(reply, BaseException):
            raise reply
        return _response(200, reply.encode(), url=url)


def _install_status(monkeypatch: pytest.MonkeyPatch, script: Callable[[str], str | BaseException]) -> FakeGet:
    fake = FakeGet(script)
    monkeypatch.setattr(requests, "get", fake)
    return fake


@pytest.fixture(autouse=True)
def _osmnx_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Free /status slots and no DNS lookup; no token from the developer's shell."""
    _install_status(monkeypatch, lambda _url: _status_page("2 slots available now."))
    monkeypatch.setattr(_http, "_config_dns", lambda _url: None)
    monkeypatch.delenv(of.TOKEN_ENV, raising=False)
    of.set_primary_url(None)


def _install_post(monkeypatch: pytest.MonkeyPatch, script: Script) -> FakePost:
    fake = FakePost(script)
    monkeypatch.setattr(requests, "post", fake)
    return fake


def _config(token: str | None = TOKEN) -> of.FallbackConfig:
    return of.FallbackConfig(primary_url="https://overpass-api.de/api", token=token, token_source="environment" if token else None)


@pytest.fixture
def fallback(runtime: of.Runtime) -> Iterator[of.OverpassFallback]:
    with of.installed(_config(), runtime) as fb:
        assert fb is not None
        yield fb


def _cache_key(data: OrderedDict[str, str], base: str = PRIMARY) -> str:
    return str(requests.Request("GET", base, params=data).prepare().url)


# --- Parity with osmnx ---


def test_primary_post_matches_osmnx_and_is_cached_under_its_key(monkeypatch: pytest.MonkeyPatch, runtime: of.Runtime) -> None:
    fake = _install_post(monkeypatch, lambda _u, _q: _response(200, NODE_RESULT))
    data = _data()
    monkeypatch.setattr(ox.settings, "use_cache", False)
    expected = _overpass._overpass_request(data)  # osmnx's own function
    monkeypatch.setattr(ox.settings, "use_cache", True)
    with of.installed(_config(token=None), runtime):
        got = _overpass._overpass_request(data)

    assert got == expected == NODE_RESULT
    osmnx_call, our_call = fake.calls
    assert (our_call.url, our_call.query, our_call.headers, our_call.kwargs) == (
        osmnx_call.url,
        osmnx_call.query,
        osmnx_call.headers,
        osmnx_call.kwargs,
    )
    assert _http._retrieve_from_cache(_cache_key(data)) == NODE_RESULT


def test_installed_restores_osmnx_and_the_primary_url(monkeypatch: pytest.MonkeyPatch) -> None:
    original = _overpass._overpass_request
    old_url = ox.settings.overpass_url
    of.set_primary_url("https://example.test/api")
    try:
        with of.installed() as fb:
            assert fb is not None
            assert ox.settings.overpass_url == "https://example.test/api"
            assert fb.config.primary_url == "https://example.test/api"
            assert _overpass._overpass_request == fb.request
    finally:
        of.set_primary_url(None)
    assert _overpass._overpass_request is original
    assert ox.settings.overpass_url == old_url


@pytest.mark.real_version_gate
@pytest.mark.parametrize(("installed", "usable"), [("2.2.0", True), ("2.2.7", True), ("2.3.0", False), ("3.0", False), ("dev", False)])
def test_fallback_gate_accepts_the_verified_osmnx_series(monkeypatch: pytest.MonkeyPatch, installed: str, usable: bool) -> None:
    real_version = importlib.metadata.version
    monkeypatch.setattr(importlib.metadata, "version", lambda name: installed if name == "osmnx" else real_version(name))
    reason = of.unavailable_reason()
    assert (reason is None) == usable, reason
    if not usable:
        assert reason == f"osmnx {installed} is installed; the fallback is verified only against osmnx 2.2.x"


def test_unverified_osmnx_leaves_osmnx_alone(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setattr(importlib.metadata, "version", lambda _name: "9.9.9")
    original = _overpass._overpass_request
    with caplog.at_level(logging.WARNING, logger=of.logger.name), of.installed() as fb:
        assert fb is None
        assert _overpass._overpass_request is original
    assert "Overpass fallback unavailable (osmnx 9.9.9 is installed" in caplog.text


# --- Order and regions ---


def test_fallback_order_and_one_warning_per_fallback(
    monkeypatch: pytest.MonkeyPatch, fallback: of.OverpassFallback, caplog: pytest.LogCaptureFixture
) -> None:
    def script(url: str, _q: str) -> Reply:
        replies: dict[str, Reply] = {
            PRIMARY: requests.ConnectionError("refused"),
            DRESEL_EU: _response(503, b"<html>busy</html>"),
            COFFEE: _response(200, b"<p><strong>Error</strong>: runtime error: open64: 0 Success /osm3s_v0.7 duplicate_query</p>"),
            CH: _response(200, NODE_RESULT),
        }
        return replies[url]

    fake = _install_post(monkeypatch, script)
    data = _data()
    with caplog.at_level(logging.DEBUG, logger=of.logger.name):
        assert _overpass._overpass_request(data) == NODE_RESULT
    assert fake.urls() == [PRIMARY, DRESEL_EU, COFFEE, CH]
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings == [
        "⚠ Overpass overpass-api.de/api failed (ConnectionError); trying ovp.dresel.systems/api",
        "⚠ Overpass ovp.dresel.systems/api failed (HTTP 503); trying overpass.private.coffee/api",
        "⚠ Overpass overpass.private.coffee/api failed (runtime error: open64: 0 Success /osm3s_v0.7 duplicate_query); trying api.overpass.ch/v1",
    ]
    assert "Overpass api.overpass.ch/v1: attempt 1, HTTP 200" in caplog.text
    # The fallback's data is cached under the primary's (osmnx's) key.
    assert _http._retrieve_from_cache(_cache_key(data)) == NODE_RESULT
    assert len(fake.calls) == 4
    assert _overpass._overpass_request(data) == NODE_RESULT
    assert len(fake.calls) == 4, "second request served from the cache"


def test_fallback_headers_identify_the_app_and_only_overpass_ch_gets_the_token(
    monkeypatch: pytest.MonkeyPatch, fallback: of.OverpassFallback
) -> None:
    fake = _install_post(monkeypatch, lambda url, _q: _response(200, NODE_RESULT) if url == CH else _response(503, b""))
    _overpass._overpass_request(_data())
    by_url = {c.url: c.headers for c in fake.calls}
    assert by_url[PRIMARY]["User-Agent"] == ox.settings.http_user_agent
    for url in (DRESEL_EU, COFFEE, CH):
        assert by_url[url]["User-Agent"].startswith(of.USER_AGENT_PREFIX)
    assert by_url[CH][of.OVERPASS_CH_KEY_HEADER] == TOKEN
    assert all(of.OVERPASS_CH_KEY_HEADER not in h for u, h in by_url.items() if u != CH)
    assert all(TOKEN not in c.url for c in fake.calls)


def test_no_token_and_no_region_leave_primary_and_private_coffee() -> None:
    chain = _config(token=None).endpoints(of.query_bbox(_query(HONOLULU)))
    assert [e.interpreter_url for e in chain] == [PRIMARY, COFFEE]
    chain = _config().endpoints(None)
    assert [e.interpreter_url for e in chain] == [PRIMARY, COFFEE, CH]


def test_primary_override_equal_to_a_mirror_is_not_tried_twice() -> None:
    config = of.FallbackConfig(primary_url="https://overpass.private.coffee/api")
    assert [e.interpreter_url for e in config.endpoints(None)] == [COFFEE]


def _square(lat: float, lon: float, half: float = 0.1) -> of.Bbox:
    return (lat - half, lat + half, of._normalize_lon(lon - half), of._normalize_lon(lon + half))


@pytest.mark.parametrize(
    ("lat", "lon", "region"),
    [
        (52.52, 13.40, "Europe"),  # Berlin
        (38.72, -9.14, "Europe"),  # Lisbon
        (35.90, 14.51, "Europe"),  # Valletta
        (37.98, 23.73, "Europe"),  # Athens
        (35.17, 33.36, "Europe"),  # Nicosia: Cyprus is in the Europe extract
        (40.71, -74.01, "North America"),  # New York
        (19.43, -99.13, "North America"),  # Mexico City
        (25.76, -80.19, "North America"),  # Miami
        (61.22, -149.90, "North America"),  # Anchorage
        (14.63, -90.51, "Central America"),  # Guatemala City
        (8.98, -79.52, "Central America"),  # Panama City
        (23.11, -82.37, "Central America"),  # Havana
        (4.71, -74.07, "South America"),  # Bogota
        (-23.55, -46.63, "South America"),  # Sao Paulo
        (-54.80, -68.30, "South America"),  # Ushuaia
        (35.68, 139.69, "Asia"),  # Tokyo
        (43.06, 141.35, "Asia"),  # Sapporo
        (1.35, 103.82, "Asia"),  # Singapore
        (32.08, 34.78, "Asia"),  # Tel Aviv
        (25.20, 55.27, "Asia"),  # Dubai
        (-1.29, 36.82, "Africa"),  # Nairobi
        (36.81, 10.18, "Africa"),  # Tunis
        (30.04, 31.24, "Africa"),  # Cairo
        (-33.87, 151.21, "Oceania"),  # Sydney
        (-36.85, 174.76, "Oceania"),  # Auckland
        (-18.14, 178.44, "Oceania"),  # Suva
        (-43.95, -176.55, "Oceania"),  # Chatham Islands (west of 180)
    ],
)
def test_dresel_region_of_cities(lat: float, lon: float, region: str) -> None:
    found = of.dresel_region(_square(lat, lon))
    assert found is not None and found.name == region


@pytest.mark.parametrize(
    ("lat", "lon"),
    [
        (55.76, 37.62),  # Moscow: Russia is no Geofabrik continent here
        (54.71, 20.51),  # Kaliningrad: excluded enclave
        (43.12, 131.89),  # Vladivostok
        (21.31, -157.86),  # Honolulu
        (44.65, -63.57),  # Halifax: east of the North America box
        (35.77, -5.80),  # Tangier: Morocco next to Spain
        (-27.11, -109.35),  # Easter Island (Chile, Pacific)
        (4.92, -52.33),  # Cayenne: French Guiana
        (64.15, -21.94),  # Reykjavik
        (0.0, -30.0),  # open Atlantic
    ],
)
def test_no_dresel_region_where_the_extract_is_unclear(lat: float, lon: float) -> None:
    assert of.dresel_region(_square(lat, lon)) is None


@pytest.mark.parametrize("dist", [6000.0, 15000.0])
@pytest.mark.parametrize(
    ("lat", "lon"),
    [
        (41.01, 28.98),  # Istanbul, European side
        (40.99, 29.03),  # Istanbul, Asian side (Kadikoy)
        (39.93, 32.86),  # Ankara
        (38.42, 27.14),  # Izmir
        (36.90, 30.70),  # Antalya
        (41.00, 39.72),  # Trabzon
        (38.50, 43.38),  # Van
        (40.60, 43.09),  # Kars
    ],
)
def test_turkey_gets_the_europe_region(lat: float, lon: float, dist: float) -> None:
    found = of.dresel_region(of.bbox_around((lat, lon), dist))
    assert found is not None and found.name == "Europe"


@pytest.mark.parametrize(
    ("lat", "lon"),
    [
        (36.72, 37.12),  # Kilis, on the Syria border
        (37.07, 41.22),  # Nusaybin, on the Syria border
        (36.20, 36.16),  # Antakya, Hatay between Syria and the sea
        (41.72, 44.79),  # Tbilisi
        (40.18, 44.51),  # Yerevan
    ],
)
def test_no_dresel_region_on_turkey_borders_to_asia(lat: float, lon: float) -> None:
    assert of.dresel_region(_square(lat, lon)) is None


def test_area_straddling_a_box_edge_gets_no_region() -> None:
    # Europe's main box ends at 27.0 E; a city box across it is not "clearly inside".
    assert of.dresel_region(_square(50.0, 26.95)) is None
    assert of.dresel_region(_square(50.0, 26.85)) is not None
    # Boundaries count as inside.
    assert of.dresel_region((50.0, 50.1, 26.9, 27.0)) is not None


def test_region_boxes_never_overlap_across_regions() -> None:
    for i, a in enumerate(of.DRESEL_REGIONS):
        for b in of.DRESEL_REGIONS[i + 1 :]:
            for box_a in a.boxes:
                for box_b in b.boxes:
                    assert not of.bbox_overlaps(box_a, box_b), (a.name, box_a, b.name, box_b)


def test_antimeridian_query_bbox_and_region() -> None:
    # Taveuni, Fiji, across 180 degrees (osmnx may write 180.05 as is).
    coords = "-16.900000 179.900000 -16.900000 180.050000 -16.800000 180.050000 -16.800000 179.900000 -16.900000 179.900000"
    bbox = of.query_bbox(_query(coords))
    assert bbox is not None
    south, north, west, east = bbox
    assert (south, north, west) == (-16.9, -16.8, 179.9)
    assert east == pytest.approx(-179.95)
    region = of.dresel_region(bbox)
    assert region is not None and region.name == "Oceania"
    assert of._lon_inside(179.9, -179.95, 156.0, -130.0)
    assert not of._lon_inside(179.9, -179.95, 112.5, 154.0)
    assert not of._lon_inside(-130.5, -129.5, 156.0, -130.0), "crosses the east edge"


def test_query_bbox_reads_network_queries_and_rejects_garbage() -> None:
    network_query = f'[out:json];(way["highway"](poly:{BERLIN!r});>;);out;'
    assert of.query_bbox(network_query) == (52.5, 52.6, 13.3, 13.5)
    assert of.query_bbox("[out:json];node(1);out;") is None
    assert of.query_bbox("(poly:'52.5 13.3 52.6')") is None
    assert of.query_bbox("(poly:'52.5 abc')") is None


def test_dryrun_bbox_contains_the_osmnx_query_polygon() -> None:
    point, dist = (52.52, 13.40), 6000.0
    _, buffered = street_network.query_polygons(point, dist)
    west, south, east, north = buffered.bounds
    assert of.bbox_inside((south, north, west, east), of.bbox_around(point, dist))


# --- Token ---


def test_parse_dotenv_subset() -> None:
    text = "\n".join(  # noqa: FLY002 - one entry per line reads better
        [
            "# comment",
            "",
            "PLAIN=abc",
            "SPACED = def  # trailing comment",
            "export EXPORTED=ghi",
            "DOUBLE=\"with # hash\"  # comment",
            "SINGLE='x y'",
            "HASHED=a#b",
            "NOEQUALS",
            "=novalue",
            "EMPTY=",
            "PLAIN=last",
            "UNCLOSED=\"abc",
        ]
    )
    assert of.parse_dotenv(text) == {
        "PLAIN": "last",
        "SPACED": "def",
        "EXPORTED": "ghi",
        "DOUBLE": "with # hash",
        "SINGLE": "x y",
        "HASHED": "a#b",
        "EMPTY": "",
        "UNCLOSED": '"abc',
    }


def test_token_from_env_wins_over_dotenv(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text(f'{of.TOKEN_ENV}="from-file"\n', encoding="utf-8")
    assert of.load_token({of.TOKEN_ENV: " from-env "}, tmp_path) == ("from-env", "environment")
    assert of.load_token({}, tmp_path) == ("from-file", ".env")
    assert of.load_token({of.TOKEN_ENV: ""}, tmp_path) == ("from-file", ".env")


def test_token_absent(tmp_path: Path) -> None:
    assert of.load_token({}, tmp_path) is None
    (tmp_path / ".env").write_text("OTHER=1\n", encoding="utf-8")
    assert of.load_token({}, tmp_path) is None
    config = of.FallbackConfig.from_environment("https://overpass-api.de/api", environ={}, cwd=tmp_path)
    assert config.token is None
    assert CH not in [e.interpreter_url for e in config.endpoints(None)]


def test_token_never_in_logs_errors_urls_or_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    runtime: of.Runtime,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / ".env").write_text(f"{of.TOKEN_ENV}={TOKEN}\n", encoding="utf-8")
    config = of.FallbackConfig.from_environment("https://overpass-api.de/api", environ={}, cwd=tmp_path)
    assert config.token == TOKEN
    assert TOKEN not in repr(config) and TOKEN not in repr(config.endpoints(None))
    monkeypatch.setattr(ox.settings, "log_console", True)  # osmnx prints its log lines

    def script(url: str, _q: str) -> Reply:
        if url == CH:
            # An error whose text holds the token, as a header-validation error would.
            return requests.ConnectionError(f"bad header value {TOKEN!r} for {url}")
        return _response(503, f"<html>{TOKEN}</html>".encode())

    caplog.set_level(logging.DEBUG)  # every logger, urllib3 and osmnx included
    with of.installed(config, runtime):
        _install_post(monkeypatch, lambda _u, _q: _response(200, NODE_RESULT))
        assert _overpass._overpass_request(_data(value="garden")) == NODE_RESULT  # writes the cache
        fake = _install_post(monkeypatch, script)
        with pytest.raises(of.OverpassUnavailableError) as err:
            _overpass._overpass_request(_data())
    assert config.describe(None).endswith("skipped: ovp.dresel.systems (area unknown until coordinates are known)")
    assert "token from .env" in config.describe(None)

    assert [c.url for c in fake.calls] == [PRIMARY, DRESEL_EU, COFFEE, CH]
    out = capsys.readouterr()
    for text in (caplog.text, out.out, out.err, str(err.value), repr(err.value), config.describe(None)):
        assert TOKEN not in text
    for path in Path(ox.settings.cache_folder).rglob("*"):
        assert TOKEN not in path.name
        assert TOKEN not in path.read_text(encoding="utf-8")
    assert "api.overpass.ch/v1: ConnectionError" in str(err.value)


# --- Failure handling ---


def test_429_with_retry_after_retries_once_on_the_same_endpoint(
    monkeypatch: pytest.MonkeyPatch, fallback: of.OverpassFallback, clock: FakeClock
) -> None:
    replies = iter([_response(429, b"", {"Retry-After": "7"}), _response(200, NODE_RESULT)])
    fake = _install_post(monkeypatch, lambda _u, _q: next(replies))
    assert _overpass._overpass_request(_data()) == NODE_RESULT
    assert fake.urls() == [PRIMARY, PRIMARY]
    assert clock.sleeps == [7.0]


def test_429_without_retry_after_waits_like_osmnx_then_falls_back(
    monkeypatch: pytest.MonkeyPatch, fallback: of.OverpassFallback, clock: FakeClock
) -> None:
    fake = _install_post(monkeypatch, lambda url, _q: _response(429, b"") if url == PRIMARY else _response(200, NODE_RESULT))
    assert _overpass._overpass_request(_data()) == NODE_RESULT
    assert fake.urls() == [PRIMARY, PRIMARY, DRESEL_EU]
    assert clock.sleeps == [of.DEFAULT_RETRY_WAIT_S]
    assert fallback.runtime.cooling_down(fallback.config.primary())


def test_long_retry_after_falls_back_at_once_and_cools_down_that_long(
    monkeypatch: pytest.MonkeyPatch, fallback: of.OverpassFallback, clock: FakeClock
) -> None:
    def script(url: str, _q: str) -> Reply:
        return _response(429, {"error": "quota_exceeded"}, {"Retry-After": "3600"}) if url == PRIMARY else _response(200, NODE_RESULT)

    fake = _install_post(monkeypatch, script)
    _overpass._overpass_request(_data())
    assert fake.urls() == [PRIMARY, DRESEL_EU]
    assert clock.sleeps == []
    clock.now += of.COOLDOWN_S + 1  # past the cooldown, not past Retry-After
    assert fallback.runtime.cooling_down(fallback.config.primary())
    clock.now += 3600
    assert not fallback.runtime.cooling_down(fallback.config.primary())


def test_retry_after_formats() -> None:
    assert of.retry_after_seconds("120", WALL) == 120.0
    assert of.retry_after_seconds(" 1.5 ", WALL) == 1.5
    assert of.retry_after_seconds("Sat, 28 Nov 2026 12:00:30 GMT", WALL) == 30.0
    assert of.retry_after_seconds("Sat, 28 Nov 2026 11:00:00 GMT", WALL) == 0.0
    for bad in (None, "", "soon", "-5", "nan"):
        assert of.retry_after_seconds(bad, WALL) is None


def test_html_error_body_falls_back_without_tripping(monkeypatch: pytest.MonkeyPatch, fallback: of.OverpassFallback) -> None:
    html = b"<html><body><p><strong>Error</strong>: runtime error: Query timed out in \"query\" at line 1 after 26 seconds.</p></body></html>"
    fake = _install_post(monkeypatch, lambda url, _q: _response(200, html) if url == PRIMARY else _response(200, NODE_RESULT))
    assert _overpass._overpass_request(_data()) == NODE_RESULT
    assert fake.urls() == [PRIMARY, DRESEL_EU]
    assert not fallback.runtime.cooling_down(fallback.config.primary()), "a query-specific error is no endpoint failure"
    _overpass._overpass_request(_data(value="garden"))
    assert fake.urls()[2] == PRIMARY


def test_json_remark_falls_back_and_is_returned_only_if_all_fail(monkeypatch: pytest.MonkeyPatch, fallback: of.OverpassFallback) -> None:
    remark = {"elements": [], "remark": "runtime error: Query run out of memory using about 2048 MB of RAM."}
    fake = _install_post(monkeypatch, lambda url, _q: _response(200, remark) if url == PRIMARY else _response(200, NODE_RESULT))
    assert _overpass._overpass_request(_data()) == NODE_RESULT
    assert fake.urls() == [PRIMARY, DRESEL_EU]

    fake = _install_post(monkeypatch, lambda url, _q: _response(200, remark) if url == PRIMARY else _response(503, b""))
    data = _data(value="garden")
    assert _overpass._overpass_request(data) == remark, "osmnx's behaviour: the remark result goes back to the caller"
    assert fake.urls() == [PRIMARY, DRESEL_EU, COFFEE, CH]
    assert _http._retrieve_from_cache(_cache_key(data)) is None, "a remark result is never cached"


def test_json_without_elements_falls_back(monkeypatch: pytest.MonkeyPatch, fallback: of.OverpassFallback) -> None:
    error = {"error": "rate_limited", "message": "slow down"}
    fake = _install_post(monkeypatch, lambda url, _q: _response(200, error) if url == PRIMARY else _response(200, NODE_RESULT))
    assert _overpass._overpass_request(_data()) == NODE_RESULT
    assert fake.urls() == [PRIMARY, DRESEL_EU]


def test_empty_result_is_real_data_and_does_not_fall_back(monkeypatch: pytest.MonkeyPatch, fallback: of.OverpassFallback) -> None:
    fake = _install_post(monkeypatch, lambda _u, _q: _response(200, EMPTY_RESULT))
    with pytest.raises(InsufficientResponseError, match="No matching features"):
        ox.features_from_point((52.52, 13.40), tags={"leisure": "park"}, dist=500)
    assert fake.urls() == [PRIMARY]


def test_all_failures_raise_one_error_naming_each_endpoint(monkeypatch: pytest.MonkeyPatch, fallback: of.OverpassFallback) -> None:
    _install_post(monkeypatch, lambda _u, _q: requests.ReadTimeout("slow"))
    with pytest.raises(of.OverpassUnavailableError) as err:
        _overpass._overpass_request(_data())
    assert str(err.value) == (
        "all Overpass endpoints failed: overpass-api.de/api: ReadTimeout; ovp.dresel.systems/api: ReadTimeout; "
        "overpass.private.coffee/api: ReadTimeout; api.overpass.ch/v1: ReadTimeout"
    )


def test_circuit_breaker_skips_a_failed_endpoint_until_the_cooldown_ends(
    monkeypatch: pytest.MonkeyPatch, fallback: of.OverpassFallback, clock: FakeClock
) -> None:
    primary_up = False

    def script(url: str, _q: str) -> Reply:
        if url == PRIMARY and not primary_up:
            return requests.ConnectionError("reset")
        return _response(200, NODE_RESULT)

    fake = _install_post(monkeypatch, script)
    _overpass._overpass_request(_data(value="a"))
    _overpass._overpass_request(_data(value="b"))
    assert fake.urls() == [PRIMARY, DRESEL_EU, DRESEL_EU]
    primary_up = True
    clock.now += of.COOLDOWN_S
    _overpass._overpass_request(_data(value="c"))
    assert fake.urls()[3:] == [PRIMARY]


def _slot_in(seconds: int) -> str:
    when = (WALL + timedelta(seconds=seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return _status_page(f"Slot available after: {when}, in {seconds} seconds.")


@pytest.mark.parametrize(
    "error",
    [requests.ConnectionError("refused"), requests.ConnectTimeout("connect timeout"), requests.ReadTimeout("read timeout")],
    ids=["refused", "connect-timeout", "read-timeout"],
)
def test_unreachable_status_page_is_a_hard_failure_at_once(
    monkeypatch: pytest.MonkeyPatch, fallback: of.OverpassFallback, clock: FakeClock, error: BaseException
) -> None:
    status = _install_status(monkeypatch, lambda url: error if url.startswith("https://overpass-api.de/") else _status_page("4 slots available now."))
    fake = _install_post(monkeypatch, lambda _u, _q: _response(200, NODE_RESULT))
    assert _overpass._overpass_request(_data()) == NODE_RESULT
    assert fake.urls() == [DRESEL_EU], "no POST to the primary"
    assert clock.sleeps == [], "no 60 s default pause"
    assert fallback.runtime.cooling_down(fallback.config.primary())
    assert status.calls[0] == ("https://overpass-api.de/api/status", (of.STATUS_CONNECT_TIMEOUT_S, ox.settings.requests_timeout))
    _overpass._overpass_request(_data(value="garden"))
    assert [u for u, _t in status.calls].count("https://overpass-api.de/api/status") == 1, "breaker: no second status check"


def test_reachable_status_page_slot_wait_is_kept(monkeypatch: pytest.MonkeyPatch, fallback: of.OverpassFallback, clock: FakeClock) -> None:
    _install_status(monkeypatch, lambda _url: _slot_in(20))
    fake = _install_post(monkeypatch, lambda _u, _q: _response(200, NODE_RESULT))
    _overpass._overpass_request(_data())
    assert fake.urls() == [PRIMARY]
    assert clock.sleeps == [20.0]


def test_primary_waits_for_a_long_slot_like_osmnx_but_a_mirror_does_not(
    monkeypatch: pytest.MonkeyPatch, fallback: of.OverpassFallback, clock: FakeClock
) -> None:
    _install_status(monkeypatch, lambda _url: _slot_in(90))
    fake = _install_post(monkeypatch, lambda url, _q: _response(503, b"") if url == PRIMARY else _response(200, NODE_RESULT))
    assert _overpass._overpass_request(_data()) == NODE_RESULT
    assert fake.urls() == [PRIMARY, COFFEE], "dresel's slot is more than 30 s away"
    assert clock.sleeps == [90.0]


def test_busy_status_page_rechecks_after_5_s(monkeypatch: pytest.MonkeyPatch, fallback: of.OverpassFallback, clock: FakeClock) -> None:
    pages = iter([_status_page("Currently running queries (pid, space limit, time limit, start time):"), _status_page("1 slots available now.")])
    _install_status(monkeypatch, lambda _url: next(pages))
    _install_post(monkeypatch, lambda _u, _q: _response(200, NODE_RESULT))
    _overpass._overpass_request(_data())
    assert clock.sleeps == [5.0]


def test_unparsable_status_page_keeps_osmnx_default_pause() -> None:
    assert of.status_pause_seconds("garbage", WALL) == 60.0
    assert of.status_pause_seconds(_status_page("Something else"), WALL) == 60.0
    assert of.status_pause_seconds(_status_page("3 slots available now."), WALL) == 0.0
    assert of.status_pause_seconds(_slot_in(0), WALL) == 1.0, "osmnx waits at least 1 s for a named slot"
    assert of.status_pause_seconds(_status_page("Currently running queries"), WALL) is None


def test_concurrent_requests_do_not_each_pay_a_tripped_endpoint(monkeypatch: pytest.MonkeyPatch, clock: FakeClock) -> None:
    """Requests queued on a semaphore see the breaker after they get the slot: no status check, no POST."""
    runtime = of.Runtime(monotonic=clock.monotonic, sleep=clock.sleep, wall=lambda: WALL)
    config = _config(token=None)
    _install_status(monkeypatch, lambda url: requests.ConnectionError("refused") if "overpass-api.de" in url else _status_page("2 slots available now."))
    started = threading.Semaphore(0)
    release = threading.Event()

    def script(url: str, _q: str) -> Reply:
        assert url == COFFEE
        started.release()
        release.wait(5)
        return requests.ConnectionError("reset")

    fake = _install_post(monkeypatch, script)
    with of.installed(config, runtime), ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(_overpass._overpass_request, _data(HONOLULU, value=f"v{i}")) for i in range(6)]
        for _ in range(of.COFFEE_MAX_CONCURRENT):
            assert started.acquire(timeout=5)
        time.sleep(0.05)  # the other three now wait on coffee's semaphore
        release.set()
        for f in futures:
            with pytest.raises(of.OverpassUnavailableError):
                f.result()
    assert fake.urls() == [COFFEE] * of.COFFEE_MAX_CONCURRENT


# --- Limits ---


def test_per_minute_limiter_with_a_fake_clock(clock: FakeClock, runtime: of.Runtime) -> None:
    ch = _config().endpoints(None)[-1]
    assert ch.per_minute == 30
    for _ in range(30):
        with runtime.slot(ch):
            clock.now += 0.5
    assert clock.sleeps == []
    with runtime.slot(ch):
        pass
    # 31st request: wait until the first one (at t=1000) leaves the 60 s window.
    assert clock.sleeps == [pytest.approx(60.0 - 15.0)]
    assert clock.now == pytest.approx(1060.0)


def test_concurrency_limit_per_endpoint(runtime: of.Runtime) -> None:
    coffee = _config().endpoints(None)[1]
    assert coffee.max_concurrent == 3
    inside = 0
    peak = 0
    lock = threading.Lock()

    def work() -> None:
        nonlocal inside, peak
        with runtime.slot(coffee):
            with lock:
                inside += 1
                peak = max(peak, inside)
            time.sleep(0.02)
            with lock:
                inside -= 1

    with ThreadPoolExecutor(max_workers=8) as pool:
        for f in [pool.submit(work) for _ in range(16)]:
            f.result()
    assert peak == 3


def test_thread_pool_requests_use_their_own_endpoints_without_touching_settings(
    monkeypatch: pytest.MonkeyPatch, clock: FakeClock
) -> None:
    runtime = of.Runtime(monotonic=clock.monotonic, sleep=clock.sleep, cooldown_s=0.0)  # no breaker: deterministic chains
    settings_url = ox.settings.overpass_url
    in_flight = 0
    peak = 0
    lock = threading.Lock()
    seen_settings: set[str] = set()

    def script(url: str, query: str) -> Reply:
        nonlocal in_flight, peak
        with lock:
            in_flight += 1
            peak = max(peak, in_flight)
            seen_settings.add(ox.settings.overpass_url)
        time.sleep(0.02)
        with lock:
            in_flight -= 1
        if url == PRIMARY and "odd" in query:
            return requests.ConnectionError("refused")
        return _response(200, {"elements": [], "query": query})

    fake = _install_post(monkeypatch, script)
    names = [f"{'odd' if i % 2 else 'even'}{i}" for i in range(12)]
    with of.installed(_config(), runtime), ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda n: _overpass._overpass_request(_data(value=n)), names))

    assert peak > 1, "requests overlapped"
    assert seen_settings == {settings_url}
    assert ox.settings.overpass_url == settings_url
    for name, result in zip(names, results, strict=True):
        assert f"'leisure'='{name}'" in str(result["query"]), "each request got its own answer"
        urls = [c.url for c in fake.calls if f"'leisure'='{name}'" in c.query]
        assert urls == ([PRIMARY, DRESEL_EU] if name.startswith("odd") else [PRIMARY]), name


# --- CLI helpers ---


def test_parse_overpass_url() -> None:
    assert of.parse_overpass_url("https://example.test/api/interpreter") == "https://example.test/api"
    assert of.parse_overpass_url(" https://example.test/api/ ") == "https://example.test/api"
    for bad in ("example.test/api", "ftp://example.test/api", "https://"):
        with pytest.raises(ValueError):
            of.parse_overpass_url(bad)


def test_label_hides_user_info() -> None:
    assert of._label("https://user:pw@example.test:8443/api/") == "example.test:8443/api"


def test_fetch_layers_installs_the_fallback_for_its_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    from maptoposter.fetch import osm

    seen: list[object] = []

    def fake_fetch(*_args: object) -> None:
        seen.append(getattr(_overpass._overpass_request, "__self__", None))

    monkeypatch.setattr(osm, "fetch_streets", fake_fetch)
    monkeypatch.setattr(osm, "fetch_features", fake_fetch)
    original = _overpass._overpass_request
    osm.fetch_layers((52.52, 13.40), 1000.0, layers_lib.DEFAULT_LAYERS_CONFIG)
    assert seen and all(isinstance(fb, of.OverpassFallback) for fb in seen)
    assert len({id(fb) for fb in seen}) == 1, "one runtime (limits, breaker) per run"
    assert _overpass._overpass_request is original


# --- msgspec JSON decode and cache ---

SMALL_JSON = Path(__file__).parent / "fixtures" / "overpass_small.json"
LARGE_JSON_ENV = "MAPTOPOSTER_LARGE_OVERPASS_JSON"
"""Path of a large real Overpass response (not committed); its test is skipped without it."""


def _json_files() -> list[object]:
    value = os.environ.get(LARGE_JSON_ENV, "")
    large = Path(value)
    if not value:
        skip = pytest.mark.skip(reason=f"{LARGE_JSON_ENV} is not set")
    else:
        skip = pytest.mark.skipif(not large.is_file(), reason=f"{LARGE_JSON_ENV}={value} is not a file")
    return [pytest.param(SMALL_JSON, id="small"), pytest.param(large, id="large", marks=skip)]


def _sha256_of_dumps(value: object) -> str:
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


@pytest.mark.parametrize("path", _json_files())
def test_decoded_body_equals_requests_json(path: Path, fallback: of.OverpassFallback) -> None:
    response = _response(200, path.read_bytes())
    expected = response.json()
    got = fallback._result(fallback.config.primary(), response)
    assert not isinstance(got, of._Failure)
    assert got == expected
    assert _sha256_of_dumps(got) == _sha256_of_dumps(expected), "same values, types and key order"


@pytest.mark.parametrize("path", _json_files())
def test_cache_round_trip_with_osmnx(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ox.settings, "use_cache", True)
    monkeypatch.setattr(ox.settings, "cache_folder", str(Path(ox.settings.cache_folder) / "new" / "folder"))
    original = json.loads(path.read_text(encoding="utf-8"))
    ours, theirs = "https://example.test/ours", "https://example.test/theirs"

    of._save_to_cache(ours, original)
    assert _http._check_cache(ours) == _http._resolve_cache_filepath(ours), "the file osmnx reads"
    assert _http._retrieve_from_cache(ours) == original

    _http._save_to_cache(theirs, original, True)
    got = of._retrieve_from_cache(theirs)
    assert got == original
    assert _sha256_of_dumps(got) == _sha256_of_dumps(original)


def test_request_reads_and_writes_the_osmnx_cache(monkeypatch: pytest.MonkeyPatch, fallback: of.OverpassFallback) -> None:
    monkeypatch.setattr(ox.settings, "use_cache", True)
    fake = _install_post(monkeypatch, lambda _u, _q: _response(200, NODE_RESULT))
    data = _data()
    assert _overpass._overpass_request(data) == NODE_RESULT
    assert _http._retrieve_from_cache(_cache_key(data)) == NODE_RESULT
    assert _overpass._overpass_request(data) == NODE_RESULT
    assert fake.urls() == [PRIMARY], "the second request is a cache hit"


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        (b'{"version": 0.6, "elements": [', "a body that is not JSON"),
        (b"", "a body that is not JSON"),
        (b"<html><body>runtime error: open64: 0 Success /osm3s_osm_base Dispatcher_Client::request_read_and_idx::duplicate_query</body></html>",
         "runtime error: open64: 0 Success /osm3s_osm_base Dispatcher_Client::request_read_and_idx::duplicate_query"),
        (b"[1, 2]", "a JSON body that is not an object"),
        # requests' response.json() accepted these two; msgspec does not (new, documented).
        (b'{"elements": [], "name": "\xff"}', "a body that is not JSON"),
        (b'{"elements": [], "x": NaN}', "a body that is not JSON"),
    ],
    ids=["truncated", "empty", "html", "array", "not-utf8", "nan"],
)
def test_bad_bodies_keep_their_failure_reasons(body: bytes, reason: str, fallback: of.OverpassFallback) -> None:
    got = fallback._result(fallback.config.primary(), _response(200, body))
    assert got == of._Failure(reason)
    assert not fallback.runtime.cooling_down(fallback.config.primary())


def _osmnx_and_our_read(url: str) -> tuple[object, object]:
    """(osmnx's result or exception type, ours) for the cache file of url."""
    results: list[object] = []
    for read in (_http._retrieve_from_cache, of._retrieve_from_cache):
        try:
            results.append(read(url))
        except Exception as e:  # noqa: BLE001 - the exception type is the result
            results.append(type(e))
    return results[0], results[1]


@pytest.mark.parametrize(
    "content",
    [b'{"elements": [', b"", b"\xef\xbb\xbf{}", b'{"elements": [], "x": "\xff"}', b'{"elements": [], "x": NaN}', b'{"x": 1e400}'],
    ids=["truncated", "empty", "bom", "not-utf8", "nan", "overflow"],
)
def test_odd_cache_file_behaves_as_osmnx(content: bytes, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ox.settings, "use_cache", True)
    url = "https://example.test/odd"
    path = _http._resolve_cache_filepath(url)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    osmnx_result, ours = _osmnx_and_our_read(url)
    assert repr(ours) == repr(osmnx_result)  # repr: NaN != NaN


def test_corrupt_cache_file_fails_the_request_as_in_osmnx(monkeypatch: pytest.MonkeyPatch, fallback: of.OverpassFallback) -> None:
    monkeypatch.setattr(ox.settings, "use_cache", True)
    fake = _install_post(monkeypatch, lambda _u, _q: _response(200, NODE_RESULT))
    data = _data()
    path = _http._resolve_cache_filepath(_cache_key(data))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'{"elements": [')
    with pytest.raises(json.JSONDecodeError):
        _overpass._overpass_request(data)
    assert fake.urls() == []


def test_no_cache_reads_or_writes_without_use_cache(monkeypatch: pytest.MonkeyPatch, fallback: of.OverpassFallback) -> None:
    monkeypatch.setattr(ox.settings, "use_cache", True)
    data = _data()
    _http._save_to_cache(_cache_key(data), {"elements": [{"type": "node", "id": 7, "lat": 0.0, "lon": 0.0}]}, True)
    before = sorted(Path(ox.settings.cache_folder).rglob("*"))
    monkeypatch.setattr(ox.settings, "use_cache", False)
    fake = _install_post(monkeypatch, lambda _u, _q: _response(200, NODE_RESULT))

    assert of._retrieve_from_cache(_cache_key(data)) is None
    assert _overpass._overpass_request(data) == NODE_RESULT, "the cached file is not read"
    of._save_to_cache("https://example.test/none", NODE_RESULT)
    assert fake.urls() == [PRIMARY]
    assert sorted(Path(ox.settings.cache_folder).rglob("*")) == before
