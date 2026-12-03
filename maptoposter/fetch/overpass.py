"""
Overpass endpoint fallback for osmnx downloads.

overpass-api.de (osmnx's settings.overpass_url) stays the primary endpoint.
When a request to it fails, the same query goes to the next endpoint:

  endpoint                      limit (client side)                status check
  overpass-api.de/api           none extra (/status slots)         yes
  ovp.dresel.systems/api[-xx]   4 parallel per region              yes
  overpass.private.coffee/api   3 parallel                         none
  api.overpass.ch/v1            1 parallel, 30 requests/min        none

  * dresel serves regional data (Geofabrik continent extracts, nightly
    updates). The region is chosen from the query polygon; a query that is not
    inside exactly one region's conservative boxes (DRESEL_REGIONS) skips
    dresel, because a wrong region answers with valid but empty data.
  * overpass.ch needs a token: the OVERPASS_CH_TOKEN environment variable, or
    the same key in a .env file in the working directory. Without a token the
    endpoint is skipped. The token goes only into the X-API-Key header (never
    a URL), so it is not in the osmnx cache key, its log lines, urllib3's log
    lines or requests' exception messages; every message this module writes
    goes through FallbackConfig.redact as well.
  * Postpass (SQL over OSM) is not an Overpass endpoint: its output has no node
    ids, so it cannot feed the street builder. A future feature-layer source
    would get its own fetcher next to FallbackConfig.endpoints; it does not
    belong in this chain.

When to fall back: a connection error (refused, reset, DNS, TLS), a timeout,
HTTP 429/502/504 after one retry (osmnx retries these; the retry waits for
Retry-After, or osmnx's 55 s), any other 5xx or 4xx, and an HTTP 2xx whose
body is not a complete Overpass result: HTML or other non-JSON (such as
"runtime error ... duplicate_query"), JSON with a "remark", or JSON without an
"elements" list (such as overpass.ch's {"error": ...}). A valid result with
no elements is real data (osmnx: "No matching features") and is returned.

Circuit breaker: a transport error, 5xx, 401/403/404 or exhausted 429 makes an
endpoint cool down (COOLDOWN_S, or Retry-After if longer), so later requests
of the same run go straight to the next endpoint. A bad body (remark, HTML
runtime error) only moves that one request on: it is usually query-specific.
If every endpoint fails and one of them answered with a remark, that answer is
returned, as osmnx would (the street builder rejects it; feature layers keep
osmnx's behaviour). Otherwise OverpassUnavailableError is raised.

Status check: the /status page is read as osmnx reads it, and a slot time it
names is waited for (at most MAX_FALLBACK_PAUSE_S on a mirror). An
unreachable status page (refused, reset, DNS, TLS, timeout; connect timeout
STATUS_CONNECT_TIMEOUT_S) is a hard failure at once: no wait, no POST, and the
breaker trips. (osmnx would wait 60 s, then POST anyway.) The breaker is
checked again after a request gets its endpoint slot, so requests queued
behind a failing one do not each pay for it.

Design (thread safety): maptoposter fetches the street network and the
feature layers concurrently (ThreadPoolExecutor). osmnx reads the global
settings.overpass_url inside _overpass._overpass_request, so switching that
setting per request would race between threads. Instead, installed()
replaces osmnx's _overpass._overpass_request once, in the main thread before
the pool starts, with OverpassFallback.request, which takes the endpoint as an
argument and never writes osmnx settings. osmnx still builds every query and
parses every result, so query strings and the GeoDataFrame/graph code paths
are osmnx's own. The response JSON is decoded with msgspec (UTF-8 only; a
body it rejects is not a complete result). Per-endpoint semaphores, the
per-minute limiter and the breaker are shared through a lock.

Caching: the response cache key, file and rules are osmnx's: the GET-style
URL of the primary endpoint plus the query, in settings.cache_folder, only if
settings.use_cache, never a remark. Data from a fallback endpoint is cached
under that same key, so a later run reads it like primary data, and existing
caches stay valid. Mirrors can lag the primary by about a day (dresel updates
nightly). Cache files are read and written with msgspec; a file msgspec
cannot decode is read with json, as osmnx reads it. A written file is compact
UTF-8 JSON, not byte-identical to osmnx's json.dumps, and osmnx reads it.

Primary-only behaviour is unchanged while the primary works: the same cache
lookup, osmnx's DNS pinning (_config_dns) and /status slot wait, the same POST
(URL, form data, headers, settings.requests_timeout, settings.requests_kwargs)
and the same cache file (compact, see Caching). Fallback endpoints skip _config_dns, which pins one
host process-wide, so that the primary's pin is not replaced.

Usage (library):

    with overpass_fallback.installed():
        ox.features_from_point(...)          # and street_network downloads

    overpass_fallback.set_primary_url(url)   # --overpass-url; None: osmnx default
    overpass_fallback.describe_endpoints(bbox)  # --dryrun report (no network)

This module has no CLI. maptoposter/cli.py documents the switches that use
it (--overpass-url, --verbose, --dryrun). Importing it has no side effects.
"""

import email.utils
import importlib.metadata
import inspect
import json
import logging
import math
import os
import re
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Final
from urllib.parse import urlsplit

lazy import msgspec
lazy import requests
lazy from osmnx import _http as ox_http
lazy from osmnx import _overpass as ox_overpass
lazy from osmnx import settings as ox_settings
lazy from osmnx import utils as ox_utils

lazy from maptoposter.fetch import street_network

logger = logging.getLogger(__name__)

type Bbox = tuple[float, float, float, float]
"""(south, north, west, east) in degrees. west > east: the box crosses the antimeridian."""

type OverpassJson = dict[str, object]

DEFAULT_PRIMARY_URL: Final = "https://overpass-api.de/api"
"""osmnx 2.2's default settings.overpass_url (used by --dryrun without importing osmnx)."""

TOKEN_ENV: Final = "OVERPASS_CH_TOKEN"
DOTENV_FILE: Final = ".env"

DRESEL_URL: Final = "https://ovp.dresel.systems"
COFFEE_URL: Final = "https://overpass.private.coffee/api"
# Header authentication: interpreter at /v1/interpreter with X-API-Key. The
# documented alternative, /v1/<TOKEN>/interpreter, would put the token in URLs.
OVERPASS_CH_URL: Final = "https://api.overpass.ch/v1"
OVERPASS_CH_KEY_HEADER: Final = "X-API-Key"

USER_AGENT_PREFIX: Final = "maptoposter (+https://github.com/originalankur/maptoposter)"
"""Prepended to osmnx's User-Agent for fallback endpoints (dresel and private.coffee ask for one)."""

DRESEL_MAX_CONCURRENT: Final = 4
COFFEE_MAX_CONCURRENT: Final = 3
OVERPASS_CH_MAX_CONCURRENT: Final = 1
OVERPASS_CH_PER_MINUTE: Final = 30

RETRY_STATUSES: Final = frozenset({429, 502, 504})
"""Statuses osmnx retries on the same endpoint (after 55 s, without end)."""
DEFAULT_RETRY_WAIT_S: Final = 55.0
"""osmnx's pause before such a retry."""
MAX_RETRY_WAIT_S: Final = 60.0
"""Longest wait for one retry on the same endpoint; a longer Retry-After falls back at once."""
MAX_FALLBACK_PAUSE_S: Final = 30.0
"""Longest /status slot wait accepted on a fallback endpoint; longer: try the next one."""
STATUS_CONNECT_TIMEOUT_S: Final = 5.0
"""Connect timeout of a /status check (the read timeout is settings.requests_timeout)."""
STATUS_DEFAULT_PAUSE_S: Final = 60.0
"""osmnx's pause for a status page it cannot read."""
STATUS_BUSY_RECHECK_S: Final = 5.0
"""osmnx's wait before it checks a busy ("Currently running") status page again."""
COOLDOWN_S: Final = 600.0
"""How long an endpoint is skipped after a hard failure (about one run)."""
RATE_WINDOW_S: Final = 60.0

_BREAKER_STATUSES: Final = frozenset({401, 403, 404})
_POLY_RE: Final = re.compile(r"poly:'([^']*)'")
_RUNTIME_ERROR_RE: Final = re.compile(r"runtime (?:error|remark): ([^<\n]{1,160})")
_SECONDS_RE: Final = re.compile(r"\d+(?:\.\d+)?")
_REDACTED: Final = "[REDACTED]"
_REASON_MAX: Final = 160


class OverpassUnavailableError(Exception):
    """Every Overpass endpoint failed for one request (the message never holds a token)."""


# --- Regions (ovp.dresel.systems) ---


@dataclass(frozen=True, slots=True)
class Region:
    """One dresel regional endpoint and the boxes it is trusted to cover."""

    name: str
    path: str
    boxes: tuple[Bbox, ...]
    """A query must lie inside one of these boxes."""
    excludes: tuple[Bbox, ...] = ()
    """A query touching one of these is not trusted (an enclave of another extract)."""


# Conservative interiors of the Geofabrik continent extracts, as
# (south, north, west, east). Each box keeps clear of other continents,
# disputed or overseas territories and islands whose extract is unclear, so
# some valid places (for example Moscow, Antakya, Halifax, Tangier, Hawaii)
# get no dresel endpoint. No two regions' boxes overlap (a test checks this).
# Turkey, Cyprus and Georgia are in Geofabrik's Europe extract; Syria, Iraq,
# Iran, Armenia and Azerbaijan are in Asia.
DRESEL_REGIONS: Final[tuple[Region, ...]] = (
    Region(
        "Europe",
        "/api",
        (
            (37.5, 71.5, -10.7, 27.0),  # mainland west of Russia/Turkey; no North Africa (max 37.35)
            (36.0, 37.5, -9.0, -2.2),  # southern Iberia, north of Morocco (max 35.92)
            (35.7, 37.5, 11.5, 15.8),  # Sicily and Malta, east of Tunisia (Cap Bon 11.05)
            (34.7, 37.5, 19.5, 27.0),  # southern Greece and Crete, north of Libya (max 32.9)
            (36.0, 42.3, 26.0, 35.5),  # western and central Turkey, Aegean islands; west of Hatay and Syria (35.8)
            (37.6, 41.8, 35.0, 41.5),  # central and eastern Turkey; north of Syria (max 37.15), west of Georgia (41.55)
            (37.7, 39.5, 41.0, 43.6),  # Van; north of Iraq (max 37.4), west of Iran (44.2)
            (39.5, 41.3, 41.0, 43.3),  # Erzurum, Kars, edge of Georgia; west of Armenia (43.45), Nakhchivan, Iran
            (34.5, 35.8, 32.2, 34.7),  # Cyprus; west of Syria and Lebanon (35.1)
        ),
        excludes=((54.2, 55.4, 19.5, 23.0),),  # Kaliningrad (Russia)
    ),
    Region(
        "North America",
        "/api-na",
        (
            (27.5, 72.0, -168.0, -66.0),  # US, Canada; east of Chukotka, west of Bermuda and Atlantic Canada
            (24.4, 27.5, -118.0, -80.0),  # Florida, Gulf coast, northern Mexico; north of Cuba, west of the Bahamas
            (18.0, 24.4, -118.0, -90.0),  # central Mexico; north of Guatemala, west of Belize and Yucatan
        ),
    ),
    Region(
        "Central America",
        "/api-ca",
        (
            (10.8, 16.0, -91.6, -83.1),  # Guatemala to Nicaragua; east of Chiapas, west of San Andres
            (7.2, 10.8, -86.0, -78.0),  # Costa Rica and Panama, west of Colombia (-77.9)
            (19.8, 23.3, -85.0, -74.1),  # Cuba
        ),
    ),
    Region(
        "South America",
        "/api-sa",
        (
            (-50.0, 1.5, -81.0, -35.0),  # south of French Guiana, west of the Atlantic islands
            (1.5, 7.0, -79.5, -55.0),  # Colombia to Suriname; south of Panama, west of French Guiana
            (7.0, 12.0, -77.0, -62.0),  # Caribbean coast; east of Panama, west of Trinidad, south of the ABC islands
            (-55.5, -50.0, -76.0, -63.0),  # Patagonia and Tierra del Fuego, west of the Falklands
        ),
    ),
    Region(
        "Asia",
        "/api-as",
        (
            (5.0, 41.0, 60.0, 132.0),  # south, east and central Asia, south of Russia (42.3), west of Palau
            (41.0, 48.5, 60.0, 120.0),  # Kazakhstan, Mongolia, northern China, south of Russia (49+)
            (24.0, 36.8, 44.0, 60.0),  # Iran, Iraq, the Gulf; south of Turkey
            (17.0, 30.0, 39.5, 60.0),  # Arabia, east of Egypt, Sudan and Eritrea
            (31.4, 34.4, 34.2, 42.0),  # Israel, Palestine, Jordan, Lebanon; north of Sinai, south of Cyprus
            (34.4, 35.7, 35.0, 42.0),  # Syria; east of Cyprus, south of Hatay
            (30.0, 42.0, 128.0, 142.2),  # Korea and Japan to Honshu, south of Russia (42.3)
            (41.3, 45.6, 139.3, 145.2),  # Hokkaido; east of Primorye, south of Sakhalin, west of the Kurils
            (-9.0, 0.5, 95.0, 140.9),  # Indonesia and East Timor; north of Australia, west of PNG
            (0.5, 5.0, 95.0, 130.0),  # Malaysia, Singapore, Brunei, Borneo; west of Palau
        ),
    ),
    Region(
        "Africa",
        "/api-af",
        (
            (-35.0, 11.5, -17.6, 44.0),  # sub-Saharan Africa; south of Yemen, west of Mayotte
            (-26.0, -13.2, 44.0, 51.0),  # Madagascar, south of Mayotte
            (-2.0, 11.5, 44.0, 51.5),  # Somalia, south of Socotra
            (11.5, 19.0, -17.6, 39.0),  # Sahel, Ethiopia, Eritrea; west of Yemen and Saudi Arabia
            (19.0, 34.4, -13.0, 34.2),  # Sahara and Egypt; east of the Canaries, west of Gaza and Israel
            (34.4, 37.0, -1.5, 11.0),  # northern Algeria and Tunisia; east of Spain's enclaves, west of Pantelleria
        ),
    ),
    Region(
        "Oceania",
        "/api-oc",
        (
            (-44.0, -11.2, 112.5, 154.0),  # Australia, south of Timor and Rote
            (-11.2, -0.5, 141.1, 162.0),  # PNG, Solomon Islands, Cape York; east of Indonesia (141.0)
            (-47.5, -34.0, 166.0, -176.0),  # New Zealand and the Chatham Islands (crosses 180)
            (-30.0, 0.0, 156.0, -130.0),  # South Pacific to Pitcairn (crosses 180); west of Easter Island
            (1.5, 15.0, 132.5, 180.0),  # Palau, Micronesia, Marshall Islands; north of Indonesia's Mapia (0.9)
        ),
    ),
)


def _lon_inside(q_west: float, q_east: float, b_west: float, b_east: float) -> bool:
    """Whether longitude interval [q_west, q_east] lies in [b_west, b_east]; either may cross 180."""
    q_len = (q_east - q_west) % 360
    b_len = (b_east - b_west) % 360
    return (q_west - b_west) % 360 + q_len <= b_len


def _lon_overlap(q_west: float, q_east: float, b_west: float, b_east: float) -> bool:
    """Whether two longitude intervals share more than a boundary; either may cross 180."""
    q_len = (q_east - q_west) % 360
    b_len = (b_east - b_west) % 360
    start = (q_west - b_west) % 360
    return start < b_len or start + q_len > 360


def bbox_inside(bbox: Bbox, box: Bbox) -> bool:
    """Whether bbox lies inside box (boundaries included)."""
    south, north, west, east = bbox
    b_south, b_north, b_west, b_east = box
    return b_south <= south and north <= b_north and _lon_inside(west, east, b_west, b_east)


def bbox_overlaps(bbox: Bbox, box: Bbox) -> bool:
    """Whether bbox and box share an area of positive size."""
    south, north, west, east = bbox
    b_south, b_north, b_west, b_east = box
    return south < b_north and b_south < north and _lon_overlap(west, east, b_west, b_east)


def dresel_region(bbox: Bbox | None) -> Region | None:
    """The one dresel region whose boxes hold bbox, or None (unknown bbox, no region, or not clear)."""
    if bbox is None:
        return None
    found = [
        r
        for r in DRESEL_REGIONS
        if any(bbox_inside(bbox, box) for box in r.boxes) and not any(bbox_overlaps(bbox, ex) for ex in r.excludes)
    ]
    return found[0] if len(found) == 1 else None


def _normalize_lon(lon: float) -> float:
    """lon in [-180, 180); values already in range are returned unchanged (no rounding noise)."""
    return lon if -180.0 <= lon < 180.0 else (lon + 180.0) % 360.0 - 180.0


def bbox_of_points(lats: list[float], lons: list[float]) -> Bbox | None:
    """
    Bounding box of points, or None if there are none.

    Longitudes are normalized to [-180, 180). A spread over 180 degrees is
    read as an area across the antimeridian: from the smallest non-negative
    to the largest negative longitude.
    """
    if not lats or len(lats) != len(lons):
        return None
    norm = [_normalize_lon(lon) for lon in lons]
    west, east = min(norm), max(norm)
    if east - west > 180.0:
        west = min(lon for lon in norm if lon >= 0.0)
        east = max(lon for lon in norm if lon < 0.0)
    return (min(lats), max(lats), west, east)


def query_bbox(query: str) -> Bbox | None:
    """
    Bounding box of every (poly:'lat lon ...') filter in an osmnx Overpass query, or None.

    osmnx writes each polygon as repr() of "lat lon lat lon ..." (6 decimals).
    """
    lats: list[float] = []
    lons: list[float] = []
    for coords in _POLY_RE.findall(query):
        try:
            values = [float(v) for v in coords.split()]
        except ValueError:
            return None
        if not values or len(values) % 2 or not all(math.isfinite(v) for v in values):
            return None
        lats.extend(values[0::2])
        lons.extend(values[1::2])
    return bbox_of_points(lats, lons)


def bbox_around(point: tuple[float, float], dist_m: float, margin_m: float = 1000.0) -> Bbox:
    """
    Approximate bbox of a (lat, lon) +- (dist_m + margin_m) query, for --dryrun.

    A real request uses the bbox of its query polygon (osmnx's 500 m buffered
    bbox); the margin covers that buffer.
    """
    lat, lon = point
    reach = (dist_m + margin_m) / 111_320.0
    lon_reach = min(reach / max(math.cos(math.radians(lat)), 1e-6), 180.0)
    return (max(lat - reach, -90.0), min(lat + reach, 90.0), _normalize_lon(lon - lon_reach), _normalize_lon(lon + lon_reach))


# --- Token (.env) ---


def parse_dotenv(text: str) -> dict[str, str]:
    """
    KEY=value pairs of a .env file. Small subset of the usual format.

    Blank lines and lines starting with # are skipped; an "export " prefix is
    allowed. A value in matching single or double quotes is taken literally
    (no escapes) and may be followed by a comment; an unquoted value ends at
    " #". Lines without "=" are ignored. The last assignment wins.
    """
    values: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, value = line.partition("=")
        key = key.strip()
        if not sep or not key:
            continue
        value = value.strip()
        if value[:1] in ("'", '"'):
            end = value.find(value[0], 1)
            if end > 0:
                values[key] = value[1:end]
                continue
        values[key] = re.split(r"\s+#", value, maxsplit=1)[0].rstrip()
    return values


def load_token(environ: Mapping[str, str], cwd: Path) -> tuple[str, str] | None:
    """
    (Overpass.ch token, its source) from the environment or ./.env, or None.

    The environment variable wins over .env. The source is "environment" or
    ".env"; the token itself must never be logged.
    """
    token = environ.get(TOKEN_ENV, "").strip()
    if token:
        return token, "environment"
    path = cwd / DOTENV_FILE
    try:
        text = path.read_text(encoding="utf-8") if path.is_file() else ""
    except (OSError, UnicodeDecodeError) as e:
        logger.warning("⚠ Cannot read %s (%s); Overpass.ch is skipped.", DOTENV_FILE, type(e).__name__)
        return None
    token = parse_dotenv(text).get(TOKEN_ENV, "").strip()
    return (token, DOTENV_FILE) if token else None


# --- Endpoints ---


def _label(base_url: str) -> str:
    """host[:port]/path of a URL, for log lines (no scheme, user info or query)."""
    parts = urlsplit(base_url)
    host = parts.hostname or ""
    port = f":{parts.port}" if parts.port else ""
    return f"{host}{port}{parts.path.rstrip('/')}"


@dataclass(frozen=True, slots=True)
class Endpoint:
    """One Overpass API endpoint. base_url never holds a secret; secret headers never print."""

    label: str
    base_url: str
    status_check: bool
    max_concurrent: int | None = None
    per_minute: int | None = None
    primary: bool = False
    secret_headers: tuple[tuple[str, str], ...] = field(default=(), repr=False, compare=False)

    @property
    def interpreter_url(self) -> str:
        return self.base_url.rstrip("/") + "/interpreter"


def parse_overpass_url(value: str) -> str:
    """
    --overpass-url value as an osmnx overpass_url (base, without /interpreter).

    Raises:
        ValueError: not an http(s) URL with a host.
    """
    url = value.strip().rstrip("/")
    url = url.removesuffix("/interpreter")
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"not an http(s) URL: {value!r}")
    return url


@dataclass(frozen=True, slots=True)
class FallbackConfig:
    """Endpoint settings of one run: the primary URL and the optional Overpass.ch token."""

    primary_url: str
    token: str | None = field(default=None, repr=False)
    token_source: str | None = None

    @classmethod
    def from_environment(cls, primary_url: str, environ: Mapping[str, str] | None = None, cwd: Path | None = None) -> FallbackConfig:
        found = load_token(os.environ if environ is None else environ, Path.cwd() if cwd is None else cwd)
        token, source = found if found else (None, None)
        return cls(primary_url=primary_url, token=token, token_source=source)

    def redact(self, text: str) -> str:
        """text with the token replaced."""
        return text.replace(self.token, _REDACTED) if self.token else text

    def primary(self) -> Endpoint:
        return Endpoint(label=_label(self.primary_url), base_url=self.primary_url, status_check=True, primary=True)

    def endpoints(self, bbox: Bbox | None) -> list[Endpoint]:
        """
        Endpoints for a query with this bbox, in order: primary, dresel (one
        region), private.coffee, Overpass.ch (with a token). A fallback with the
        primary's interpreter URL is dropped.

        Extension point: a new Overpass-compatible mirror goes here. Postpass
        does not (no node ids; see the module docstring).
        """
        chain = [self.primary()]
        region = dresel_region(bbox)
        if region is not None:
            base = DRESEL_URL + region.path
            chain.append(Endpoint(label=_label(base), base_url=base, status_check=True, max_concurrent=DRESEL_MAX_CONCURRENT))
        chain.append(Endpoint(label=_label(COFFEE_URL), base_url=COFFEE_URL, status_check=False, max_concurrent=COFFEE_MAX_CONCURRENT))
        if self.token:
            chain.append(
                Endpoint(
                    label=_label(OVERPASS_CH_URL),
                    base_url=OVERPASS_CH_URL,
                    status_check=False,
                    max_concurrent=OVERPASS_CH_MAX_CONCURRENT,
                    per_minute=OVERPASS_CH_PER_MINUTE,
                    secret_headers=((OVERPASS_CH_KEY_HEADER, self.token),),
                )
            )
        primary_url = chain[0].interpreter_url
        return [chain[0], *(e for e in chain[1:] if e.interpreter_url != primary_url)]

    def describe(self, bbox: Bbox | None) -> str:
        """One line for --dryrun: endpoint order and skipped endpoints. Never holds the token."""
        order = []
        for e in self.endpoints(bbox):
            region = next((r.name for r in DRESEL_REGIONS if e.base_url == DRESEL_URL + r.path), None)
            if region:
                order.append(f"{e.label} ({region})")
            elif e.secret_headers:
                order.append(f"{e.label} (token from {self.token_source})")
            else:
                order.append(e.label)
        skipped = []
        if dresel_region(bbox) is None:
            why = "area unknown until coordinates are known" if bbox is None else "area not clearly inside one region"
            skipped.append(f"{_label(DRESEL_URL)} ({why})")
        if not self.token:
            skipped.append(f"{_label(OVERPASS_CH_URL)} ({TOKEN_ENV} not set)")
        text = ", ".join(order)
        return self.redact(text + (f"; skipped: {', '.join(skipped)}" if skipped else ""))


_primary_override: str | None = None


def set_primary_url(url: str | None) -> None:
    """Primary endpoint for later installed() calls (--overpass-url); None keeps osmnx's setting."""
    global _primary_override
    _primary_override = url


def describe_endpoints(bbox: Bbox | None) -> str:
    """Endpoint order for --dryrun, without importing osmnx or using the network."""
    return FallbackConfig.from_environment(_primary_override or DEFAULT_PRIMARY_URL).describe(bbox)


# --- Retry-After ---


def retry_after_seconds(value: str | None, now: datetime) -> float | None:
    """Seconds to wait from a Retry-After header (delta-seconds or HTTP-date), or None."""
    if not value:
        return None
    value = value.strip()
    if _SECONDS_RE.fullmatch(value):
        return float(value)
    try:
        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError, IndexError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, (when - now).total_seconds())


# --- /status ---


def status_pause_seconds(text: str, now: datetime) -> float | None:
    """
    Slot wait from an Overpass /status page, as osmnx 2.2 _get_overpass_pause reads it.

    The 5th line decides: "<n> slots available now." -> 0; "Slot available
    after: <UTC time>, ..." -> seconds until then (at least 1); "Currently
    running ..." -> None (check again after STATUS_BUSY_RECHECK_S); anything
    else -> STATUS_DEFAULT_PAUSE_S.
    """
    try:
        status = text.split("\n")[4]
        first = status.split(" ")[0]
    except IndexError:
        return STATUS_DEFAULT_PAUSE_S
    if first.isdigit():
        return 0.0
    if first == "Slot":
        try:
            when = datetime.strptime(status.split(" ")[3], "%Y-%m-%dT%H:%M:%SZ,").replace(tzinfo=UTC)
        except (IndexError, ValueError):
            return STATUS_DEFAULT_PAUSE_S
        return float(max(math.ceil((when - now).total_seconds()), 1))
    if first == "Currently":
        return None
    return STATUS_DEFAULT_PAUSE_S


# --- Limits and circuit breaker ---


def _default_sleep(seconds: float) -> None:
    time.sleep(seconds)  # looked up per call, so a patched time.sleep applies


@dataclass(slots=True)
class _EndpointState:
    semaphore: threading.BoundedSemaphore | None
    recent: deque[float] = field(default_factory=deque)
    open_until: float = -math.inf


class Runtime:
    """
    Per-run limiter and circuit-breaker state, shared by all threads.

    State is keyed by interpreter URL, so each dresel region has its own
    limit. monotonic and sleep can be replaced (tests use a fake clock).
    """

    def __init__(
        self,
        *,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = _default_sleep,
        wall: Callable[[], datetime] | None = None,
        cooldown_s: float = COOLDOWN_S,
    ) -> None:
        self.monotonic = monotonic
        self.sleep = sleep
        self.wall = wall or (lambda: datetime.now(UTC))
        self.cooldown_s = cooldown_s
        self._lock = threading.Lock()
        self._states: dict[str, _EndpointState] = {}

    def _state(self, endpoint: Endpoint) -> _EndpointState:
        with self._lock:
            state = self._states.get(endpoint.interpreter_url)
            if state is None:
                sem = threading.BoundedSemaphore(endpoint.max_concurrent) if endpoint.max_concurrent else None
                state = self._states[endpoint.interpreter_url] = _EndpointState(semaphore=sem)
            return state

    def cooling_down(self, endpoint: Endpoint) -> bool:
        state = self._state(endpoint)
        with self._lock:
            return self.monotonic() < state.open_until

    def trip(self, endpoint: Endpoint, seconds: float) -> None:
        """Skip endpoint for max(cooldown, seconds) from now."""
        state = self._state(endpoint)
        with self._lock:
            state.open_until = max(state.open_until, self.monotonic() + max(self.cooldown_s, seconds))

    def _wait_for_rate(self, endpoint: Endpoint, state: _EndpointState) -> None:
        """Block until a request fits in endpoint.per_minute (sliding 60 s window), then count it."""
        if endpoint.per_minute is None:
            return
        while True:
            with self._lock:
                now = self.monotonic()
                while state.recent and now - state.recent[0] >= RATE_WINDOW_S:
                    state.recent.popleft()
                if len(state.recent) < endpoint.per_minute:
                    state.recent.append(now)
                    return
                wait = RATE_WINDOW_S - (now - state.recent[0])
            logger.debug("Overpass %s: %d requests in the last minute; waiting %.1f s", endpoint.label, endpoint.per_minute, wait)
            self.sleep(wait)

    @contextmanager
    def slot(self, endpoint: Endpoint) -> Generator[None]:
        """Hold one of the endpoint's concurrent slots, after its per-minute limit allows a request."""
        state = self._state(endpoint)
        if state.semaphore is not None:
            state.semaphore.acquire()
        try:
            self._wait_for_rate(endpoint, state)
            yield
        finally:
            if state.semaphore is not None:
                state.semaphore.release()


# --- Requests ---


@dataclass(frozen=True, slots=True)
class _Failure:
    reason: str
    remark_response: OverpassJson | None = None


def _html_error_summary(text: str) -> str:
    """The Overpass "runtime error: ..." text of an HTML error page, else a fixed label."""
    match = _RUNTIME_ERROR_RE.search(text)
    return f"runtime error: {match.group(1).strip()}" if match else "a body that is not JSON"


def _retrieve_from_cache(url: str) -> object:
    """
    osmnx 2.2.x _http._retrieve_from_cache(url), decoded with msgspec.

    The same file, settings.use_cache check and log line. A file msgspec
    cannot decode (for example NaN, or a UTF-8 BOM) is read again with json,
    as osmnx reads it, and any error of that read is raised, as in osmnx.
    """
    if not ox_settings.use_cache:
        return None
    cache_filepath = ox_http._check_cache(url)
    if cache_filepath is None:
        return None
    response_json: object
    try:
        response_json = msgspec.json.decode(cache_filepath.read_bytes())
    except ValueError:  # msgspec.DecodeError, or UnicodeDecodeError for bytes that are not UTF-8
        logger.debug("msgspec cannot decode cache file %r; reading it with json", str(cache_filepath))
        response_json = json.loads(cache_filepath.read_text(encoding="utf-8"))
    ox_utils.log(f"Retrieved response from cache file {str(cache_filepath)!r}", logging.INFO)
    return response_json


def _save_to_cache(url: str, response_json: OverpassJson) -> None:
    """
    osmnx 2.2.x _http._save_to_cache(url, response_json, True), encoded with msgspec.

    The same file, settings.use_cache and remark checks, and log lines. The
    file is compact UTF-8 JSON (no spaces after separators, non-ASCII text
    not escaped), so it is smaller than and not byte-identical to osmnx's
    json.dumps output; osmnx's _retrieve_from_cache reads it to the same data.
    """
    if not ox_settings.use_cache:
        return
    if "remark" in response_json:
        ox_utils.log(f"Did not save to cache because response contains remark: {response_json['remark']!r}", logging.WARNING)
        return
    cache_filepath = ox_http._resolve_cache_filepath(url)
    cache_filepath.parent.mkdir(parents=True, exist_ok=True)
    cache_filepath.write_bytes(msgspec.json.encode(response_json))
    ox_utils.log(f"Saved response to cache file {str(cache_filepath)!r}", logging.INFO)


class OverpassFallback:
    """Replacement for osmnx's _overpass._overpass_request that tries endpoints in order."""

    def __init__(self, config: FallbackConfig, runtime: Runtime) -> None:
        self.config = config
        self.runtime = runtime

    def _reason(self, text: str) -> str:
        return self.config.redact(text)[:_REASON_MAX]

    def request(self, data: OrderedDict[str, str]) -> OverpassJson:
        """
        Same contract as osmnx 2.2.x _overpass._overpass_request(data).

        Raises:
            OverpassUnavailableError: every endpoint failed and none answered
                with a remark.
        """
        url = self.config.primary_url.rstrip("/") + "/interpreter"
        prepared_url = str(requests.Request("GET", url, params=data).prepare().url)
        cached = _retrieve_from_cache(prepared_url)
        if isinstance(cached, dict):
            return cached

        chain = self.config.endpoints(query_bbox(data.get("data", "")))
        logger.debug("Overpass endpoints for this request: %s", ", ".join(e.label for e in chain))
        failures: list[str] = []
        remark_response: OverpassJson | None = None
        for i, endpoint in enumerate(chain):
            if self.runtime.cooling_down(endpoint):
                logger.debug("Overpass %s: skipped (cooling down after a failure)", endpoint.label)
                failures.append(f"{endpoint.label}: cooling down")
                continue
            outcome = self._try_endpoint(endpoint, data)
            if not isinstance(outcome, _Failure):
                _save_to_cache(prepared_url, outcome)
                return outcome
            failures.append(f"{endpoint.label}: {outcome.reason}")
            if remark_response is None:
                remark_response = outcome.remark_response
            following = next((e for e in chain[i + 1 :] if not self.runtime.cooling_down(e)), None)
            if following is not None:
                logger.warning("⚠ Overpass %s failed (%s); trying %s", endpoint.label, outcome.reason, following.label)
            else:
                logger.debug("Overpass %s failed (%s); no endpoint left", endpoint.label, outcome.reason)
        if remark_response is not None:
            return remark_response
        raise OverpassUnavailableError(self.config.redact("all Overpass endpoints failed: " + "; ".join(failures)))

    def _headers(self, endpoint: Endpoint) -> dict[str, str]:
        headers: dict[str, str] = ox_http._get_http_headers()
        if not endpoint.primary:
            headers["User-Agent"] = f"{USER_AGENT_PREFIX} {headers.get('User-Agent', '')}".rstrip()
        headers.update(endpoint.secret_headers)
        return headers

    def _status_pause(self, endpoint: Endpoint) -> float | _Failure:
        """
        The endpoint's /status slot wait (0 without a status check), or a failure.

        Reads the page as osmnx does (status_pause_seconds). Unlike osmnx,
        which waits 60 s when it cannot reach the page, an unreachable page
        (connection refused or reset, DNS, TLS, timeout; connect timeout
        STATUS_CONNECT_TIMEOUT_S) is a hard failure of the endpoint: no wait
        and no POST, and the breaker trips.
        """
        if not endpoint.status_check or not ox_settings.overpass_rate_limit:
            return 0.0
        url = endpoint.base_url.rstrip("/") + "/status"
        waited = 0.0
        while True:
            try:
                response = requests.get(
                    url,
                    headers=self._headers(endpoint),
                    timeout=(STATUS_CONNECT_TIMEOUT_S, ox_settings.requests_timeout),
                    **ox_settings.requests_kwargs,
                )
            except requests.RequestException as e:
                self.runtime.trip(endpoint, 0.0)
                return _Failure(self._reason(f"status check: {type(e).__name__}"))
            pause = status_pause_seconds(response.text, self.runtime.wall())
            if pause is not None:
                break
            if not endpoint.primary and waited + STATUS_BUSY_RECHECK_S > MAX_FALLBACK_PAUSE_S:
                return _Failure("busy for too long")
            logger.debug("Overpass %s: busy; checking the status again in %.0f s", endpoint.label, STATUS_BUSY_RECHECK_S)
            self.runtime.sleep(STATUS_BUSY_RECHECK_S)
            waited += STATUS_BUSY_RECHECK_S
        if not endpoint.primary and pause > MAX_FALLBACK_PAUSE_S:
            self.runtime.trip(endpoint, pause)
            return _Failure(f"no free slot for {pause:.0f} s")
        return pause

    def _try_endpoint(self, endpoint: Endpoint, data: OrderedDict[str, str]) -> OverpassJson | _Failure:
        """POST data to endpoint; one retry after a 429/502/504. A result or a failure."""
        attempt = 0
        while True:
            attempt += 1
            with self.runtime.slot(endpoint):
                # Again after the slot: another request may have tripped the breaker meanwhile.
                if self.runtime.cooling_down(endpoint):
                    return _Failure("cooling down")
                if endpoint.primary:
                    ox_http._config_dns(endpoint.base_url)
                pause = self._status_pause(endpoint)
                if isinstance(pause, _Failure):
                    return pause
                if pause > 0:
                    logger.debug("Overpass %s: waiting %.0f s for a free slot", endpoint.label, pause)
                    self.runtime.sleep(pause)
                    if self.runtime.cooling_down(endpoint):
                        return _Failure("cooling down")
                start = self.runtime.monotonic()
                try:
                    response = requests.post(
                        endpoint.interpreter_url,
                        data=data,
                        timeout=ox_settings.requests_timeout,
                        headers=self._headers(endpoint),
                        **ox_settings.requests_kwargs,
                    )
                except requests.RequestException as e:
                    # Only the class name: requests' messages hold URLs and header values.
                    self.runtime.trip(endpoint, 0.0)
                    logger.debug("Overpass %s: attempt %d, %s after %.2f s", endpoint.label, attempt, type(e).__name__, self.runtime.monotonic() - start)
                    return _Failure(self._reason(type(e).__name__))
            status = response.status_code
            logger.debug(
                "Overpass %s: attempt %d, HTTP %d, %.1f kB, %.2f s",
                endpoint.label,
                attempt,
                status,
                len(response.content) / 1000,
                self.runtime.monotonic() - start,
            )
            if status in RETRY_STATUSES:
                wait = retry_after_seconds(response.headers.get("Retry-After"), self.runtime.wall())
                wait = DEFAULT_RETRY_WAIT_S if wait is None else wait
                if attempt == 1 and wait <= MAX_RETRY_WAIT_S:
                    logger.debug("Overpass %s: HTTP %d; retrying in %.0f s", endpoint.label, status, wait)
                    self.runtime.sleep(wait)
                    continue
                self.runtime.trip(endpoint, wait)
                return _Failure(f"HTTP {status}")
            return self._result(endpoint, response)

    def _result(self, endpoint: Endpoint, response: requests.Response) -> OverpassJson | _Failure:
        """The response's Overpass JSON (decoded with msgspec), or why it is not a complete result."""
        status = response.status_code
        if status >= 500 or status in _BREAKER_STATUSES:
            self.runtime.trip(endpoint, 0.0)
            return _Failure(f"HTTP {status}")
        if not response.ok:
            return _Failure(f"HTTP {status}")
        try:
            body: object = msgspec.json.decode(response.content)
        except ValueError:  # msgspec.DecodeError, or UnicodeDecodeError for bytes that are not UTF-8
            return _Failure(self._reason(_html_error_summary(response.text)))
        if not isinstance(body, dict):
            return _Failure("a JSON body that is not an object")
        result: OverpassJson = body
        if "remark" in result:
            return _Failure(self._reason(f"remark {str(result['remark'])!r}"), remark_response=result)
        if not isinstance(result.get("elements"), list):
            return _Failure("a JSON body without an elements list")
        return result


def unavailable_reason() -> str | None:
    """Why the fallback cannot replace osmnx's downloader, or None if it can."""
    try:
        installed = importlib.metadata.version("osmnx")
    except importlib.metadata.PackageNotFoundError:
        return "osmnx is not installed as a distribution"
    # The same osmnx series as the street builder (whose _overpass internals both use).
    series = street_network.VERIFIED_SERIES["osmnx"]
    if street_network._series(installed) != series:
        return f"osmnx {installed} is installed; the fallback is verified only against osmnx {'.'.join(map(str, series))}.x"
    request = getattr(ox_overpass, "_overpass_request", None)
    if not callable(request):
        return "osmnx._overpass._overpass_request is missing"
    try:
        params = list(inspect.signature(request).parameters)
    except (TypeError, ValueError):
        return "cannot read the signature of osmnx._overpass._overpass_request"
    if params != ["data"]:
        return f"osmnx._overpass._overpass_request has parameters {params}"
    needed = (
        (ox_http, "_check_cache"),
        (ox_http, "_resolve_cache_filepath"),
        (ox_http, "_get_http_headers"),
        (ox_http, "_config_dns"),
    )
    missing = [name for module, name in needed if not callable(getattr(module, name, None))]
    if missing:
        return f"osmnx lacks {', '.join(missing)}"
    return None


@contextmanager
def installed(config: FallbackConfig | None = None, runtime: Runtime | None = None) -> Generator[OverpassFallback | None]:
    """
    Route osmnx's Overpass requests through OverpassFallback while the block runs.

    Call from the main thread before worker threads start; osmnx settings are
    written only here (the --overpass-url primary) and restored on exit.
    Yields None, after one warning, if the installed osmnx is not the verified
    one: osmnx then downloads from the primary alone, as before.

    Args:
        config: Endpoints; default: FallbackConfig.from_environment with the
            primary from set_primary_url or osmnx's settings.overpass_url.
        runtime: Limiter and breaker state; default: a new Runtime.
    """
    old_url = ox_settings.overpass_url
    if _primary_override is not None:
        ox_settings.overpass_url = _primary_override
    try:
        reason = unavailable_reason()
        if reason is not None:
            logger.warning("⚠ Overpass fallback unavailable (%s); using %s only.", reason, _label(ox_settings.overpass_url))
            yield None
            return
        fallback = OverpassFallback(config or FallbackConfig.from_environment(ox_settings.overpass_url), runtime or Runtime())
        original = ox_overpass._overpass_request
        # setattr: the type checkers type the attribute as that one function.
        setattr(ox_overpass, "_overpass_request", fallback.request)  # noqa: B010 - patches a private osmnx function of another type
        try:
            yield fallback
        finally:
            setattr(ox_overpass, "_overpass_request", original)  # noqa: B010 - restores the private osmnx function
    finally:
        ox_settings.overpass_url = old_url
