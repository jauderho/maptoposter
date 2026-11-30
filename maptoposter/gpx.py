"""
GPX files: parse the tracks and routes of a --gpx file into (lat, lon) polylines.

Parse only; drawing the routes is part of the poster render. xml.etree is a
PEP 810 lazy import: a run without --gpx does not import it here.
"""

import math
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

lazy import xml.etree.ElementTree as ET

# --gpx: namespaces of GPX 1.1 and 1.0; "" is a file without a namespace.
GPX_NAMESPACES = frozenset({"http://www.topografix.com/GPX/1/1", "http://www.topografix.com/GPX/1/0", ""})


class GpxError(ValueError):
    """A --gpx file that cannot be used. The message names the file and is one line."""


def load_gpx(path: str) -> list[NDArray[np.float64]]:
    """
    Parse one GPX file into polylines of (lat, lon) points.

    Each track segment (trk/trkseg/trkpt) and each route (rte/rtept) gives one
    (N, 2) float64 array with N >= 2; a one-point segment is skipped (it draws
    no line). Waypoints (wpt) are ignored. GPX 1.1, GPX 1.0 and files without a
    namespace are accepted.

    The file is untrusted input. A DOCTYPE declaration is rejected when expat
    reports its start, before its internal subset is read, so no entity is
    defined or expanded ("billion laughs"); a GPX file never needs one. expat
    does not fetch external entities.

    Raises:
        GpxError: The file cannot be read, is not GPX XML, has a DOCTYPE, has a
            point with a missing, non-numeric, non-finite or out-of-range lat/lon,
            or has no track segment or route with two or more points.
    """
    try:
        data = Path(path).read_bytes()
    except OSError as e:
        raise GpxError(f"GPX file '{path}': cannot read it: {e.strerror or e}") from e

    class _NoDoctypeBuilder(ET.TreeBuilder):
        def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
            raise GpxError(f"GPX file '{path}': DOCTYPE declarations are not allowed")

    parser = ET.XMLParser(target=_NoDoctypeBuilder())
    try:
        parser.feed(data)
        root: ET.Element = parser.close()
    except ET.ParseError as e:
        raise GpxError(f"GPX file '{path}': not valid XML: {e}") from e

    ns, _, local = root.tag.rpartition("}")
    ns = ns.removeprefix("{")
    if local != "gpx" or ns not in GPX_NAMESPACES:
        raise GpxError(f"GPX file '{path}': not a GPX 1.0 or 1.1 file (root element {root.tag[:80]!r})")
    p = f"{{{ns}}}" if ns else ""
    polylines = [seg.findall(f"{p}trkpt") for seg in root.iterfind(f"{p}trk/{p}trkseg")]
    polylines += [rte.findall(f"{p}rtept") for rte in root.iterfind(f"{p}rte")]
    if not any(polylines):
        raise GpxError(f"GPX file '{path}': no track or route points")

    routes: list[NDArray[np.float64]] = []
    for points in polylines:
        coords = np.empty((len(points), 2), dtype=np.float64)
        for i, point in enumerate(points):
            for j, (name, limit) in enumerate((("lat", 90.0), ("lon", 180.0))):
                raw = point.get(name)
                if raw is None:
                    raise GpxError(f"GPX file '{path}': a point has no {name} attribute")
                try:
                    value = float(raw)
                except ValueError:
                    raise GpxError(f"GPX file '{path}': {name} {raw[:40]!r} is not a number") from None
                if not math.isfinite(value) or abs(value) > limit:
                    raise GpxError(f"GPX file '{path}': {name} {raw[:40]!r} is out of range")
                coords[i, j] = value
        if len(coords) >= 2:
            routes.append(coords)
    if not routes:
        raise GpxError(f"GPX file '{path}': no track segment or route with two or more points")
    return routes
