"""Offline Overpass street-network data for tests.

streets_overpass.json.gz is the raw Overpass JSON response (as osmnx cached it)
of the Venice street query that graph.graphml.gz was built from:
graph_from_point((45.4371908, 12.3345898), dist=666.6666666666666,
dist_type="bbox", network_type="all", truncate_by_edge=True).
"""

import gzip
import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from osmnx import _overpass

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "venice"
VENICE_JSON = FIXTURE_DIR / "streets_overpass.json.gz"
VENICE_POINT = (45.4371908, 12.3345898)
VENICE_DIST = 666.6666666666666

type Responses = list[dict[str, Any]]


def load_venice_overpass() -> dict[str, Any]:
    """A fresh parse each call: osmnx mutates the response dicts it builds from."""
    data: dict[str, Any] = json.loads(gzip.decompress(VENICE_JSON.read_bytes()))
    return data


class FakeDownload:
    """Stand-in for osmnx._overpass._download_overpass_network that counts calls."""

    def __init__(self, make_responses: Callable[[], Responses]) -> None:
        self.make_responses = make_responses
        self.calls = 0

    def __call__(self, polygon: object, network_type: str, custom_filter: str | list[str] | None) -> Iterator[dict[str, Any]]:
        self.calls += 1
        return iter(self.make_responses())


def install_fake_download(monkeypatch: pytest.MonkeyPatch, make_responses: Callable[[], Responses] | None = None) -> FakeDownload:
    """Replace osmnx's Overpass street download (used by both osmnx and the builder)."""
    fake = FakeDownload(make_responses or (lambda: [load_venice_overpass()]))
    monkeypatch.setattr(_overpass, "_download_overpass_network", fake)
    return fake
