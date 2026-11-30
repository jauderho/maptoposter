"""Offline tests for maptoposter.fonts: Google Font cache use, download and fallbacks."""

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from maptoposter import fonts as fm

CSS = """
@font-face { font-family: 'Open Sans'; font-weight: 300; src: url(https://fonts.example/l.woff2) format('woff2'); }
@font-face { font-family: 'Open Sans'; font-weight: 400; src: url(https://fonts.example/r.woff2) format('woff2'); }
@font-face { font-family: 'Open Sans'; font-weight: 700; src: url(https://fonts.example/b.woff2) format('woff2'); }
"""


@dataclass(slots=True)
class FakeResponse:
    text: str = ""
    content: bytes = b""

    def raise_for_status(self) -> None:
        pass


@dataclass(slots=True)
class FakeGet:
    """requests.get stand-in: records URLs; font files get b"font:<url>"."""

    fail: bool = False
    content: Callable[[str], bytes] = lambda url: f"font:{url}".encode()
    urls: list[str] = field(default_factory=list)

    def __call__(self, url: str, **_kwargs: object) -> FakeResponse:
        self.urls.append(url)
        if self.fail:
            raise OSError("network down")
        if url.endswith("/css2"):
            return FakeResponse(text=CSS)
        return FakeResponse(content=self.content(url))


@pytest.fixture
def cache_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(fm, "FONTS_CACHE_DIR", tmp_path)
    return tmp_path


def _install(monkeypatch: pytest.MonkeyPatch, get: FakeGet) -> FakeGet:
    monkeypatch.setattr("requests.get", get)
    return get


def _fill(cache_dir: Path, keys: tuple[str, ...], ext: str = "woff2", data: bytes = b"x") -> None:
    for key in keys:
        (cache_dir / f"open_sans_{key}.{ext}").write_bytes(data)


def test_all_weights_cached_makes_no_request(cache_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    get = _install(monkeypatch, FakeGet(fail=True))
    _fill(cache_dir, ("light", "regular"))
    _fill(cache_dir, ("bold",), ext="ttf")

    fonts = fm.download_google_font("Open Sans")

    assert get.urls == []
    assert fonts == {
        "light": str(cache_dir / "open_sans_light.woff2"),
        "regular": str(cache_dir / "open_sans_regular.woff2"),
        "bold": str(cache_dir / "open_sans_bold.ttf"),
    }


def test_cached_fonts_load_while_offline(cache_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    get = _install(monkeypatch, FakeGet(fail=True))
    _fill(cache_dir, ("light", "regular", "bold"))

    fonts = fm.load_fonts("Open Sans")

    assert get.urls == []
    assert fonts is not None
    assert fonts["regular"] == str(cache_dir / "open_sans_regular.woff2")


def test_custom_weights_cached_fill_missing_keys(cache_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    get = _install(monkeypatch, FakeGet(fail=True))
    _fill(cache_dir, ("regular",))

    fonts = fm.download_google_font("Open Sans", weights=[400])

    assert get.urls == []
    regular = str(cache_dir / "open_sans_regular.woff2")
    assert fonts == {"regular": regular, "bold": regular, "light": regular}


@pytest.mark.parametrize("state", ["missing", "empty"])
def test_partial_cache_downloads_only_missing_weight(cache_dir: Path, monkeypatch: pytest.MonkeyPatch, state: str) -> None:
    get = _install(monkeypatch, FakeGet())
    _fill(cache_dir, ("light", "regular"), data=b"cached")
    if state == "empty":
        _fill(cache_dir, ("bold",), data=b"")

    fonts = fm.download_google_font("Open Sans")

    assert get.urls == ["https://fonts.googleapis.com/css2", "https://fonts.example/b.woff2"]
    assert fonts is not None
    assert Path(fonts["bold"]).read_bytes() == b"font:https://fonts.example/b.woff2"
    assert Path(fonts["regular"]).read_bytes() == b"cached"
    assert sorted(p.name for p in cache_dir.iterdir()) == ["open_sans_bold.woff2", "open_sans_light.woff2", "open_sans_regular.woff2"]


def test_failed_font_write_leaves_no_partial_file(cache_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, FakeGet())

    def fail_replace(_src: object, _dst: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("os.replace", fail_replace)

    assert fm.download_google_font("Open Sans") is None
    assert list(cache_dir.iterdir()) == []


def test_offline_without_cache_falls_back_to_roboto(cache_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    get = _install(monkeypatch, FakeGet(fail=True))
    _fill(cache_dir, ("regular",))  # not every default weight: needs the API

    fonts = fm.load_fonts("Open Sans")

    assert get.urls == ["https://fonts.googleapis.com/css2"]
    assert fonts == {
        "bold": str(Path("fonts") / "Roboto-Bold.ttf"),
        "regular": str(Path("fonts") / "Roboto-Regular.ttf"),
        "light": str(Path("fonts") / "Roboto-Light.ttf"),
    }
