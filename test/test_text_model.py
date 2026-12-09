"""render.text_model: the TEXT records of matplotlib's captures, made again without matplotlib.

Each capture is a poster figure with its texts only (render.poster._new_figure
and render.text, as render.poster draws them), captured by
render.native_poster. All strings are invented.
"""

import dataclasses
import json
import os
import subprocess
import sys
import types
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import matplotlib as mpl
import pytest
from matplotlib.axes import Axes
from matplotlib.typing import RcKeyType

from maptoposter import themes as theme_lib
from maptoposter.render import (
    capture_template,
    native_poster,
    poster,
    text,
    text_content,
    text_model,
)
from maptoposter.render.text_model import TextContext, TextSlot

REPO_ROOT = Path(__file__).resolve().parent.parent
POINT = (12.5, -3.25)
DEFAULT_TEXTS = ("Testcity", "Testland")
POSTER_ROLES = [text_content.ROLE_CITY, text_content.ROLE_COUNTRY, text_content.ROLE_COORDINATES, text_content.ROLE_ATTRIBUTION]

# (display city, display country): Latin, long, accented, digits, punctuation, very long,
# a single letter, CJK (Last Resort glyphs with Roboto), mixed scripts, an empty country.
CORPUS = [
    DEFAULT_TEXTS,
    ("Exampleville", "Freedonia"),
    ("Grand Imaginary Lakeside Township", "Republic of Nowhere Particular"),
    ("Žlúťoučký Kůň Ångström", "Ñandúlândia"),
    ("Sector 7G 2049", "Zone 51-B"),
    ("St. Ætheria-sur-Mer (North) & Co.!?", "Øre · «Quoted» — 'Dash'"),
    ("Q" + "u" * 70 + "x", "Very " * 20 + "Long"),
    ("Q", "Z"),
    ("架空市", "想像国"),
    ("Qx 日本語", "Ελλάδα Mix"),
    ("Testcity", ""),
]


def _no_gid(_gid: str, _label: str) -> str | None:
    return None


def _dejavu() -> dict[str, str]:
    """A font family other than Roboto that is on disk offline (matplotlib's DejaVu), as --font-family gives it."""
    ttf = Path(mpl.get_data_path()) / "fonts" / "ttf"
    return {"bold": str(ttf / "DejaVuSerif-Bold.ttf"), "regular": str(ttf / "DejaVuSans.ttf"), "light": str(ttf / "DejaVuSans.ttf")}


def _capture(
    city: str, country: str, *, fonts: dict[str, str] | None = None, size: tuple[float, float] = (12.0, 16.0), dpi: int = 100,
    point: tuple[float, float] = POINT, extra: Callable[[Axes], None] | None = None,
) -> native_poster.Capture:
    """The capture of a poster figure with its texts only (as render.poster draws them)."""
    theme = theme_lib.load_theme("noir")
    fig, ax = poster._new_figure(theme, size[0], size[1], _no_gid)
    native = native_poster.NativeMap("unused.mtpb")
    texts = text._add_text_artists(ax, theme, point, city, country, fonts, min(size) / 12.0, _no_gid)
    texts.append(text._add_attribution_artist(ax, theme, None, _no_gid))
    for role, artist in texts:
        native.add_text(artist, role)
    if extra is not None:
        extra(ax)
    return native_poster.capture(fig, theme["bg"], dpi, native)


def _text_records(extras: bytes) -> list[bytes]:
    _, records = capture_template._records(extras)
    return [extras[r.start:r.end] for r in records if r.tag == capture_template.TAG_TEXT]


def _context(capture: native_poster.Capture) -> TextContext:
    assert capture.text_context is not None
    return capture.text_context


def _slot(context: TextContext, index: int) -> TextSlot:
    slot = context.slots[index]
    assert slot is not None
    return slot


@pytest.fixture(autouse=True)
def _fresh_model() -> Iterator[None]:
    """Each test loads the extension and makes its fonts again (a test may fake the extension)."""
    text_model._freetype.cache_clear()
    text_model._cached_font.cache_clear()
    yield
    text_model._freetype.cache_clear()
    text_model._cached_font.cache_clear()


# --- Corpus: the model against matplotlib, byte for byte -----------------------------------------


@pytest.mark.filterwarnings("ignore:Glyph .* missing from font")
@pytest.mark.parametrize("fonts", [None, "dejavu"], ids=["roboto", "dejavu"])
@pytest.mark.parametrize(("city", "country"), CORPUS)
def test_model_makes_every_text_record_of_the_capture(city: str, country: str, fonts: str | None) -> None:
    capture = _capture(city, country, fonts=_dejavu() if fonts else None)
    context = _context(capture)
    roles = [slot.role if slot else None for slot in context.slots]
    assert roles == [r for r in POSTER_ROLES if r != text_content.ROLE_COUNTRY or country]
    check = text_model.self_check(capture.extras, context)
    assert check.ok, check
    assert len(check.identical) == len(roles)


@pytest.mark.filterwarnings("ignore:Glyph .* missing from font")
@pytest.mark.parametrize(("size", "dpi"), [((3.0, 4.0), 100), ((12.0, 16.0), 300), ((8.5, 11.0), 150)])
@pytest.mark.parametrize("point", [POINT, (-33.25, 151.125), (0.0, 0.0)])
def test_model_matches_at_other_sizes_dpis_and_points(size: tuple[float, float], dpi: int, point: tuple[float, float]) -> None:
    capture = _capture("Žlúťoučký 架空", "Testland", size=size, dpi=dpi, point=point)
    check = text_model.self_check(capture.extras, _context(capture))
    assert check.ok, check


def test_model_lays_out_new_strings_from_another_capture_context() -> None:
    """The slots of one capture (anchor, fonts, color) give the records of other strings on the same canvas."""
    base = _capture(*DEFAULT_TEXTS)
    context = _context(base)
    for city, country in (("Exampleville", "Freedonia"), ("Sector 7G 2049", "Ñandúlândia")):
        other = _capture(city, country)
        assert (other.width, other.height) == (base.width, base.height)
        wanted = [
            (text_content.city_text(city), text_content.city_font_size(city, 1.0)),
            (text_content.country_text(country), text_content.country_font_size(1.0)),
            (text_content.coordinates_text(POINT), text_content.coordinates_font_size(1.0)),
            (text_content.attribution_text(None), float(text_content.ATTRIBUTION_SIZE)),
        ]
        made = [text_model.text_record(context, _slot(context, i), s, size) for i, (s, size) in enumerate(wanted)]
        assert made == _text_records(other.extras)


@pytest.mark.parametrize("va", ["baseline", "bottom", "top", "center", "center_baseline"])
@pytest.mark.parametrize("ha", ["left", "center", "right"])
def test_model_covers_every_alignment_of_one_line(ha: str, va: str) -> None:
    def aligned(ax: Axes) -> None:
        ax.text(0.3, 0.6, "Agjy Ålign", transform=ax.transAxes, ha=ha, va=va, fontsize=17.5, color="#abcdef", alpha=0.25)

    capture = _capture(*DEFAULT_TEXTS, extra=aligned)
    context = _context(capture)
    # Drawn first (zorder): a text that is not a poster text has no role.
    assert [slot.role if slot else "?" for slot in context.slots] == [None, *POSTER_ROLES]
    check = text_model.self_check(capture.extras, context)
    assert check.ok, check


def test_model_covers_text_without_antialiasing() -> None:
    def aliased(ax: Axes) -> None:
        ax.text(0.5, 0.5, "Monochrome Glyphs", transform=ax.transAxes, antialiased=False, fontsize=13)

    capture = _capture(*DEFAULT_TEXTS, extra=aliased)
    context = _context(capture)
    assert not _slot(context, 0).antialiased
    assert text_model.self_check(capture.extras, context).ok


@pytest.mark.filterwarnings("ignore:Glyph .* missing from font")
@pytest.mark.filterwarnings("ignore::matplotlib.MatplotlibDeprecationWarning")
@pytest.mark.parametrize(
    "rc",
    [
        {"text.hinting": "no_hinting"},
        {"text.hinting": "force_autohint"},
        {"text.hinting": "native"},
        {"text.kerning_factor": 6},
        {"font.enable_last_resort": False},
    ],
    ids=["no_hinting", "force_autohint", "native", "kerning_factor", "no_last_resort"],
)
def test_model_follows_the_recorded_rcparams(rc: dict[RcKeyType, Any]) -> None:
    with mpl.rc_context(rc):
        capture = _capture("Qx 架空", "Testland")
    # The rcParams are back to their defaults here: the model reads the recorded ones only.
    check = text_model.self_check(capture.extras, _context(capture))
    assert check.ok, check


# --- Fallbacks: None, the caller draws with matplotlib ---------------------------------------


@pytest.fixture(scope="module")
def default_capture() -> native_poster.Capture:
    return _capture(*DEFAULT_TEXTS)


@pytest.mark.parametrize(
    "s", ["", "Cost $5 and $6", "A lone $ sign", "Two\nlines"], ids=["empty", "mathtext", "dollar", "multi-line"]
)
def test_text_outside_the_model_has_no_record(default_capture: native_poster.Capture, s: str) -> None:
    context = _context(default_capture)
    slot = _slot(context, 0)
    assert text_model.unsupported(context, slot, s) is not None
    assert text_model.text_record(context, slot, s, slot.size_pt) is None


@pytest.mark.parametrize(
    "change",
    [
        {"rotation": 30.0},
        {"rotation_mode": "anchor"},
        {"usetex": True},
        {"linespacing": 1.2},
        {"wrap": True},
        {"path_effects": True},
        {"bbox_patch": True},
        {"shaping": True},
        {"ha": "middle"},
        {"va": "nowhere"},
        {"fonts": ()},
        {"anchor": (float("nan"), 10.0)},
    ],
)
def test_text_style_outside_the_model_has_no_record(default_capture: native_poster.Capture, change: dict[str, Any]) -> None:
    context = _context(default_capture)
    slot = dataclasses.replace(_slot(context, 0), **change)
    assert text_model.text_record(context, slot, slot.text, slot.size_pt) is None


@pytest.mark.parametrize(
    "change",
    [{"load_flags": None}, {"hinting_factor": 4}, {"font_height_metrics": True}],
    ids=["unknown_hinting", "hinting_factor", "font_height_metrics"],
)
def test_rcparams_outside_the_model_give_no_record(default_capture: native_poster.Capture, change: dict[str, Any]) -> None:
    context = dataclasses.replace(_context(default_capture), **change)
    slot = _slot(context, 0)
    assert text_model.text_record(context, slot, slot.text, slot.size_pt) is None
    assert not text_model.self_check(default_capture.extras, context).ok


@pytest.mark.filterwarnings("ignore::matplotlib.MatplotlibDeprecationWarning")
def test_a_set_hinting_factor_is_recorded_and_refused() -> None:
    with mpl.rc_context({"text.hinting_factor": 4}):
        capture = _capture(*DEFAULT_TEXTS)
    context = _context(capture)
    assert context.hinting_factor == 4
    assert not text_model.self_check(capture.extras, context).ok


def test_unknown_hinting_value_records_no_load_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    def unknown() -> object:
        raise KeyError("text.hinting")

    # The capture's backend_agg only: matplotlib's own drawing still reads its flags.
    monkeypatch.setattr(native_poster, "backend_agg", types.SimpleNamespace(get_hinting_flag=unknown))
    capture = _capture(*DEFAULT_TEXTS)
    context = _context(capture)
    assert context.load_flags is None
    assert not text_model.self_check(capture.extras, context).ok


def test_missing_extension_gives_no_record(default_capture: native_poster.Capture, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(text_model, "_load_ft2font", lambda: None)
    context = _context(default_capture)
    slot = _slot(context, 0)
    assert text_model.text_record(context, slot, slot.text, slot.size_pt) is None
    assert not text_model.self_check(default_capture.extras, context).ok


def test_extension_without_the_api_used_gives_no_record(default_capture: native_poster.Capture,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    class OldFont:
        def clear(self) -> None: ...

    old = types.ModuleType("matplotlib.ft2font")
    for name, value in (("FT2Font", OldFont), ("LoadFlags", int), ("RenderMode", types.SimpleNamespace(NORMAL=0, MONO=2))):
        setattr(old, name, value)
    monkeypatch.setattr(text_model, "_load_ft2font", lambda: old)
    context = _context(default_capture)
    slot = _slot(context, 0)
    assert text_model.text_record(context, slot, slot.text, slot.size_pt) is None


def test_an_error_gives_no_record(default_capture: native_poster.Capture, tmp_path: Path) -> None:
    context = _context(default_capture)
    slot = dataclasses.replace(_slot(context, 0), fonts=((str(tmp_path / "missing.ttf"), 0),))
    assert text_model.text_record(context, slot, slot.text, slot.size_pt) is None


def test_unreadable_text_context_leaves_the_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    """A text whose context cannot be read has a None slot; the capture and its records are unchanged."""
    reference = _capture(*DEFAULT_TEXTS)

    def broken(_prop: object) -> list[str]:
        raise RuntimeError("font lookup changed")

    # The capture's font manager only: matplotlib's own drawing still finds its fonts.
    monkeypatch.setattr(native_poster, "fontManager", types.SimpleNamespace(_find_fonts_by_props=broken))
    capture = _capture(*DEFAULT_TEXTS)
    assert capture.extras == reference.extras
    context = _context(capture)
    assert context.slots == (None,) * 4
    check = text_model.self_check(capture.extras, context)
    assert check.identical == (False,) * 4 and not check.ok


def test_self_check_reports_a_capture_it_cannot_compare(default_capture: native_poster.Capture) -> None:
    context = _context(default_capture)
    assert text_model.self_check(b"not a scene", context).reason is not None
    fewer = dataclasses.replace(context, slots=context.slots[:-1])
    check = text_model.self_check(default_capture.extras, fewer)
    assert check.reason is not None and not check.ok
    assert not text_model.SelfCheck(()).ok


# --- Context JSON -----------------------------------------------------------------------------


def test_context_round_trips_through_json(default_capture: native_poster.Capture) -> None:
    context = _context(default_capture)
    data = json.loads(json.dumps(context.to_json()))
    assert TextContext.from_json(data) == context


@pytest.mark.parametrize(
    "damage",
    [
        lambda d: d.pop("dpi"),
        lambda d: d.update(height="1200"),
        lambda d: d.update(flipy=1),
        lambda d: d.update(slots=[{"role": "city"}]),
        lambda d: d["slots"][0].update(color=[1.0, 0.0, 0.0]),
        lambda d: d["slots"][0].update(fonts=[["a.ttf", "0"]]),
        lambda d: d["slots"][0].update(size_pt=True),
    ],
)
def test_context_json_of_another_shape_is_refused(default_capture: native_poster.Capture,
                                                  damage: Callable[[dict[str, object]], object]) -> None:
    data = json.loads(json.dumps(_context(default_capture).to_json()))
    damage(data)
    with pytest.raises(ValueError, match="not a text context"):
        TextContext.from_json(data)


# --- Without the matplotlib package ------------------------------------------------------------

_WITHOUT_MATPLOTLIB = """
import json, sys
from maptoposter.render import text_model
context = text_model.TextContext.from_json(json.load(open(sys.argv[1])))
extras = open(sys.argv[2], "rb").read()
check = text_model.self_check(extras, context)
assert check.ok, check
assert not [m for m in sys.modules if m == "matplotlib" or m.startswith("matplotlib.")], "matplotlib was imported"
# matplotlib imported after the extension was loaded on its own still draws.
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
fig = Figure()
FigureCanvasAgg(fig)
fig.text(0.5, 0.5, "Qx 架空")
fig.canvas.draw()
print("ok")
"""


@pytest.mark.filterwarnings("ignore:Glyph .* missing from font")
def test_model_runs_without_importing_matplotlib(tmp_path: Path) -> None:
    capture = _capture("Qx 架空市", "Ñandúlândia")
    context_file, extras_file = tmp_path / "context.json", tmp_path / "extras.bin"
    context_file.write_text(json.dumps(_context(capture).to_json()))
    extras_file.write_bytes(capture.extras)
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    result = subprocess.run(
        [sys.executable, "-c", _WITHOUT_MATPLOTLIB, str(context_file), str(extras_file)],
        check=False, capture_output=True, text=True, cwd=REPO_ROOT, env=env, timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"
