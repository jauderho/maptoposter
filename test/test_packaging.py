"""Offline tests for the wheel layout in pyproject.toml and for resource lookup.

Building the wheel needs the hatchling build backend from the network, so
these tests check the configuration that decides the wheel's contents.
"""

import tomllib
from pathlib import Path
from typing import cast

import pytest

from maptoposter import cli
from maptoposter import fonts as fm

REPO_ROOT = Path(__file__).resolve().parent.parent


def _hatch_wheel() -> dict[str, object]:
    with (REPO_ROOT / "pyproject.toml").open("rb") as f:
        pyproject = tomllib.load(f)
    return cast(dict[str, object], pyproject["tool"]["hatch"]["build"]["targets"]["wheel"])


def _hatch_sdist() -> dict[str, list[str]]:
    with (REPO_ROOT / "pyproject.toml").open("rb") as f:
        pyproject = tomllib.load(f)
    return cast(dict[str, list[str]], pyproject["tool"]["hatch"]["build"]["targets"]["sdist"])


def test_wheel_holds_only_the_package() -> None:
    """The wheel holds the maptoposter package and no top-level module; the sdist keeps the shim."""
    assert cast(list[str], _hatch_wheel()["only-include"]) == ["maptoposter"]
    assert (REPO_ROOT / "maptoposter" / "__init__.py").is_file()
    assert "create_map_poster.py" in _hatch_sdist()["only-include"]
    assert (REPO_ROOT / "create_map_poster.py").is_file()


def test_wheel_bundles_resources_where_resource_path_looks() -> None:
    force_include = cast(dict[str, str], _hatch_wheel()["force-include"])
    bundled = Path(fm.BUNDLED_DATA_DIR.name)
    for source, target in force_include.items():
        assert (REPO_ROOT / source).exists(), source
        assert Path(target) == bundled / source
    sources = set(force_include)
    assert {"themes", "layers.json"} <= sources
    # The default fonts load_fonts falls back to.
    assert {f"fonts/Roboto-{w}.ttf" for w in ("Bold", "Regular", "Light")} <= sources


def test_entry_point_is_main() -> None:
    with (REPO_ROOT / "pyproject.toml").open("rb") as f:
        scripts = tomllib.load(f)["project"]["scripts"]
    assert scripts == {"maptoposter": "maptoposter.cli:main"}
    assert callable(cli.main)


@pytest.fixture
def dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path]:
    """(working directory, module directory, bundled data directory), all empty."""
    cwd, module, bundled = tmp_path / "cwd", tmp_path / "module", tmp_path / "module" / "maptoposter_data"
    for d in (cwd, bundled):
        d.mkdir(parents=True)
    monkeypatch.chdir(cwd)
    monkeypatch.setattr(fm, "_ROOT_DIR", module)
    monkeypatch.setattr(fm, "BUNDLED_DATA_DIR", bundled)
    return cwd, module, bundled


def test_resource_path_prefers_working_directory(dirs: tuple[Path, Path, Path]) -> None:
    for d in dirs:
        (d / "themes").mkdir()
    assert fm.resource_path("themes") == "themes"


def test_resource_path_then_module_directory(dirs: tuple[Path, Path, Path]) -> None:
    _cwd, module, bundled = dirs
    (module / "layers.json").write_text("{}")
    (bundled / "layers.json").write_text("{}")
    assert fm.resource_path("layers.json") == str(module / "layers.json")


def test_resource_path_then_bundled_data(dirs: tuple[Path, Path, Path]) -> None:
    _cwd, _module, bundled = dirs
    (bundled / "fonts").mkdir()
    assert fm.resource_path("fonts") == str(bundled / "fonts")


def test_resource_path_missing_everywhere_is_working_directory(dirs: tuple[Path, Path, Path]) -> None:
    assert fm.resource_path("themes") == "themes"
