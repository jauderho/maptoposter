"""Script standards from the project guidelines, as checks.

Every script in scripts/ (and maptoposter-rs/export_layout.py):
- opens with a header (module docstring or comment block) that has a usage
  section and names every CLI switch the script defines;
- Python: defines --dryrun and --verbose;
- Python that does not import maptoposter (a standalone script) has a PEP 723
  block with requires-python;
- shell: runs with `set -euo pipefail`.
"""

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PY_SCRIPTS = sorted((ROOT / "scripts").glob("*.py")) + [ROOT / "maptoposter-rs" / "export_layout.py"]
SH_SCRIPTS = sorted((ROOT / "scripts").glob("*.sh"))


def _switches(tree: ast.Module) -> list[str]:
    """The option strings (starting with '-') of every add_argument call."""
    return [
        arg.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument"
        for arg in node.args
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("-")
    ]


@pytest.mark.parametrize("path", PY_SCRIPTS, ids=lambda p: p.name)
def test_python_script_header_documents_every_switch(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    doc = ast.get_docstring(tree) or ""
    assert "usage" in doc.lower(), f"{path.name}: module docstring has no usage section"
    switches = _switches(tree)
    assert {"--dryrun", "--verbose"} <= set(switches), f"{path.name}: needs --dryrun and --verbose"
    missing = [s for s in switches if s not in doc]
    assert not missing, f"{path.name}: switches not in the docstring: {missing}"


def _imports_maptoposter(tree: ast.Module) -> bool:
    """True for an import of maptoposter, also through importlib.import_module("maptoposter...")."""
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
            func = node.func
            if (func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")) == "import_module":
                names = [str(node.args[0].value)]
        if any(name.split(".")[0] == "maptoposter" for name in names):
            return True
    return False


@pytest.mark.parametrize("path", PY_SCRIPTS, ids=lambda p: p.name)
def test_standalone_python_script_has_pep723_block(path: Path) -> None:
    source = path.read_text(encoding="utf-8")
    if _imports_maptoposter(ast.parse(source)):
        return  # a project script: runs in the project environment
    block = re.search(r"^# /// script\n(.*?)^# ///$", source, re.MULTILINE | re.DOTALL)
    assert block, f"{path.name}: standalone script without a PEP 723 block"
    assert "requires-python" in block.group(1), f"{path.name}: PEP 723 block without requires-python"


@pytest.mark.parametrize("path", SH_SCRIPTS, ids=lambda p: p.name)
def test_shell_script_header_and_strict_mode(path: Path) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    header = "\n".join(line for line in lines[1:] if line.startswith("#"))
    assert "usage" in header.lower(), f"{path.name}: header comment has no usage section"
    assert "set -euo pipefail" in lines, f"{path.name}: no `set -euo pipefail`"
