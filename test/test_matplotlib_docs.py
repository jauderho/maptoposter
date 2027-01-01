"""maptoposter.render.matplotlib_docs: the matplotlib import without generated docs."""

import json
import subprocess
import sys

CHECK = """
import json, sys
{first}
import maptoposter.render.poster
import matplotlib.artist, matplotlib.lines
from matplotlib.lines import Line2D
print(json.dumps({{
    "set_doc": "Properties:" in (Line2D.set.__doc__ or ""),
    "kwdoc": "linewidth" in matplotlib.artist.kwdoc(Line2D),
    "set": Line2D([0], [0]).set(linewidth=3) is not None,
}}))
"""


def _run(first: str = "") -> dict[str, bool]:
    result = subprocess.run(
        [sys.executable, "-c", CHECK.format(first=first)], capture_output=True, text=True, timeout=300, check=False
    )
    assert result.returncode == 0, result.stderr
    out: dict[str, bool] = json.loads(result.stdout)
    return out


def test_import_makes_no_property_docs_and_puts_kwdoc_back() -> None:
    assert _run() == {"set_doc": False, "kwdoc": True, "set": True}


def test_no_change_when_the_figure_module_is_already_imported() -> None:
    assert _run("import matplotlib.figure") == {"set_doc": True, "kwdoc": True, "set": True}


def test_no_error_when_matplotlib_has_no_kwdoc() -> None:
    code = (
        "import matplotlib.artist as a, sys; del a.kwdoc\n"
        "import maptoposter.render.matplotlib_docs\n"
        "assert not hasattr(a, 'kwdoc') and 'matplotlib.figure' not in sys.modules\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, check=False)
    assert result.returncode == 0, result.stderr
