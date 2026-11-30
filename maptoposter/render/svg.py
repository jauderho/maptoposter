"""
--svg-layers post-processing: turns the labelled groups of a saved SVG file
into Inkscape layers. Imported by render_poster only with --svg-layers.
"""

import io
import os
import threading
from collections.abc import Mapping
from pathlib import Path

lazy import xml.etree.ElementTree as ET

from maptoposter.config import FILE_ENCODING

_SVG_NS = "http://www.w3.org/2000/svg"
_INKSCAPE_NS = "http://www.inkscape.org/namespaces/inkscape"


def _add_svg_layers(svg_file: str, labels: Mapping[str, str]) -> None:
    """
    Make the labelled groups of a saved SVG file Inkscape layers (--svg-layers).

    Matplotlib writes an artist's gid as the id of its <g>. Each <g> with an id
    in labels gets inkscape:groupmode="layer" and inkscape:label. An image
    keeps its gid on the <image> element: its clip group (a <g> with no id and
    only the image) becomes the layer, or a new <g> is put around the image;
    the image id gets an "-image" suffix. Everything else stays as matplotlib
    wrote it (same prefixes, XML declaration and DOCTYPE). Only for our own
    (trusted) SVG output. Atomic: written to a temporary file, then os.replace.

    Args:
        svg_file: SVG file written by fig.savefig(format="svg").
        labels: Layer label by group id.
    """
    path = Path(svg_file)
    text = path.read_text(encoding=FILE_ENCODING)
    for _event, (prefix, uri) in ET.iterparse(io.StringIO(text), events=("start-ns",)):
        ET.register_namespace(prefix, uri)
    ET.register_namespace("inkscape", _INKSCAPE_NS)
    root = ET.fromstring(text)
    group_tag = f"{{{_SVG_NS}}}g"
    layers: list[ET.Element] = []
    for parent in list(root.iter()):
        for index, child in enumerate(parent):
            gid = child.get("id", "")
            if gid not in labels:
                continue
            if child.tag == group_tag:
                layers.append(child)
                continue
            child.set("id", f"{gid}-image")
            if parent.tag == group_tag and parent.get("id") is None and len(parent) == 1:
                layer = parent
            else:
                layer = ET.Element(group_tag)
                layer.tail = child.tail
                parent[index] = layer
                layer.append(child)
            layer.set("id", gid)
            layers.append(layer)
    for layer in layers:
        layer.set(f"{{{_INKSCAPE_NS}}}groupmode", "layer")
        layer.set(f"{{{_INKSCAPE_NS}}}label", labels[layer.get("id", "")])
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(text[: text.index("<svg")] + ET.tostring(root, encoding="unicode") + "\n", encoding=FILE_ENCODING)
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
