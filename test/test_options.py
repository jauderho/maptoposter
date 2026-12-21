"""RenderOptions: frozen, and pickled by reference for the --all-themes process pool."""

import dataclasses
import pickle

import numpy as np
import pytest

from maptoposter import layers as layers_lib
from maptoposter.options import RenderOptions


def _options() -> RenderOptions:
    return RenderOptions(
        (42.36, -71.06), 2666.7, "svg", layers_lib.DEFAULT_LAYERS_CONFIG,
        width=8, height=10, city="Boston", country="USA", display_city="Bôston",
        fonts={"bold": "/fonts/b.ttf"}, road_render="separate", road_twins="keep", no_text=True,
        svg_layers=True, routes=[np.array([[42.36, -71.06], [42.37, -71.05]])], contour_interval=20.0, dpi=150,
    )


def test_render_options_round_trip_through_pickle() -> None:
    options = _options()
    data = pickle.dumps(options)
    restored = pickle.loads(data)

    assert type(restored) is RenderOptions
    assert b"maptoposter.options" in data and b"RenderOptions" in data, "class pickled by reference"
    assert restored.routes is not None and options.routes is not None
    assert len(restored.routes) == 1
    np.testing.assert_array_equal(restored.routes[0], options.routes[0])
    assert dataclasses.replace(restored, routes=None) == dataclasses.replace(options, routes=None)


def test_render_options_is_frozen() -> None:
    options = _options()
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(options, "dpi", 300)  # noqa: B010 - the test checks that assignment fails
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(options, "dpii", 300)  # noqa: B010 - a name that is no field fails too
