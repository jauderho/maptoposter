"""Tests for the fidelity metrics of the Rust renderer spike (maptoposter-rs/compare.py)."""

from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from PIL import Image

# maptoposter-rs/ is on the pytest pythonpath (pyproject.toml).
from compare import compare, edge_band, gaussian_kernel, main, ssim


def _image(seed: int = 0) -> NDArray[np.uint8]:
    rng = np.random.default_rng(seed)
    rgb: NDArray[np.uint8] = rng.integers(0, 256, size=(40, 50, 3), dtype=np.uint8)
    return rgb


def test_kernel_is_normalised_and_symmetric() -> None:
    k = gaussian_kernel()
    assert len(k) == 11
    assert k.sum() == pytest.approx(1.0)
    assert np.allclose(k, k[::-1])
    assert k.argmax() == 5


def test_identical_images() -> None:
    a = _image()
    metrics = compare(a, a.copy())
    assert metrics["ssim_y"] == pytest.approx(1.0)
    assert metrics["ssim_rgb_min"] == pytest.approx(1.0)
    assert metrics["max_abs_diff"] == 0
    assert metrics["pct_gt8"] == 0.0
    assert metrics["gt64_off_edge"] == 0


def test_differences_are_counted() -> None:
    a = np.full((30, 30, 3), 100, dtype=np.uint8)
    b = a.copy()
    b[10, 12, 1] = 200  # One pixel, 100 levels, in a flat area: off the edge band.
    b[20, 20, 0] = 105  # Below the > 8 threshold.
    metrics = compare(a, b)
    assert metrics["max_abs_diff"] == 100
    assert metrics["pct_gt8"] == pytest.approx(100 / 900)
    assert metrics["gt64_off_edge"] == 1
    assert metrics["mean_abs_diff"] == pytest.approx(105 / 2700)
    assert metrics["ssim_g"] < 1.0
    assert metrics["ssim_b"] == pytest.approx(1.0)
    assert metrics["ssim_rgb_min"] == metrics["ssim_g"]


def test_ssim_falls_with_noise() -> None:
    # Flat image: the structure term is the noise's. SSIM ~ C2 / (sigma^2 + C2) = 58.5 / 458.5.
    a = np.full((40, 50), 128, dtype=np.float32)
    noise = np.random.default_rng(2).normal(0, 20, a.shape).astype(np.float32)
    assert ssim(a, a + noise) < 0.3


def test_edge_band_marks_both_sides() -> None:
    a = np.zeros((5, 6, 3), dtype=np.uint8)
    a[:, 3:] = 255
    band = edge_band(a)
    assert band[:, 2:4].all()
    assert not band[:, :2].any() and not band[:, 4:].any()


def test_size_mismatch_is_an_error() -> None:
    with pytest.raises(ValueError, match="size differs"):
        compare(_image(), _image()[:-1])


def test_cli_writes_images(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a = np.zeros((600, 700, 3), dtype=np.uint8)
    a[100:400, 200:220] = 255
    b = a.copy()
    b[150, 210] = 0
    Image.fromarray(a).save(tmp_path / "ref.png")
    Image.fromarray(b).save(tmp_path / "cand.png")
    assert main([str(tmp_path / "ref.png"), str(tmp_path / "cand.png"), "--out-dir", str(tmp_path), "--json"]) == 0
    out = capsys.readouterr().out
    assert '"max_abs_diff": 255' in out
    with Image.open(tmp_path / "cand-diff.png") as heat:
        assert heat.size == (700, 600)
    with Image.open(tmp_path / "cand-crop.png") as crop:
        assert crop.size == (3 * 512 * 2, 512 * 2)
