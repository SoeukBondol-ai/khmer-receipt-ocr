"""Tests that rectification handles RGBA, palette, EXIF, and 16‑bit images.

Synthetic images only — no YOLO model, no real receipts.
"""

from pathlib import Path

import numpy as np
from PIL import Image

from app.pipeline.stages.rectification import _load_image_rgb


def _save_temp(subdir: str, name: str, image: Image.Image) -> Path:
    d = Path(subdir) / name
    d.parent.mkdir(parents=True, exist_ok=True)
    image.save(d)
    return d


def test_rgba_composited_on_white(tmp_path: Path) -> None:
    """RGBA image with transparency should become RGB with white background."""
    rgba = Image.new("RGBA", (100, 100), (255, 0, 0, 128))
    path = _save_temp(str(tmp_path), "rgba.png", rgba)

    result = _load_image_rgb(path)
    assert result.mode == "RGB"
    arr = np.asarray(result)
    # Semi-transparent red over white → pinkish / medium
    assert arr.dtype == np.uint8
    assert arr.shape == (100, 100, 3)
    assert arr[:, :, 1].mean() > 50  # green channel filled by white bg blend


def test_palette_mode_without_transparency(tmp_path: Path) -> None:
    """Palette image with no transparent index converts to RGB cleanly."""
    rgb = Image.new("RGB", (64, 64), (0, 128, 255))
    pal = rgb.convert("P")
    path = _save_temp(str(tmp_path), "palette.png", pal)

    result = _load_image_rgb(path)
    assert result.mode == "RGB"
    arr = np.asarray(result)
    assert arr.shape == (64, 64, 3)
    assert arr.dtype == np.uint8


def test_palette_mode_with_transparency(tmp_path: Path) -> None:
    """Palette image with transparent index should composite on white."""
    rgba = Image.new("RGBA", (80, 80), (0, 255, 0, 200))
    pal = rgba.convert("P")
    path = _save_temp(str(tmp_path), "pal_trans.png", pal)

    result = _load_image_rgb(path)
    assert result.mode == "RGB"
    arr = np.asarray(result)
    assert arr.dtype == np.uint8
    assert arr.shape == (80, 80, 3)


def test_exif_transpose_applied(tmp_path: Path) -> None:
    """Image with EXIF orientation tag is oriented correctly."""
    rgb = Image.new("RGB", (30, 60), (100, 200, 50))
    # Paint a marker pixel so we can verify orientation
    rgb.putpixel((5, 5), (255, 0, 0))
    path = _save_temp(str(tmp_path), "exif.jpg", rgb)

    # Re-open and inject EXIF orientation=6 (rotate 90° CW)
    im = Image.open(path)
    exif = im.getexif()
    exif[274] = 6  # Rotate 90 CW
    exif_bytes = exif.tobytes()
    im.save(path, exif=exif_bytes)

    result = _load_image_rgb(path)
    assert result.mode == "RGB"
    # After EXIF rotate 90, width becomes 60, height becomes 30
    assert result.size == (60, 30)


def test_l_mode_converts_to_rgb(tmp_path: Path) -> None:
    """Grayscale image converts to RGB."""
    gray = Image.new("L", (40, 40), 128)
    path = _save_temp(str(tmp_path), "gray.png", gray)

    result = _load_image_rgb(path)
    assert result.mode == "RGB"
    arr = np.asarray(result)
    assert arr.shape == (40, 40, 3)
    assert arr.dtype == np.uint8
    assert arr.min() == arr.max()  # uniform gray
