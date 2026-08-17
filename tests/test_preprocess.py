"""Tests for pre-inference image preprocessing (preprocess.py).

Synthetic images only — no model, no real receipts needed.
"""

import numpy as np
from PIL import Image

from app.services.preprocess import _text_angle, preprocess


def _text_block(width=800, height=300) -> np.ndarray:
    """White image with dark horizontal bands, like printed text lines."""
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    for y in range(40, height, 40):
        image[y : y + 18, 30 : width - 30] = (40, 40, 40)
    return image


def _rotate(array: np.ndarray, degrees: float) -> np.ndarray:
    return np.asarray(
        Image.fromarray(array).rotate(degrees, expand=False, fillcolor=255)
    )


def test_deskew_corrects_rotated_text():
    """After preprocess, a rotated receipt has ~0 residual skew."""
    for applied in (3, -3, 8, -8, 15):
        rotated = _rotate(_text_block(), applied)
        corrected, meta = preprocess(Image.fromarray(rotated))
        residual = abs(_text_angle(np.asarray(corrected)))
        assert residual < 1.5, (
            f"applied {applied}° → residual {residual}°"
        )
        assert meta["deskew_angle"] != 0.0


def test_straight_image_is_left_alone():
    image, meta = preprocess(Image.fromarray(_text_block()))
    assert meta["deskew_angle"] == 0.0


def test_small_receipt_is_upscaled():
    small = _text_block(width=300, height=120)
    processed, meta = preprocess(Image.fromarray(small))
    assert meta["scale"] > 1.0
    assert max(processed.size) >= 900


def test_large_image_not_upscaled():
    large = _text_block(width=1600, height=1200)
    _, meta = preprocess(Image.fromarray(large))
    assert meta["scale"] == 1.0


def test_no_text_no_skew():
    blank = np.full((200, 400, 3), 255, dtype=np.uint8)
    assert _text_angle(blank) == 0.0
