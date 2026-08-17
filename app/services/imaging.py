"""Small image helpers shared across services and scripts."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image


def jpeg_bytes(rgb: np.ndarray, quality: int = 90) -> bytes:
    """Encode an RGB image (e.g. ``result.plot()`` output) as JPEG bytes."""
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def blank_image(width: int, height: int) -> np.ndarray:
    """Black RGB canvas, used when the model returns no results at all."""
    return np.zeros((height, width, 3), dtype=np.uint8)
