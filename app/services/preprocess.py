"""Pre-inference image preparation: deskew, upscale, contrast boost.

Receipts photographed on phones are often tilted and low-contrast; feeding
the raw photo to YOLO degrades detection and OCR. ``preprocess`` straightens
and enhances the image *before* detection, so the model sees clean text. All
downstream crops (OCR) are taken from the same processed image, so bounding
boxes stay consistent.

The transformation is gentle and skippable: near-vertical text and already
high-contrast scans pass through nearly unchanged (``meta`` records what was
actually done).
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps

try:
    import cv2
except ImportError:  # opencv is optional for pure-PIL environments
    cv2 = None  # type: ignore[assignment]

#: Smallest acceptable longest-edge; smaller receipts are upscaled.
TARGET_LONGEST = 900
MAX_UPSCALE = 3.0

#: Below this skew (degrees) the image is left as-is.
MIN_SKEW_ANGLE = 0.5

#: Gray-level std below which the image is considered low-contrast.
LOW_CONTRAST_STD = 50

def _text_angle(image: np.ndarray) -> float:
    """Estimated skew (degrees) of the text lines in an RGB image.

    Uses Hough line detection on the text baselines and returns the median
    near-horizontal line angle (positive = tilted counter-clockwise).
    Returns 0.0 when no text lines are found or the image is straight.
    """
    if cv2 is None:
        return 0.0
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=60,
        minLineLength=max(30, gray.shape[1] // 4),
        maxLineGap=10,
    )
    if lines is None or len(lines) == 0:
        return 0.0

    angles: list[float] = []
    for line in lines:
        x1, y1, x2, y2 = (int(v) for v in np.asarray(line).reshape(-1))
        angle = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        if angle > 45:
            angle -= 90
        elif angle < -45:
            angle += 90
        if abs(angle) < 15:  # keep near-horizontal (text) lines only
            angles.append(angle)
    if not angles:
        return 0.0

    skew = float(np.median(angles))
    return skew if abs(skew) >= MIN_SKEW_ANGLE else 0.0


def _rotate(image: np.ndarray, angle: float) -> np.ndarray:
    height, width = image.shape[:2]
    center = (width // 2, height // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def preprocess(image: Image.Image) -> tuple[Image.Image, dict]:
    """Deskew + upscale small receipts + gentle contrast boost.

    Returns ``(processed_image, meta)`` where ``meta`` records the applied
    transformations (deskew_angle, scale, contrast).
    """
    meta = {"deskew_angle": 0.0, "scale": 1.0, "contrast": False}
    array = np.asarray(image.convert("RGB"))

    if cv2 is not None:
        angle = _text_angle(array)
        if angle:
            array = _rotate(array, angle)  # undo the detected skew
            meta["deskew_angle"] = round(angle, 2)

        height, width = array.shape[:2]
        longest = max(height, width)
        if longest < TARGET_LONGEST:
            scale = min(TARGET_LONGEST / longest, MAX_UPSCALE)
            array = cv2.resize(
                array, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
            )
            meta["scale"] = round(scale, 3)

    processed = Image.fromarray(array)

    if cv2 is not None:
        gray = np.asarray(processed.convert("L"))
        if gray.std() < LOW_CONTRAST_STD:
            processed = ImageOps.autocontrast(processed)
            meta["contrast"] = True

    return processed, meta
