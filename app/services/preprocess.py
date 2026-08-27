"""Pre-inference image preparation: deskew, perspective warp, upscale, contrast boost.

Receipts photographed on phones are often tilted, photographed at side angles, or low-contrast.
``preprocess`` straightens, rectifies perspective (4-point homography transform), and enhances
the image *before* detection, so the model sees clean text.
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

#: Fraction of image that must be non-white to keep it as-is.
#: If less than this, white-border padding is trimmed away.
MIN_CONTENT_FRACTION = 0.15


def _trim_white_borders(image: np.ndarray, margin: int = 10) -> np.ndarray:
    """Crop away uniform white / near-white borders.

    Returns the cropped image, or the original if the content already fills
    most of the frame.
    """
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    content_mask = gray < 240
    y_idx, x_idx = np.where(content_mask)
    if len(y_idx) == 0:
        return image

    y0, y1 = y_idx.min(), y_idx.max()
    x0, x1 = x_idx.min(), x_idx.max()
    h_content = y1 - y0 + 1
    w_content = x1 - x0 + 1
    content_frac = (h_content * w_content) / (height * width)
    if content_frac >= MIN_CONTENT_FRACTION:
        return image

    y0 = max(0, y0 - margin)
    y1 = min(height - 1, y1 + margin)
    x0 = max(0, x0 - margin)
    x1 = min(width - 1, x1 + margin)

    return image[y0 : y1 + 1, x0 : x1 + 1]


def _order_points(pts: np.ndarray) -> np.ndarray:
    """Order points in: top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def _four_point_transform(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Warp quadrilateral region into a top-down flattened rectangle."""
    rect = _order_points(pts)
    (tl, tr, br, bl) = rect

    width_a = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    width_b = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    max_width = max(int(width_a), int(width_b))

    height_a = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    height_b = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    max_height = max(int(height_a), int(height_b))

    dst = np.array(
        [
            [0, 0],
            [max_width - 1, 0],
            [max_width - 1, max_height - 1],
            [0, max_height - 1],
        ],
        dtype="float32",
    )

    matrix = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, matrix, (max_width, max_height))
    return warped


def _detect_and_warp_quadrilateral(image: np.ndarray) -> tuple[np.ndarray, bool]:
    """Detect largest 4-sided document contour and apply homography transformation."""
    if cv2 is None:
        return image, False

    height, width = image.shape[:2]
    img_area = height * width
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 75, 200)

    contours, _ = cv2.findContours(
        edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    for c in contours:
        area = cv2.contourArea(c)
        if area < 0.3 * img_area:
            break

        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)

        if len(approx) == 4:
            pts = approx.reshape(4, 2)
            try:
                warped = _four_point_transform(image, pts)
                return warped, True
            except Exception:
                pass

    return image, False


def _text_angle(image: np.ndarray) -> float:
    """Estimated skew (degrees) of the text lines in an RGB image."""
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
    """Rectify perspective + deskew + upscale small receipts + contrast boost.

    Returns ``(processed_image, meta)`` where ``meta`` records applied transformations.
    """
    meta = {
        "perspective_warped": False,
        "deskew_angle": 0.0,
        "scale": 1.0,
        "contrast": False,
        "trimmed": False,
    }
    array = np.asarray(image.convert("RGB"))

    if cv2 is not None:
        # Step 1: Quadrilateral perspective homography warp if document outline is detected
        height_before_warp = array.shape[0]
        width_before_warp = array.shape[1]
        array, warped_ok = _detect_and_warp_quadrilateral(array)
        meta["perspective_warped"] = warped_ok

        # Step 2: Hough text baseline deskewing fallback
        if not warped_ok:
            angle = _text_angle(array)
            if angle:
                array = _rotate(array, angle)
                meta["deskew_angle"] = round(angle, 2)

        # Step 3: Trim uniform white borders so the receipt fills the frame
        if not warped_ok:
            array = _trim_white_borders(array)
            if (
                array.shape[0] != height_before_warp
                or array.shape[1] != width_before_warp
            ):
                meta["trimmed"] = True

        # Step 4: Rescale small images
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
