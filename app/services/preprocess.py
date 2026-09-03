from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore[assignment]

#: Smallest acceptable longest-edge; smaller receipts are upscaled.
TARGET_LONGEST = 900
MAX_UPSCALE = 3.0

#: Below this skew (degrees) the image is left as-is.
MIN_SKEW_ANGLE = 0.5

#: Fraction of image that must be non-white to keep it as-is.
MIN_CONTENT_FRACTION = 0.15


def _trim_white_borders(image: np.ndarray, margin: int = 10) -> np.ndarray:
    """Crop away uniform white / near-white borders."""
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if len(image.shape) == 3 else image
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
    return cv2.warpPerspective(image, matrix, (max_width, max_height))


def _detect_and_warp_quadrilateral(image: np.ndarray) -> tuple[np.ndarray, bool]:
    """Detect largest 4-sided document contour and apply homography transformation."""
    if cv2 is None:
        return image, False

    height, width = image.shape[:2]
    img_area = height * width
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if len(image.shape) == 3 else image
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 75, 200)

    contours, _ = cv2.findContours(
        edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    for c in contours:
        area = cv2.contourArea(c)
        if area < 0.25 * img_area:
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
    """Estimated skew (degrees) of the text lines in an image."""
    if cv2 is None:
        return 0.0
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if len(image.shape) == 3 else image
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
        if abs(angle) < 20:  # keep near-horizontal text lines only
            angles.append(angle)
    if not angles:
        return 0.0

    skew = float(np.median(angles))
    return skew if abs(skew) >= MIN_SKEW_ANGLE else 0.0


def _rotate(image: np.ndarray, angle: float) -> np.ndarray:
    """Rotate image by angle (degrees) around its center."""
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


# -- Advanced Paper Preprocessing Pipeline Steps ------------------------------

def apply_clahe_contrast(gray: np.ndarray, clip_limit: float = 2.5) -> np.ndarray:
    """Step 4: Contrast Limited Adaptive Histogram Equalization (CLAHE).
    Recovers faded thermal receipts and balances harsh shadows across regions.
    """
    if cv2 is None:
        return gray
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    return clahe.apply(gray)


def apply_denoise(gray: np.ndarray) -> np.ndarray:
    """Step 3: Edge-preserving Denoising (Bilateral Filter / Fast NLM).
    Removes sensor noise and thermal printer grain without blurring Khmer strokes.
    """
    if cv2 is None:
        return gray
    # Bilateral filter preserves sharp character edges while flattening background grain
    return cv2.bilateralFilter(gray, d=7, sigmaColor=50, sigmaSpace=50)


def apply_unsharp_mask(image: np.ndarray, strength: float = 1.3) -> np.ndarray:
    """Step 7: Unsharp Masking for crisp character stroke edges."""
    if cv2 is None:
        return image
    gaussian = cv2.GaussianBlur(image, (0, 0), sigmaX=2.0)
    sharpened = cv2.addWeighted(image, 1.0 + strength, gaussian, -strength, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def restore_thermal_strokes(gray: np.ndarray) -> np.ndarray:
    """Step 6: Directional morphological stroke bridging for thermal paper.
    Connects faint horizontal print-head gaps and broken Khmer character strokes.
    """
    if cv2 is None:
        return gray
    # Small 2x2 elliptical kernel closes micro-gaps without dilating background noise
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    return cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)


def enhance_crop_for_ocr(crop: Image.Image) -> Image.Image:
    """Prepare individual text crop for OCR:
    Preserves natural stroke antialiasing while mildly stabilizing extreme contrast
    and healing thermal printer dropouts.
    """
    if cv2 is None:
        return crop.convert("RGB")

    arr = np.asarray(crop.convert("RGB"))
    # If crop is extremely low-contrast (faded thermal receipt), gently balance it
    if len(arr.shape) == 3:
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        if gray.std() < 35.0:  # low contrast signature
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
            enhanced_gray = clahe.apply(gray)
            enhanced_gray = restore_thermal_strokes(enhanced_gray)
            return Image.fromarray(cv2.cvtColor(enhanced_gray, cv2.COLOR_GRAY2RGB))

    return Image.fromarray(arr)


def preprocess(image: Image.Image) -> tuple[Image.Image, dict]:
    """Execute complete Document Image Preprocessing Pipeline.

    Returns ``(processed_image, meta)`` where ``meta`` records applied transformations.
    """
    meta = {
        "perspective_warped": False,
        "deskew_angle": 0.0,
        "scale": 1.0,
        "clahe_enhanced": True,
        "denoised": True,
        "trimmed": False,
    }
    array = np.asarray(image.convert("RGB"))

    if cv2 is not None:
        # Step 1: Quadrilateral perspective homography warp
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

        # Step 3: Trim uniform white/background borders
        if not warped_ok:
            array = _trim_white_borders(array)
            if (
                array.shape[0] != height_before_warp
                or array.shape[1] != width_before_warp
            ):
                meta["trimmed"] = True

        # Step 4: Rescale small images to standard target size
        height, width = array.shape[:2]
        longest = max(height, width)
        if longest < TARGET_LONGEST:
            scale = min(TARGET_LONGEST / longest, MAX_UPSCALE)
            array = cv2.resize(
                array, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
            )
            meta["scale"] = round(scale, 3)

        # Step 5: CLAHE Local Contrast Enhancement + Denoise on full document
        # Convert to LAB color space to equalize Luminance channel (L) without distorting colors
        lab = cv2.cvtColor(array, cv2.COLOR_RGB2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_enhanced = clahe.apply(l_channel)
        l_denoised = cv2.bilateralFilter(l_enhanced, d=5, sigmaColor=35, sigmaSpace=35)
        lab_merged = cv2.merge((l_denoised, a_channel, b_channel))
        array = cv2.cvtColor(lab_merged, cv2.COLOR_LAB2RGB)

    processed = Image.fromarray(array)
    return processed, meta
