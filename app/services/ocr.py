"""OCR backend abstraction with an automatic retry pass.

Wraps NextSpell (Kiri cloud) and local Tesseract behind one interface:

* ``read_region(image, xyxy)`` crops a detection box (with padding + upscale
  for tiny text) and OCRs it.
* When the first attempt returns nothing — the cloud drops/mangles a crop,
  the text is tiny or low-contrast — it retries once with grayscale +
  autocontrast + 2× upscale and a different page-segmentation mode.
* ``read_regions`` parallelizes the network-bound NextSpell calls.
"""

from __future__ import annotations

import io
import shutil
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, ImageOps

#: Padding (px) added around each crop so glyph edges aren't clipped.
CROP_PADDING = 8

#: Crops smaller than this are upscaled before OCR — engines struggle with
#: tiny text.
MIN_CROP_WIDTH = 120
MIN_CROP_HEIGHT = 36
SMALL_CROP_SCALE = 3

#: Extra upscale applied on the retry pass.
RETRY_UPSCALE = 2


class OcrEngine:
    """NextSpell-cloud-or-Tesseract OCR with a contrast-enhancing retry."""

    def __init__(
        self,
        *,
        nextspell_username: str = "",
        nextspell_secret_key: str = "",
        tesseract_lang: str = "khm+eng",
        tesseract_cmd: str = "tesseract",
        max_workers: int = 6,
    ) -> None:
        self.nextspell_username = nextspell_username
        self.nextspell_secret_key = nextspell_secret_key
        self.tesseract_lang = tesseract_lang
        self.tesseract_cmd = tesseract_cmd
        self.max_workers = max_workers
        self._nextspell_client = None
        self._tesseract_ok: bool | None = None

    # -- backend selection ----------------------------------------------------
    @property
    def _use_nextspell(self) -> bool:
        return bool(self.nextspell_username and self.nextspell_secret_key)

    @property
    def nextspell_client(self):
        if self._nextspell_client is None:
            from nextocr import NextOCRClient

            self._nextspell_client = NextOCRClient(
                username=self.nextspell_username,
                secretkey=self.nextspell_secret_key,
            )
        return self._nextspell_client

    @property
    def available(self) -> bool:
        """True when at least one OCR backend is usable."""
        if self._use_nextspell:
            return True
        if self._tesseract_ok is None:
            self._tesseract_ok = shutil.which(self.tesseract_cmd) is not None
        return self._tesseract_ok

    @property
    def backend_name(self) -> str:
        """'nextspell', 'tesseract', or 'none'."""
        if self._use_nextspell:
            return "nextspell"
        return "tesseract" if self.available else "none"

    # -- public API -----------------------------------------------------------
    def read_regions(
        self, image: Image.Image, xyxy_list: list[list[float]]
    ) -> list[str | None]:
        """OCR every box in ``xyxy_list``. NextSpell is network-bound, so the
        cloud backend is parallelized across a small thread pool."""
        if not self.available:
            return [None] * len(xyxy_list)
        if self._use_nextspell:
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                return list(
                    pool.map(lambda xyxy: self.read_region(image, xyxy), xyxy_list)
                )
        return [self.read_region(image, xyxy) for xyxy in xyxy_list]

    def read_region(self, image: Image.Image, xyxy: list[float]) -> str | None:
        """OCR the cropped region, retrying once with enhancement on empty."""
        crop = self._prepare_crop(image, xyxy)
        if crop is None:
            return None

        text = self._attempt(crop, psm="6", enhance=False)
        if text:
            return text
        return self._attempt(crop, psm="4", enhance=True)

    # -- internals ------------------------------------------------------------
    def _attempt(
        self, crop: Image.Image, psm: str, enhance: bool
    ) -> str | None:
        image = self._enhance(crop) if enhance else crop
        if self._use_nextspell:
            return self._nextspell(image)
        return self._tesseract(image, psm=psm)

    @staticmethod
    def _enhance(crop: Image.Image) -> Image.Image:
        """Grayscale + autocontrast + 2× upscale — rescues low-contrast crops."""
        gray = ImageOps.autocontrast(crop.convert("L"))
        return gray.resize(
            (gray.width * RETRY_UPSCALE, gray.height * RETRY_UPSCALE),
            Image.LANCZOS,
        )

    @staticmethod
    def _prepare_crop(image: Image.Image, xyxy: list[float]) -> Image.Image | None:
        x1, y1, x2, y2 = (int(v) for v in xyxy)
        x1 = max(0, x1 - CROP_PADDING)
        y1 = max(0, y1 - CROP_PADDING)
        x2 = min(image.width, x2 + CROP_PADDING)
        y2 = min(image.height, y2 + CROP_PADDING)
        if x2 <= x1 or y2 <= y1:
            return None

        crop = image.crop((x1, y1, x2, y2))

        # Upscale small crops — OCR engines struggle with tiny text.
        if crop.width < MIN_CROP_WIDTH or crop.height < MIN_CROP_HEIGHT:
            crop = crop.resize(
                (crop.width * SMALL_CROP_SCALE, crop.height * SMALL_CROP_SCALE),
                Image.LANCZOS,
            )
        return crop

    def _nextspell(self, crop: Image.Image) -> str | None:
        buffer = io.BytesIO()
        crop.save(buffer, format="PNG")
        try:
            text = self.nextspell_client.ocr_bytes(
                buffer.getvalue(), filename="crop.png"
            )
        except Exception:
            return None
        return " ".join(text.split()) or None

    def _tesseract(self, crop: Image.Image, psm: str = "6") -> str | None:
        import pytesseract

        # Point pytesseract at our binary (which may be a local wrapper).
        pytesseract.pytesseract.tesseract_cmd = self.tesseract_cmd
        try:
            text = pytesseract.image_to_string(
                crop, lang=self.tesseract_lang, config=f"--psm {psm}"
            )
        except Exception:
            return None
        return " ".join(text.split()) or None
