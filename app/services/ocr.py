"""OCR backend abstraction supporting Hybrid, Kiri-OCR, PaddleOCR, and NextSpell.

Provides flexible Khmer receipt OCR engines:
* 'hybrid': Field-aware intelligent routing (Kiri-OCR for Khmer text/items, PaddleOCR for fast numbers/totals)
* 'kiri': Offline Khmer Transformer OCR (kiri-ocr)
* 'paddleocr': Offline Fine-Tuned PP-OCRv5 model (SVTR + PPHGNetV2)
* 'nextspell': Cloud OCR API (NextSpell)
"""

from __future__ import annotations

import io
import math
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

#: Padding (px) added around each crop so glyph edges aren't clipped.
CROP_PADDING = 8

#: Small crops are upscaled before OCR.
MIN_CROP_WIDTH = 120
MIN_CROP_HEIGHT = 36
SMALL_CROP_SCALE = 3

RETRY_UPSCALE = 2

# Text vs Number fields for hybrid routing
TEXT_CLASSES = {"MerchantName", "Item"}
NUMERIC_CLASSES = {"Price", "Quantity", "TotalValue", "Date", "InvoiceNumber"}


class OcrEngine:
    """Multi-backend OCR Engine supporting Hybrid, Kiri-OCR, PaddleOCR, and NextSpell."""

    def __init__(
        self,
        *,
        default_backend: str = "hybrid",
        paddle_model_dir: Path | str = "model/paddleocr/inference",
        paddle_dict_path: Path | str = "model/paddleocr/dict_khmer.txt",
        nextspell_username: str = "",
        nextspell_secret_key: str = "",
        max_workers: int = 6,
    ) -> None:
        self.default_backend = default_backend.lower()
        self.paddle_model_dir = Path(paddle_model_dir)
        self.paddle_dict_path = Path(paddle_dict_path)
        self.nextspell_username = nextspell_username or os.getenv(
            "NEXTSPELL_USERNAME", ""
        )
        self.nextspell_secret_key = nextspell_secret_key or os.getenv(
            "NEXTSPELL_SECRET_KEY", ""
        )
        self.max_workers = max_workers

        # Lazy instances
        self._kiri_ocr = None
        self._paddle_predictor = None
        self._paddle_input = None
        self._paddle_output = None
        self._paddle_chars: list[str] | None = None
        self._nextspell_client = None

    # -- Lazy Loaders ---------------------------------------------------------
    @property
    def kiri_ocr(self):
        if self._kiri_ocr is None:
            try:
                from kiri_ocr import OCR

                self._kiri_ocr = OCR()
            except Exception as e:
                print(f"[Warn] Could not load Kiri-OCR: {e}")
                self._kiri_ocr = None
        return self._kiri_ocr

    @property
    def paddle_predictor(self):
        if self._paddle_predictor is None:
            json_path = self.paddle_model_dir / "inference.json"
            params_path = self.paddle_model_dir / "inference.pdiparams"
            if json_path.exists() and params_path.exists():
                try:
                    from paddle.inference import Config, create_predictor

                    config = Config(str(json_path), str(params_path))
                    config.disable_gpu()
                    config.set_cpu_math_library_num_threads(4)
                    self._paddle_predictor = create_predictor(config)
                    self._paddle_input = self._paddle_predictor.get_input_handle(
                        self._paddle_predictor.get_input_names()[0]
                    )
                    self._paddle_output = self._paddle_predictor.get_output_handle(
                        self._paddle_predictor.get_output_names()[0]
                    )
                except Exception as e:
                    print(f"[Warn] Could not load PaddleOCR predictor: {e}")
                    self._paddle_predictor = None
        return self._paddle_predictor

    @property
    def paddle_chars(self) -> list[str]:
        if self._paddle_chars is None:
            if self.paddle_dict_path.exists():
                with open(self.paddle_dict_path, "r", encoding="utf-8") as f:
                    self._paddle_chars = [line.strip("\r\n") for line in f] + [" "]
            else:
                self._paddle_chars = []
        return self._paddle_chars

    @property
    def nextspell_client(self):
        if (
            self._nextspell_client is None
            and self.nextspell_username
            and self.nextspell_secret_key
        ):
            try:
                from nextocr import NextOCRClient

                self._nextspell_client = NextOCRClient(
                    username=self.nextspell_username,
                    secretkey=self.nextspell_secret_key,
                )
            except Exception as e:
                print(f"[Warn] Could not load NextSpell client: {e}")
                self._nextspell_client = None
        return self._nextspell_client

    # -- Availability & Backend Name ------------------------------------------
    @property
    def available(self) -> bool:
        return (
            self.kiri_ocr is not None
            or self.paddle_predictor is not None
            or self.nextspell_client is not None
        )

    @property
    def backend_name(self) -> str:
        return self.default_backend

    # -- Public API -----------------------------------------------------------
    def read_regions(
        self,
        image: Image.Image,
        xyxy_list: list[list[float]],
        class_names: list[str] | None = None,
        backend: str | None = None,
    ) -> list[str | None]:
        """OCR every bounding box in ``xyxy_list``."""
        if not self.available or not xyxy_list:
            return [None] * len(xyxy_list)

        backend = (backend or self.default_backend).lower()
        classes = class_names or ["unknown"] * len(xyxy_list)

        results = []
        for xyxy, class_name in zip(xyxy_list, classes):
            text = self.read_region(image, xyxy, class_name=class_name, backend=backend)
            results.append(text)
        return results

    def read_region(
        self,
        image: Image.Image,
        xyxy: list[float],
        class_name: str = "unknown",
        backend: str | None = None,
    ) -> str | None:
        """OCR a single crop region using the requested or hybrid backend."""
        crop = self._prepare_crop(image, xyxy)
        if crop is None:
            return None

        self._current_class_name = class_name
        self._current_backend = backend
        text = self._attempt(crop, "6", False)
        if text:
            return text
        return self._attempt(crop, "4", True)

    def _attempt(
        self,
        crop: Image.Image,
        psm: str = "6",
        enhance: bool = False,
    ) -> str | None:
        img = self._enhance(crop) if enhance else crop
        b = (getattr(self, "_current_backend", None) or self.default_backend).lower()
        class_name = getattr(self, "_current_class_name", "unknown")

        if b == "hybrid":
            return self._run_hybrid(img, class_name)
        elif b == "kiri":
            return self._run_kiri(img)
        elif b == "paddleocr" or b == "paddle":
            return self._run_paddle(img)
        elif b == "nextspell":
            return self._run_nextspell(img)

        return self._run_hybrid(img, class_name)

    @staticmethod
    def _enhance(crop: Image.Image) -> Image.Image:
        """Grayscale + autocontrast + 2× upscale — rescues low-contrast crops."""
        gray = ImageOps.autocontrast(crop.convert("L"))
        return gray.resize(
            (gray.width * RETRY_UPSCALE, gray.height * RETRY_UPSCALE),
            Image.LANCZOS,
        )

    # -- Hybrid Execution -----------------------------------------------------
    def _run_hybrid(self, crop: Image.Image, class_name: str) -> str | None:
        """Field-aware hybrid routing:
        * Text items & Merchant Names -> Kiri-OCR (deep Khmer transformer)
        * Numbers/Totals/Dates/Prices -> PaddleOCR (fast 15ms numeric CTC)
        """
        if class_name in TEXT_CLASSES and self.kiri_ocr is not None:
            text = self._run_kiri(crop)
            if text:
                return text
            # Fallback to PaddleOCR if Kiri returns nothing
            return self._run_paddle(crop)

        # Default for numbers/totals or general fields
        if self.paddle_predictor is not None:
            text = self._run_paddle(crop)
            if text:
                return text

        if self.kiri_ocr is not None:
            return self._run_kiri(crop)

        return None

    # -- Backend Runners ------------------------------------------------------
    def _run_kiri(self, crop: Image.Image) -> str | None:
        if self.kiri_ocr is None:
            return None
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            crop.save(tmp_path, format="JPEG", quality=95)
            text, _ = self.kiri_ocr.extract_text(tmp_path)
            cleaned = " ".join(text.split()) if text else None
            return cleaned or None
        except Exception:
            return None
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def _run_paddle(self, crop: Image.Image) -> str | None:
        if self.paddle_predictor is None or not self.paddle_chars:
            return None
        try:
            img_bgr = cv2.cvtColor(np.array(crop), cv2.COLOR_RGB2BGR)
            h, w, _ = img_bgr.shape
            if h == 0 or w == 0:
                return None

            target_h, target_w = 48, 320
            ratio = w / float(h)
            resized_w = min(int(math.ceil(target_h * ratio)), target_w)
            resized = cv2.resize(img_bgr, (resized_w, target_h))

            resized = resized.astype("float32") / 255.0
            resized = (resized - 0.5) / 0.5

            padded = np.zeros((target_h, target_w, 3), dtype="float32")
            padded[:, :resized_w, :] = resized

            chw = padded.transpose((2, 0, 1))[np.newaxis, ...]
            self._paddle_input.reshape([1, 3, target_h, target_w])
            self._paddle_input.copy_from_cpu(chw)
            self.paddle_predictor.run()
            preds = self._paddle_output.copy_to_cpu()[0]

            indices = np.argmax(preds, axis=-1)
            prev = 0
            res = []
            for idx in indices:
                if idx != 0 and idx != prev:
                    if idx - 1 < len(self.paddle_chars):
                        res.append(self.paddle_chars[idx - 1])
                prev = idx
            text = "".join(res).strip()
            return text or None
        except Exception:
            return None

    def _run_nextspell(self, crop: Image.Image) -> str | None:
        if self.nextspell_client is None:
            return None
        buffer = io.BytesIO()
        crop.save(buffer, format="PNG")
        try:
            text = self.nextspell_client.ocr_bytes(
                buffer.getvalue(), filename="crop.png"
            )
            return " ".join(text.split()) or None
        except Exception:
            return None

    # -- Crop Helpers ---------------------------------------------------------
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
        if crop.width < MIN_CROP_WIDTH or crop.height < MIN_CROP_HEIGHT:
            crop = crop.resize(
                (crop.width * SMALL_CROP_SCALE, crop.height * SMALL_CROP_SCALE),
                Image.LANCZOS,
            )
        return crop
