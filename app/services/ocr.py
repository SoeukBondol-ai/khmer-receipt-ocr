from __future__ import annotations

import io
import math
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

import re
from app.services.khmer_normalizer import clean_ocr_text, normalize_khmer_unicode
from app.services.preprocess import enhance_crop_for_ocr

#: Horizontal and vertical padding (px) added around each crop.
#: Vertical padding preserves Khmer top vowels (ី, ឹ, ឺ, ំ) and bottom subscripts (ជើងអក្សរ).
CROP_PADDING_X = 8
CROP_PADDING_Y = 14

#: Minimum crop dimensions before gentle Lanczos resizing.
MIN_CROP_WIDTH = 64
MIN_CROP_HEIGHT = 28
SMALL_CROP_SCALE = 2
RETRY_UPSCALE = 2

# Text vs Number fields for hybrid routing
TEXT_CLASSES = {"Item"}
NUMERIC_CLASSES = {"Price", "Quantity", "TotalValue"}


class OcrEngine:
    """Multi-backend OCR engine for Khmer receipt experiments."""

    def __init__(
        self,
        *,
        default_backend: str = "kiri",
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
        self._easyocr_reader = None
        self._darayut_ocr = None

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

    @property
    def easyocr_reader(self):
        """Lazy CPU-only English reader; EasyOCR has no Khmer model."""
        if self._easyocr_reader is None:
            try:
                import easyocr

                # YOLO already localized the text, so the CRAFT detector is
                # unnecessary. This keeps the comparison focused on recognition.
                self._easyocr_reader = easyocr.Reader(
                    ["en"], gpu=False, detector=False, verbose=False
                )
            except Exception as e:
                print(f"[Warn] Could not load EasyOCR: {e}")
                self._easyocr_reader = None
        return self._easyocr_reader

    @property
    def darayut_ocr(self):
        """Lazily load the pinned Darayut Khmer text recognizer."""
        if self._darayut_ocr is None:
            try:
                from app.services.darayut_ocr import DarayutKhmerRecognizer

                self._darayut_ocr = DarayutKhmerRecognizer()
            except Exception as e:
                print(f"[Warn] Could not load Darayut Khmer OCR: {e}")
                self._darayut_ocr = None
        return self._darayut_ocr

    # -- Availability & Backend Name ------------------------------------------
    @property
    def available(self) -> bool:
        return self.is_backend_available(self.default_backend)

    def is_backend_available(self, backend: str | None = None) -> bool:
        """Check only the requested engine, avoiding unrelated model loads."""
        selected = (backend or self.default_backend).lower()
        if selected == "kiri":
            return self.kiri_ocr is not None
        if selected in {"paddle", "paddleocr"}:
            return self.paddle_predictor is not None and bool(self.paddle_chars)
        if selected == "nextspell":
            return self.nextspell_client is not None
        if selected == "easyocr":
            return self.easyocr_reader is not None
        if selected == "darayut":
            return self.darayut_ocr is not None
        if selected == "hybrid":
            return self.kiri_ocr is not None or (
                self.paddle_predictor is not None and bool(self.paddle_chars)
            )
        return False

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
        backend = (backend or self.default_backend).lower()
        if not self.is_backend_available(backend) or not xyxy_list:
            return [None] * len(xyxy_list)

        classes = class_names or ["unknown"] * len(xyxy_list)

        # For cloud API backends (e.g. NextSpell), run crop requests in parallel
        # to avoid proxy/browser timeouts when there are dozens of bounding boxes.
        if backend == "nextspell" and len(xyxy_list) > 1:
            from concurrent.futures import ThreadPoolExecutor

            num_workers = min(self.max_workers or 8, len(xyxy_list))
            with ThreadPoolExecutor(max_workers=num_workers) as executor:
                futures = [
                    executor.submit(
                        self.read_region, image, xyxy, class_name, backend
                    )
                    for xyxy, class_name in zip(xyxy_list, classes)
                ]
                return [f.result() for f in futures]

        results = []
        for xyxy, class_name in zip(xyxy_list, classes):
            try:
                text = self.read_region(image, xyxy, class_name=class_name, backend=backend)
            except Exception as e:
                print(f"[Warn] OCR read_region failed for {class_name}: {e}")
                text = None
            results.append(text)
        return results

    def read_region(
        self,
        image: Image.Image,
        xyxy: list[float],
        class_name: str = "unknown",
        backend: str | None = None,
    ) -> str | None:
        """OCR a single crop region using the requested backend."""
        try:
            crop = self._prepare_crop(image, xyxy)
            if crop is None:
                return None

            self._current_class_name = class_name
            self._current_backend = backend
            text = self._attempt(crop, "6", False)
            if not text:
                text = self._attempt(crop, "4", True)

            if text:
                return clean_ocr_text(text)
            return None
        except Exception as e:
            print(f"[Warn] OCR read_region attempt failed: {e}")
            return None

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
        elif b == "easyocr":
            return self._run_easyocr(img)
        elif b == "darayut":
            return self._run_darayut(img)

        return self._run_hybrid(img, class_name)

    @staticmethod
    def _enhance(crop: Image.Image) -> Image.Image:
        """Grayscale + autocontrast + 2x upscale fallback for low-contrast crops."""
        gray = ImageOps.autocontrast(crop.convert("L"))
        return gray.resize(
            (gray.width * RETRY_UPSCALE, gray.height * RETRY_UPSCALE),
            Image.LANCZOS,
        )

    # -- Hybrid Execution -----------------------------------------------------
    def _run_hybrid(self, crop: Image.Image, class_name: str) -> str | None:
        """Field-aware hybrid routing:
        * Item text -> Kiri-OCR (deep Khmer transformer)
        * Prices, quantities, and totals -> PaddleOCR (fast numeric CTC) or Kiri-OCR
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
            # 1. Primary: extract_text (internal DBNet isolates text & drops dot leaders)
            text, _ = self.kiri_ocr.extract_text(tmp_path)

            # 2. Fallback: direct single-line recognition if detector missed tight/small crop
            if not text or not text.strip():
                try:
                    text, _ = self.kiri_ocr.recognize_single_line_image(tmp_path)
                except Exception:
                    pass

            if text:
                # Clean trailing receipt dots (e.g. .............), tildes, and dashes
                cleaned = re.sub(r"[\.\-_~:]{2,}", "", text).strip()
                cleaned = " ".join(cleaned.split())
                return cleaned or None
            return None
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
            ratio = w / float(h)
            target_h = 48
            target_w = max(int(target_h * ratio), 10)

            resized = cv2.resize(
                img_bgr, (target_w, target_h), interpolation=cv2.INTER_LINEAR
            )
            img = resized.astype("float32")
            img = img.transpose((2, 0, 1)) / 255.0
            img -= 0.5
            img /= 0.5
            img = np.expand_dims(img, axis=0)

            input_handle = self.paddle_predictor.get_input_handle(
                self.paddle_input_name
            )
            input_handle.reshape(img.shape)
            input_handle.copy_from_cpu(img)
            self.paddle_predictor.run()

            output_handle = self.paddle_predictor.get_output_handle(
                self.paddle_output_name
            )
            preds = output_handle.copy_to_cpu()
            preds_idx = preds.argmax(axis=2)[0]
            preds_prob = preds.max(axis=2)[0]

            text = self._decode_paddle(preds_idx, preds_prob)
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

    def _run_easyocr(self, crop: Image.Image) -> str | None:
        if self.easyocr_reader is None:
            return None
        try:
            gray = cv2.cvtColor(np.array(crop.convert("RGB")), cv2.COLOR_RGB2GRAY)
            parts = self.easyocr_reader.recognize(gray, detail=0, paragraph=False)
            text = " ".join(str(part).strip() for part in parts if str(part).strip())
            return text or None
        except Exception:
            return None

    def _run_darayut(self, crop: Image.Image) -> str | None:
        if self.darayut_ocr is None:
            return None
        try:
            text = self.darayut_ocr.predict(crop)
            return " ".join(text.split()) or None
        except Exception:
            return None

    # -- Crop Helpers ---------------------------------------------------------
    @staticmethod
    def _prepare_crop(image: Image.Image, xyxy: list[float]) -> Image.Image | None:
        x1, y1, x2, y2 = (int(v) for v in xyxy)
        h_box = y2 - y1
        w_box = x2 - x1

        # Dynamic vertical padding (25% of box height, min 14px)
        # ensures full capture of Khmer ascenders (top vowels) and descenders (subscripts)
        pad_y = max(CROP_PADDING_Y, int(h_box * 0.25))
        pad_x = max(CROP_PADDING_X, int(w_box * 0.04))

        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(image.width, x2 + pad_x)
        y2 = min(image.height, y2 + pad_y)
        if x2 <= x1 or y2 <= y1:
            return None

        crop = image.crop((x1, y1, x2, y2)).convert("RGB")
        if crop.width < MIN_CROP_WIDTH or crop.height < MIN_CROP_HEIGHT:
            crop = crop.resize(
                (crop.width * SMALL_CROP_SCALE, crop.height * SMALL_CROP_SCALE),
                Image.LANCZOS,
            )

        return crop
