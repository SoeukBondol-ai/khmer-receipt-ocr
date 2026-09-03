import torch
from PIL import Image

from app.services.darayut_ocr import DarayutKhmerRecognizer
from app.services.ocr import OcrEngine


def test_preprocess_uses_model_chunk_shape():
    recognizer = DarayutKhmerRecognizer.__new__(DarayutKhmerRecognizer)
    recognizer.device = torch.device("cpu")

    chunks = recognizer.preprocess(Image.new("RGB", (420, 48), "black"))

    assert chunks.shape == (5, 1, 48, 100)
    assert torch.all(chunks[-1, :, :, -16:] == 1.0)
    assert torch.all(chunks[-1, :, :, -17] == -1.0)


def test_darayut_backend_uses_prelocalized_crop_without_other_models():
    class FakeRecognizer:
        def predict(self, image):
            assert image.size == (100, 30)
            return "  ទឹក   ១២  "

    engine = OcrEngine(default_backend="darayut")
    engine._darayut_ocr = FakeRecognizer()

    assert engine.is_backend_available("darayut") is True
    assert engine._run_darayut(Image.new("RGB", (100, 30), "white")) == "ទឹក ១២"
    assert engine._kiri_ocr is None
    assert engine._paddle_predictor is None
