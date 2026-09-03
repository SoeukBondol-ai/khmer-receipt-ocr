"""Pinned adapter for Darayut's Khmer text-recognition model."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image

MODEL_ID = "Darayut/khmer-text-recognition"
MODEL_REVISION = "f8d2ef9a3d60862cd695029ec2376f618685445b"


class DarayutKhmerRecognizer:
    """Recognize one pre-localized text crop with the pinned HF model."""

    def __init__(
        self,
        *,
        device: str | torch.device | None = None,
        model: Any | None = None,
        tokenizer: Any | None = None,
    ) -> None:
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        if model is None or tokenizer is None:
            from transformers import AutoModel, AutoTokenizer

            # This repository needs custom code. Pinning an immutable revision
            # prevents that code from changing between benchmark runs.
            tokenizer = AutoTokenizer.from_pretrained(
                MODEL_ID,
                revision=MODEL_REVISION,
                trust_remote_code=True,
            )
            model = AutoModel.from_pretrained(
                MODEL_ID,
                revision=MODEL_REVISION,
                trust_remote_code=True,
                use_safetensors=True,
            )

        self.tokenizer = tokenizer
        self.model = model.to(self.device).eval()
        self.vocab = self.tokenizer.get_vocab()
        self.id2char = {token_id: char for char, token_id in self.vocab.items()}
        self.sos_idx = self.vocab.get("<sos>", 1)
        self.eos_idx = self.vocab.get("<eos>", 2)
        self.pad_idx = self.vocab.get("<pad>", 0)
        self.unk_idx = self.vocab.get("<unk>", 3)

    @staticmethod
    def _chunk_image(
        image: torch.Tensor,
        *,
        chunk_width: int = 100,
        overlap: int = 16,
    ) -> list[torch.Tensor]:
        """Split a ``C x H x W`` tensor using the model's training geometry."""
        width = image.shape[2]
        chunks: list[torch.Tensor] = []
        start = 0
        while start < width:
            chunk = image[:, :, start : min(start + chunk_width, width)]
            if chunk.shape[2] < chunk_width:
                chunk = functional.pad(
                    chunk, (0, chunk_width - chunk.shape[2]), value=1.0
                )
            chunks.append(chunk)
            start += chunk_width - overlap
        return chunks

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        """Resize to 48 px high, normalize, and produce overlapping chunks."""
        gray = image.convert("L")
        width = max(10, int(48 * gray.width / gray.height))
        gray = gray.resize((width, 48), Image.Resampling.BILINEAR)

        pixels = np.asarray(gray, dtype=np.float32) / 255.0
        tensor = (torch.from_numpy(pixels).unsqueeze(0) - 0.5) / 0.5
        return torch.stack(self._chunk_image(tensor)).to(self.device)

    def predict(self, image: Image.Image, *, max_len: int = 128) -> str:
        """Greedy-decode one YOLO crop into Khmer text."""
        chunks = self.preprocess(image)
        with torch.inference_mode():
            memory = self.model([chunks])
            batch_size, steps, _ = memory.shape
            memory_mask = torch.zeros(
                (batch_size, steps), dtype=torch.bool, device=self.device
            )
            generated = [self.sos_idx]
            for _ in range(max_len):
                target = torch.tensor([generated], dtype=torch.long, device=self.device)
                logits = self.model.dec(target, memory, memory_mask)
                next_token = int(torch.argmax(logits[0, -1]).item())
                if next_token == self.eos_idx:
                    break
                generated.append(next_token)

        special = {self.sos_idx, self.eos_idx, self.pad_idx, self.unk_idx}
        return "".join(
            self.id2char.get(idx, "") for idx in generated if idx not in special
        )
