"""Perceptual hashing for receipt deduplication.

The same receipt uploaded twice should only be processed once. A 64-bit
*difference hash* (dHash) is robust to resize/compression/JPEG noise, so two
uploads of the same receipt hash to (near-)identical values even if a scanner
or camera re-encoded them. ``HashRegistry`` keeps the index of seen hashes in
a small JSON file (thread-safe), mapping each hash to the ``receipt_id`` that
first produced it.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

from PIL import Image

HASH_SIZE = 8  # 8×8 = 64 bits → 16 hex chars


def dhash(image: Image.Image, hash_size: int = HASH_SIZE) -> str:
    """64-bit difference hash of an image, as 16 hex chars.

    Each bit records whether a pixel is brighter than its right neighbor,
    downsampled to ``(hash_size+1) × hash_size`` — invariant to overall
    brightness and minor scaling/compression.
    """
    gray = image.convert("L").resize(
        (hash_size + 1, hash_size), Image.LANCZOS
    )
    pixels = list(gray.getdata())
    bits: list[str] = []
    for row in range(hash_size):
        start = row * (hash_size + 1)
        for col in range(hash_size):
            bits.append("1" if pixels[start + col] > pixels[start + col + 1] else "0")
    return f"{int(''.join(bits), 2):0{2 * hash_size}x}"


def hamming_distance(a: str, b: str) -> int:
    """Number of differing bits between two hex hashes."""
    return bin(int(a, 16) ^ int(b, 16)).count("1")


class HashRegistry:
    """Thread-safe JSON-backed index of seen receipt image hashes."""

    def __init__(self, path: Path | str, threshold: int = 8) -> None:
        self.path = Path(path)
        #: Max Hamming distance (of 64 bits) still considered "the same receipt".
        self.threshold = threshold
        self._lock = threading.Lock()
        self._index: dict[str, str] = {}  # hash → receipt_id
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            try:
                self._index = json.loads(self.path.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                self._index = {}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._index, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def lookup(self, image_hash: str) -> str | None:
        """receipt_id of the nearest seen hash within threshold, else None."""
        with self._lock:
            best: str | None = None
            best_distance = 65
            for seen_hash, receipt_id in self._index.items():
                distance = hamming_distance(image_hash, seen_hash)
                if distance < best_distance:
                    best, best_distance = receipt_id, distance
            return best if best_distance <= self.threshold else None

    def register(self, image_hash: str, receipt_id: str) -> None:
        """Remember this hash (first upload of a receipt wins)."""
        with self._lock:
            if image_hash not in self._index:
                self._index[image_hash] = receipt_id
                self._save()
