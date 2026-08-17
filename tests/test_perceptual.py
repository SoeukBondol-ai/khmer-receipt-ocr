"""Tests for perceptual hashing + receipt deduplication (perceptual.py)."""

from PIL import Image

from app.services.perceptual import HashRegistry, dhash, hamming_distance


def _receipt() -> Image.Image:
    """Synthetic 'receipt': light background with dark horizontal bands."""
    image = Image.new("RGB", (400, 600), (255, 255, 255))
    band = Image.new("RGB", (300, 30), (10, 10, 10))
    for y in range(80, 520, 60):
        image.paste(band, (50, y))
    return image


def _different_receipt() -> Image.Image:
    """Structurally different receipt: one wide header band + a price block."""
    image = Image.new("RGB", (400, 600), (255, 255, 255))
    image.paste(Image.new("RGB", (360, 120), (10, 10, 10)), (20, 30))
    image.paste(Image.new("RGB", (120, 80), (10, 10, 10)), (240, 420))
    return image


def test_dhash_stable_across_resize_and_format(tmp_path):
    original = _receipt()
    resized = original.resize((200, 300), Image.LANCZOS)
    jpeg_path = tmp_path / "receipt.jpg"
    original.save(jpeg_path, quality=40)
    reencoded = Image.open(jpeg_path).convert("RGB")

    original_hash = dhash(original)
    assert hamming_distance(original_hash, dhash(resized)) <= 2  # resize ≈ same
    assert hamming_distance(original_hash, dhash(reencoded)) <= 2  # compression ≈ same


def test_different_images_are_different():
    distance = hamming_distance(dhash(_receipt()), dhash(_different_receipt()))
    assert distance > 8


def test_hamming_distance():
    assert hamming_distance("0" * 16, "0" * 16) == 0
    assert hamming_distance("ffffffffffffffff", "0" * 16) == 64


def test_registry_register_and_lookup(tmp_path):
    registry = HashRegistry(tmp_path / "index.json", threshold=8)
    image_hash = dhash(_receipt())

    assert registry.lookup(image_hash) is None
    registry.register(image_hash, "receipt-1")
    assert registry.lookup(image_hash) == "receipt-1"

    # A re-encoded copy of the same receipt → same receipt_id (within threshold).
    near = dhash(_receipt().resize((180, 270), Image.LANCZOS))
    assert registry.lookup(near) == "receipt-1"


def test_registry_persists_across_instances(tmp_path):
    path = tmp_path / "index.json"
    registry = HashRegistry(path, threshold=8)
    registry.register(dhash(_receipt()), "receipt-1")

    reloaded = HashRegistry(path, threshold=8)  # new instance reading the file
    assert reloaded.lookup(dhash(_receipt())) == "receipt-1"
