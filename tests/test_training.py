"""Tests for the active-learning training collector (training.py)."""

import json
import threading

from PIL import Image

from app.schemas.receipt import ReceiptDetection, ReceiptTotals
from app.services.training import TrainingCollector


def _det(class_name, class_id, conf, bbox, text=None):
    return ReceiptDetection(
        class_name=class_name,
        class_id=class_id,
        confidence=conf,
        bbox=bbox,
        text=text,
    )


def _image() -> Image.Image:
    image = Image.new("RGB", (200, 300), (255, 255, 255))
    image.paste(Image.new("RGB", (80, 40), (10, 10, 10)), (30, 60))
    return image


def _totals(matches=None) -> ReceiptTotals:
    return ReceiptTotals(matches=matches)


def _manifest_lines(root) -> list[dict]:
    manifest = root / "manifest.jsonl"
    if not manifest.exists():
        return []
    return [json.loads(line) for line in manifest.read_text().splitlines()]


def test_nothing_saved_when_analysis_is_sure(tmp_path):
    collector = TrainingCollector(tmp_path, low_conf_threshold=0.6)
    detections = [
        _det("Price", 4, 0.95, [100.0, 100.0, 180.0, 140.0], text="4,500"),
    ]
    collector.record(_image(), detections, _totals(), "receipt-1")
    assert not (tmp_path / "manifest.jsonl").exists()
    assert not (tmp_path / "receipt-1.jpg").exists()


def test_low_conf_detection_saves_crop(tmp_path):
    collector = TrainingCollector(tmp_path, low_conf_threshold=0.6)
    detections = [
        _det("Price", 4, 0.95, [100.0, 100.0, 180.0, 140.0], text="4,500"),
        _det("Quantity", 5, 0.41, [30.0, 60.0, 110.0, 100.0], text="2"),
    ]
    collector.record(_image(), detections, _totals(), "receipt-1")

    lines = _manifest_lines(tmp_path)
    assert len(lines) == 2  # every detection is saved so labels stay complete
    by_class = {line["class"]: line for line in lines}
    assert by_class["Quantity"]["flags"] == ["low_conf"]
    assert by_class["Price"]["flags"] == []  # confident box, kept for context
    assert by_class["Quantity"]["receipt_id"] == "receipt-1"
    assert (tmp_path / by_class["Quantity"]["crop_file"]).exists()
    assert (tmp_path / "receipt-1.jpg").exists()


def test_ocr_empty_flagged_only_when_ocr_available(tmp_path):
    collector = TrainingCollector(tmp_path, low_conf_threshold=0.6)
    detections = [
        _det("Date", 0, 0.75, [10.0, 10.0, 90.0, 50.0], text=None),
    ]
    collector.record(_image(), detections, _totals(), "r1", ocr_available=True)
    lines = _manifest_lines(tmp_path)
    assert lines and "ocr_empty" in lines[0]["flags"]

    # Without OCR there is nothing to read — not a training signal.
    tmp2 = tmp_path / "no_ocr"
    collector2 = TrainingCollector(tmp2, low_conf_threshold=0.6)
    collector2.record(_image(), detections, _totals(), "r2", ocr_available=False)
    assert _manifest_lines(tmp2) == []


def test_total_mismatch_saves_boxes_with_receipt_flag(tmp_path):
    collector = TrainingCollector(tmp_path, low_conf_threshold=0.6)
    detections = [
        _det("Item", 2, 0.9, [30.0, 60.0, 110.0, 100.0], text="Milk"),
    ]
    collector.record(
        _image(), detections, _totals(matches=False), "receipt-2"
    )
    lines = _manifest_lines(tmp_path)
    assert len(lines) == 1
    assert lines[0]["receipt_flags"] == ["total_mismatch"]
    assert lines[0]["class"] == "Item"
    assert (tmp_path / "receipt-2.jpg").exists()


def test_no_detections_saves_receipt_level_line(tmp_path):
    collector = TrainingCollector(tmp_path, low_conf_threshold=0.6)
    collector.record(_image(), [], _totals(), "receipt-3")
    lines = _manifest_lines(tmp_path)
    assert len(lines) == 1
    assert lines[0]["receipt_flags"] == ["no_detections"]
    assert lines[0]["class"] is None


def test_manifest_appends_across_records(tmp_path):
    collector = TrainingCollector(tmp_path, low_conf_threshold=0.6)
    for i in range(3):
        collector.record(
            _image(),
            [_det("Price", 4, 0.3, [10.0, 10.0, 60.0, 40.0], text="x")],
            _totals(),
            f"receipt-{i}",
        )
    assert len(_manifest_lines(tmp_path)) == 3


def test_disabled_collector_writes_nothing(tmp_path):
    collector = TrainingCollector(tmp_path, enabled=False)
    collector.record(
        _image(), [_det("Price", 4, 0.1, [10.0, 10.0, 60.0, 40.0])], _totals(), "r"
    )
    assert not (tmp_path / "manifest.jsonl").exists()


def test_thread_safe_records(tmp_path):
    collector = TrainingCollector(tmp_path, low_conf_threshold=0.6)
    results: list[tuple[bool, str]] = []

    def worker(worker_id: int):
        for i in range(5):
            receipt_id = f"w{worker_id}-{i}"
            try:
                collector.record(
                    _image(),
                    [_det("Price", 4, 0.2, [10.0, 10.0, 60.0, 40.0])],
                    _totals(),
                    receipt_id,
                )
                results.append((True, receipt_id))
            except Exception as exc:
                results.append((False, str(exc)))

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert all(ok for ok, _ in results)
    assert len(_manifest_lines(tmp_path)) == 20  # 4 workers × 5 records
