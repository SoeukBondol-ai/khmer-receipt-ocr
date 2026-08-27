"""Test Kiri-OCR standalone and with YOLOv11."""

import glob
import os

import cv2
from kiri_ocr import OCR
from ultralytics import YOLO

ocr = OCR()

test_dir = "/home/mondolreal/Downloads/Khmer Thermal Receipts -Hierarchical Layout Detection-.v3-receipt-v3-balanced.yolov11/test/images"
test_images = sorted(glob.glob(f"{test_dir}/*.jpg"))[:3]

print("\n" + "=" * 75)
print("=== 1. FULL PAGE OCR WITH KIRI-OCR ===")
print("=" * 75)

for img_path in test_images:
    fname = os.path.basename(img_path)
    print(f"\n--- [Full Page] Receipt: {fname} ---")
    try:
        text, results = ocr.extract_text(img_path)
        print("Extracted Full Text:\n" + "-" * 40)
        print(text)
        print("-" * 40)
    except Exception as e:
        print(f"Error on {fname}: {e}")

print("\n" + "=" * 75)
print("=== 2. YOLOv11 + KIRI-OCR CROPPED REGIONS ===")
print("=" * 75)

yolo_model = YOLO("model/E_Invoice_YOLO_Model_V3.pt")

for img_path in test_images:
    fname = os.path.basename(img_path)
    print(f"\n--- [YOLO + Kiri-OCR] Receipt: {fname} ---")
    orig_bgr = cv2.imread(img_path)
    if orig_bgr is None:
        continue

    results = yolo_model.predict(source=img_path, conf=0.25, verbose=False)[0]
    names = results.names

    detections = []
    for box in results.boxes:
        cls_id = int(box.cls[0])
        class_name = names.get(cls_id, f"cls_{cls_id}")
        conf = float(box.conf[0])
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)

        pad = 6
        h_img, w_img, _ = orig_bgr.shape
        crop = orig_bgr[
            max(0, y1 - pad) : min(h_img, y2 + pad),
            max(0, x1 - pad) : min(w_img, x2 + pad),
        ]

        # Save temp crop to pass to kiri-ocr or pass numpy
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        try:
            # Check if extract_text accepts numpy array or path
            crop_text, _ = ocr.extract_text(crop_rgb)
            crop_text = crop_text.strip().replace("\n", " ")
        except Exception:
            # Fallback to temp file
            temp_path = f"/tmp/crop_{cls_id}.jpg"
            cv2.imwrite(temp_path, crop)
            crop_text, _ = ocr.extract_text(temp_path)
            crop_text = crop_text.strip().replace("\n", " ")

        detections.append(
            {
                "class": class_name,
                "conf": conf,
                "y": int(y1),
                "text": crop_text,
            }
        )

    print(f"{'Class':<15} | {'YOLO Conf':<10} | {'Kiri-OCR Extracted Text'}")
    print("-" * 75)
    for d in sorted(detections, key=lambda x: x["y"]):
        print(f"{d['class']:<15} | {d['conf']:<10.2f} | {d['text']}")
