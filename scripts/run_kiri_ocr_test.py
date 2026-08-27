"""Comprehensive Kiri-OCR test on real receipt dataset."""

import glob
import os

from kiri_ocr import OCR

ocr = OCR()

test_dir = "/home/mondolreal/Downloads/Khmer Thermal Receipts -Hierarchical Layout Detection-.v3-receipt-v3-balanced.yolov11/test/images"
test_images = sorted(glob.glob(f"{test_dir}/*.jpg"))[:5]

if not test_images:
    test_images = sorted(glob.glob("storage/training/*.jpg"))[:5]

print(f"[*] Found {len(test_images)} receipt images for Kiri-OCR evaluation:\n")

for idx, img_path in enumerate(test_images, 1):
    fname = os.path.basename(img_path)
    print("=" * 80)
    print(f"[{idx}/{len(test_images)}] RECEIPT: {fname}")
    print("=" * 80)

    try:
        full_text, results = ocr.extract_text(img_path)

        print("\n--- LINE-BY-LINE EXTRACTION (WITH CONFIDENCE) ---")
        print(f"{'No.':<4} | {'Confidence':<12} | {'Recognized Line'}")
        print("-" * 80)

        for line_idx, line in enumerate(results, 1):
            text = line.get("text", "").strip()
            conf = line.get("confidence", 0.0)
            if text:
                print(f"{line_idx:<4} | {conf:>10.1%}   | {text}")

        print("\n--- COMBINED EXTRACTED TEXT ---")
        print(full_text.strip())
        print("\n")

    except Exception as e:
        print(f"[Error] Failed to process {fname}: {e}")
