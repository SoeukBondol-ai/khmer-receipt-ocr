"""End-to-end test script: YOLOv11 Layout Detection + Fine-tuned Khmer PaddleOCR Recognition.

Runs full-page receipt images through YOLOv11 -> crops detected bounding boxes ->
runs fine-tuned Khmer PaddleOCR -> prints structured receipt results.
"""

from __future__ import annotations

import glob
import math
import os

import cv2
import numpy as np
from paddle.inference import Config, create_predictor
from ultralytics import YOLO

# 1. Initialize PaddleOCR Inference Predictor
DICT_PATH = "model/paddleocr/dict_khmer.txt"
MODEL_JSON = "model/paddleocr/inference/inference.json"
MODEL_PARAMS = "model/paddleocr/inference/inference.pdiparams"

with open(DICT_PATH, "r", encoding="utf-8") as f:
    chars = [line.strip("\r\n") for line in f]
char_list = list(chars) + [" "]

config = Config(MODEL_JSON, MODEL_PARAMS)
config.disable_gpu()
config.set_cpu_math_library_num_threads(4)
paddle_predictor = create_predictor(config)
input_tensor = paddle_predictor.get_input_handle(paddle_predictor.get_input_names()[0])
output_tensor = paddle_predictor.get_output_handle(
    paddle_predictor.get_output_names()[0]
)


def decode_ctc(preds: np.ndarray) -> str:
    indices = np.argmax(preds, axis=-1)
    prev = 0
    res = []
    for idx in indices:
        if idx != 0 and idx != prev:
            if idx - 1 < len(char_list):
                res.append(char_list[idx - 1])
        prev = idx
    return "".join(res).strip()


def ocr_crop(crop_bgr: np.ndarray) -> str:
    h, w, _ = crop_bgr.shape
    if h == 0 or w == 0:
        return ""
    target_h, target_w = 48, 320
    ratio = w / float(h)
    resized_w = min(int(math.ceil(target_h * ratio)), target_w)
    resized = cv2.resize(crop_bgr, (resized_w, target_h))

    resized = resized.astype("float32") / 255.0
    resized = (resized - 0.5) / 0.5

    padded = np.zeros((target_h, target_w, 3), dtype="float32")
    padded[:, :resized_w, :] = resized

    chw = padded.transpose((2, 0, 1))[np.newaxis, ...]
    input_tensor.reshape([1, 3, target_h, target_w])
    input_tensor.copy_from_cpu(chw)
    paddle_predictor.run()
    preds = output_tensor.copy_to_cpu()[0]
    return decode_ctc(preds)


# 2. Load YOLO Model
YOLO_MODEL_PATH = "model/E_Invoice_YOLO_Model_V3.pt"
if not os.path.exists(YOLO_MODEL_PATH):
    YOLO_MODEL_PATH = "model/best.pt"

print(f"[*] Loading YOLO model from {YOLO_MODEL_PATH}...")
yolo_model = YOLO(YOLO_MODEL_PATH)


def process_receipt(img_path: str):
    print("\n" + "=" * 70)
    print(f"Receipt: {os.path.basename(img_path)}")
    print("=" * 70)

    orig_bgr = cv2.imread(img_path)
    if orig_bgr is None:
        print(f"[Error] Could not read image: {img_path}")
        return

    results = yolo_model.predict(source=img_path, conf=0.25, verbose=False)[0]
    names = results.names

    detections = []
    for box in results.boxes:
        cls_id = int(box.cls[0])
        class_name = names.get(cls_id, f"cls_{cls_id}")
        conf = float(box.conf[0])
        xyxy = box.xyxy[0].cpu().numpy().astype(int)
        x1, y1, x2, y2 = xyxy

        # Crop with small padding
        pad = 4
        h_img, w_img, _ = orig_bgr.shape
        cx1 = max(0, x1 - pad)
        cy1 = max(0, y1 - pad)
        cx2 = min(w_img, x2 + pad)
        cy2 = min(h_img, y2 + pad)

        crop = orig_bgr[cy1:cy2, cx1:cx2]
        text = ocr_crop(crop)

        detections.append(
            {
                "class": class_name,
                "conf": conf,
                "bbox": [int(x1), int(y1), int(x2), int(y2)],
                "text": text,
            }
        )

    # Display detections
    print(f"{'Class':<15} | {'Conf':<6} | {'OCR Extracted Text'}")
    print("-" * 70)
    for d in sorted(detections, key=lambda x: x["bbox"][1]):
        print(f"{d['class']:<15} | {d['conf']:<6.2f} | {d['text']}")


def main():
    test_dir = "/home/mondolreal/Downloads/Khmer Thermal Receipts -Hierarchical Layout Detection-.v3-receipt-v3-balanced.yolov11/test/images"
    test_images = sorted(glob.glob(f"{test_dir}/*.jpg"))[:5]

    if not test_images:
        print("[!] No test images found in dataset directory, checking storage...")
        test_images = sorted(glob.glob("storage/training/*.jpg"))[:5]

    print(
        f"[*] Found {len(test_images)} test receipt images. Running End-to-End Prediction...\n"
    )
    for img_path in test_images:
        process_receipt(img_path)


if __name__ == "__main__":
    main()
