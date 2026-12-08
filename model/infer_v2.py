#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from ultralytics import YOLO

from prelabel_core import (
    CLASS_NAMES,
    classify_candidates,
    draw_preview,
    load_classifier,
    select_final,
    suppress_isolated_low_evidence,
)
from feeler_fallback import (
    find_feeler_with_sliced_fallback,
    load_feeler_gate,
    suppress_low_context_false_feelers,
)


ROOT = Path(__file__).resolve().parent


def load_normalized(path: Path, max_side: int):
    with Image.open(path) as raw:
        original = ImageOps.exif_transpose(raw).convert("RGB")
    original_size = original.size
    normalized = original.copy()
    if max(normalized.size) > max_side:
        normalized.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    image = cv2.cvtColor(np.asarray(normalized), cv2.COLOR_RGB2BGR)
    return image, original, original_size, normalized.size


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-stage tool detection with deduplicated counting.")
    parser.add_argument("--image", "-i", type=Path, required=True)
    parser.add_argument("--out", "-o", type=Path, default=ROOT / "outputs_v2")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-side", type=int, default=1920)
    parser.add_argument("--det-conf", type=float, default=0.02)
    parser.add_argument("--imgsz", type=int, nargs="+", default=[1280, 1920])
    parser.add_argument("--yolo-large", type=Path, default=ROOT / "weights/yolo_large.pt")
    parser.add_argument("--classifier", type=Path, default=ROOT / "weights/classifier.pt")
    parser.add_argument("--feeler-gate", type=Path, default=ROOT / "weights/feeler_gate.pt")
    args = parser.parse_args()

    for path in (args.image, args.yolo_large, args.classifier, args.feeler_gate):
        if not path.is_file():
            raise SystemExit(f"missing: {path}")

    image, original, original_size, normalized_size = load_normalized(args.image, args.max_side)
    width, height = normalized_size
    detector = YOLO(str(args.yolo_large))
    classifier, transform, checkpoint = load_classifier(args.classifier, args.device)
    feeler_gate, feeler_transform, feeler_checkpoint = load_feeler_gate(
        args.feeler_gate, args.device
    )
    raw_candidates = []
    for inference_scale in args.imgsz:
        result = detector.predict(
            image,
            imgsz=inference_scale,
            conf=args.det_conf,
            iou=0.50,
            device=args.device,
            verbose=False,
        )[0]
        for box in result.boxes:
            class_id = int(box.cls)
            raw_candidates.append(
                {
                    "xyxy": box.xyxy.cpu().numpy().reshape(-1).tolist(),
                    "det_class_id": class_id,
                    "det_name": CLASS_NAMES[class_id],
                    "det_conf": float(box.conf),
                    "inference_scale": inference_scale,
                }
            )
    classifications = classify_candidates(
        classifier, transform, checkpoint, image, raw_candidates, args.device
    )
    candidates = []
    for candidate, classification in zip(raw_candidates, classifications):
        top = classification[0]
        candidates.append(
            {
                **candidate,
                "class_id": top["class_id"],
                "name": CLASS_NAMES[top["class_id"]],
                "cls_conf": top["confidence"],
                "cls_top2": classification,
            }
        )
    detections = select_final(candidates, width * height)
    detections = suppress_isolated_low_evidence(detections)
    detections, suppressed_feelers = suppress_low_context_false_feelers(
        detections,
        image,
        feeler_gate,
        feeler_transform,
        feeler_checkpoint,
        args.device,
    )
    fallback_detection, fallback_debug = find_feeler_with_sliced_fallback(
        detector,
        original,
        detections,
        normalized_size,
        feeler_gate,
        feeler_transform,
        feeler_checkpoint,
        args.device,
    )
    if fallback_detection:
        detections.append(fallback_detection)
        detections.sort(key=lambda item: (item["class_id"], item["xyxy"][0]))

    scale_x = original_size[0] / width
    scale_y = original_size[1] / height
    serialized = []
    for detection in detections:
        item = {
            "class_id": detection["class_id"],
            "name": detection["name"],
            "confidence": detection["cls_conf"],
            "detector_confidence": detection["det_conf"],
            "inference_scale": detection["inference_scale"],
            "feeler_fallback": detection.get("feeler_fallback", False),
            "xyxy_normalized_image": [round(value, 2) for value in detection["xyxy"]],
            "xyxy_original_image": [
                round(detection["xyxy"][0] * scale_x, 2),
                round(detection["xyxy"][1] * scale_y, 2),
                round(detection["xyxy"][2] * scale_x, 2),
                round(detection["xyxy"][3] * scale_y, 2),
            ],
        }
        serialized.append(item)
    counts = Counter(item["name"] for item in serialized)
    report = {
        "image": str(args.image),
        "original_size": list(original_size),
        "inference_size": [width, height],
        "inference_scales": args.imgsz,
        "candidate_threshold": args.det_conf,
        "total": len(serialized),
        "counts": dict(counts),
        "detections": serialized,
        "suppressed_feelers": suppressed_feelers,
        "feeler_fallback": fallback_debug,
    }

    args.out.mkdir(parents=True, exist_ok=True)
    normalized_path = args.out / f"{args.image.stem}_normalized.jpg"
    cv2.imwrite(str(normalized_path), image)
    preview_path = args.out / f"{args.image.stem}_result.jpg"
    draw_preview(normalized_path, detections, preview_path)
    normalized_path.unlink(missing_ok=True)
    report_path = args.out / f"{args.image.stem}_result.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    print(f"[saved] {preview_path}")
    print(f"[saved] {report_path}")


if __name__ == "__main__":
    main()
