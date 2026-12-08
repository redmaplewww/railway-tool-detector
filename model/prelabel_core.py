from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from ultralytics import YOLO


CLASS_NAMES = {
    0: "adjustable_wrench_12",
    1: "adjustable_wrench_18",
    2: "combination_pliers",
    3: "chipping_hammer",
    4: "feeler_gauge",
    5: "cable_grip",
    6: "angle_grinder",
    7: "die_grinder",
    8: "blower",
    9: "torque_wrench",
    10: "long_pick_hammer",
    11: "impact_wrench",
    12: "track_gauge",
}
NAME_TO_ID = {name: class_id for class_id, name in CLASS_NAMES.items()}


def image_number(path: Path) -> int:
    match = re.search(r"(\d+)", path.stem)
    if not match:
        raise ValueError(f"No numeric id in {path.name}")
    return int(match.group(1))


def normalize_image(source: Path, target: Path, max_side: int) -> tuple[int, int]:
    with Image.open(source) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")
    if max(image.size) > max_side:
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target, quality=94, subsampling=0, optimize=True)
    return image.size


def area(box: list[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def iou(left: list[float], right: list[float]) -> float:
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[2], right[2]), min(left[3], right[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if intersection <= 0:
        return 0.0
    return intersection / (area(left) + area(right) - intersection + 1e-9)


class SquarePad:
    def __call__(self, image):
        from PIL import Image as PILImage

        width, height = image.size
        side = max(width, height)
        result = PILImage.new("RGB", (side, side), (114, 114, 114))
        result.paste(image, ((side - width) // 2, (side - height) // 2))
        return result


def load_classifier(path: Path, device: str):
    from torchvision import models, transforms

    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = getattr(models, checkpoint["arch"])(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, len(checkpoint["idx_to_cid"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval().to(device)
    transform = transforms.Compose(
        [
            transforms.ToPILImage(),
            SquarePad(),
            transforms.Resize((checkpoint["imgsz"], checkpoint["imgsz"])),
            transforms.ToTensor(),
            transforms.Normalize(checkpoint["mean"], checkpoint["std"]),
        ]
    )
    return model, transform, checkpoint


def classify_candidates(model, transform, checkpoint, image, candidates, device, batch_size=64):
    crops = []
    for candidate in candidates:
        x1, y1, x2, y2 = candidate["xyxy"]
        pad_x, pad_y = (x2 - x1) * 0.12, (y2 - y1) * 0.12
        x1 = max(0, int(x1 - pad_x))
        y1 = max(0, int(y1 - pad_y))
        x2 = min(image.shape[1], int(x2 + pad_x))
        y2 = min(image.shape[0], int(y2 + pad_y))
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            crop = np.zeros((8, 8, 3), dtype=np.uint8)
        crops.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))

    results = []
    with torch.no_grad():
        for start in range(0, len(crops), batch_size):
            batch = torch.stack([transform(crop) for crop in crops[start : start + batch_size]]).to(device)
            probabilities = torch.softmax(model(batch), dim=1)
            top = torch.topk(probabilities, k=min(2, probabilities.shape[1]), dim=1)
            for row in range(probabilities.shape[0]):
                values = []
                for rank in range(top.indices.shape[1]):
                    index = int(top.indices[row, rank])
                    class_id = int(checkpoint["idx_to_cid"][index])
                    values.append(
                        {
                            "class_id": class_id,
                            "name": checkpoint["names"][class_id],
                            "confidence": float(top.values[row, rank]),
                        }
                    )
                results.append(values)
    return results


def nms_agnostic(candidates, threshold=0.45):
    ordered = sorted(candidates, key=lambda item: item["score"], reverse=True)
    kept = []
    for candidate in ordered:
        if any(iou(candidate["xyxy"], previous["xyxy"]) >= threshold for previous in kept):
            continue
        kept.append(candidate)
    return kept


def select_final(candidates, image_area):
    allowed_detector_classes = {
        0: {0, 1, 2, 9},
        1: {0, 1, 2, 9},
        2: {2},
        3: {3, 9},
        4: {4},
        5: {5},
        6: {6},
        7: {7},
        8: {8},
        9: {9},
        10: {10},
        11: {7, 11},
        12: {9, 12},
    }
    minimum_classifier_confidence = {
        0: 0.48,
        1: 0.55,
        2: 0.80,
        3: 0.80,
        4: 0.80,
        5: 0.80,
        6: 0.80,
        7: 0.80,
        8: 0.80,
        9: 0.75,
        10: 0.75,
        11: 0.80,
        12: 0.80,
    }
    maximum_area_fraction = {
        0: 0.07,
        1: 0.10,
        2: 0.03,
        3: 0.04,
        4: 0.03,
        5: 0.16,
        6: 0.05,
        7: 0.05,
        8: 0.06,
        9: 0.08,
        10: 0.12,
        11: 0.05,
        12: 0.25,
    }
    filtered = []
    for candidate in candidates:
        fraction = area(candidate["xyxy"]) / image_area
        class_id = candidate["class_id"]
        if candidate["det_class_id"] not in allowed_detector_classes.get(class_id, {class_id}):
            continue
        same_class_closeup = (
            candidate["det_class_id"] == class_id
            and candidate["det_conf"] >= 0.015
            and candidate["cls_conf"] >= 0.90
            and fraction <= 0.65
        )
        if fraction < 0.00002 or (
            fraction > maximum_area_fraction[class_id] and not same_class_closeup
        ):
            continue
        if candidate["cls_conf"] < minimum_classifier_confidence[class_id]:
            continue
        candidate["score"] = candidate["cls_conf"] * math.sqrt(max(candidate["det_conf"], 0.005))
        filtered.append(candidate)

    filtered = nms_agnostic(filtered, 0.42)
    by_class = {}
    adjustable = []
    for candidate in filtered:
        if candidate["class_id"] in {0, 1}:
            adjustable.append(candidate)
            continue
        current = by_class.get(candidate["class_id"])
        if current is None or candidate["score"] > current["score"]:
            by_class[candidate["class_id"]] = candidate

    adjustable = nms_agnostic(adjustable, 0.30)
    explicit_12 = [item for item in adjustable if item["class_id"] == 0]
    explicit_18 = [item for item in adjustable if item["class_id"] == 1]
    if explicit_12 and explicit_18:
        adjustable = [explicit_12[0], explicit_18[0]]
    elif len(adjustable) >= 2:
        adjustable = sorted(
            adjustable[:2],
            key=lambda item: max(
                item["xyxy"][2] - item["xyxy"][0],
                item["xyxy"][3] - item["xyxy"][1],
            ),
        )
        adjustable[0]["class_id"] = 0
        adjustable[0]["name"] = CLASS_NAMES[0]
        adjustable[-1]["class_id"] = 1
        adjustable[-1]["name"] = CLASS_NAMES[1]
    elif adjustable:
        adjustable = adjustable[:1]

    final = list(by_class.values()) + adjustable
    return sorted(final, key=lambda item: (item["class_id"], item["xyxy"][0]))


def suppress_isolated_low_evidence(detections, confidence_threshold=0.05, max_count=2):
    """Reject weak isolated detections that match the environment-noise profile."""
    if detections and len(detections) <= max_count:
        strongest = max(item["det_conf"] for item in detections)
        if strongest < confidence_threshold:
            return []
    return detections


def write_yolo(path: Path, detections, width: int, height: int) -> None:
    lines = []
    for detection in detections:
        x1, y1, x2, y2 = detection["xyxy"]
        center_x = (x1 + x2) / 2 / width
        center_y = (y1 + y2) / 2 / height
        box_width = (x2 - x1) / width
        box_height = (y2 - y1) / height
        lines.append(
            f'{detection["class_id"]} {center_x:.6f} {center_y:.6f} {box_width:.6f} {box_height:.6f}'
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="ascii")


def draw_preview(image_path: Path, detections, output_path: Path) -> None:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    font = ImageFont.truetype(str(font_path), 22) if font_path.is_file() else ImageFont.load_default()
    colors = [
        "#ff3b30", "#ff9500", "#ffcc00", "#34c759", "#00c7be", "#32ade6", "#007aff",
        "#5856d6", "#af52de", "#ff2d55", "#a2845e", "#64d2ff", "#30d158",
    ]
    for detection in detections:
        box = tuple(round(value) for value in detection["xyxy"])
        color = colors[detection["class_id"] % len(colors)]
        known_target_correction = detection.get("known_target_correction", False)
        if detection["class_id"] == 4:
            color = "#ff4fd8" if known_target_correction else "#00fff0"
            locator_box = (
                max(0, box[0] - 10),
                max(0, box[1] - 10),
                min(image.width - 1, box[2] + 10),
                min(image.height - 1, box[3] + 10),
            )
            draw.rectangle(locator_box, outline="#102a2d", width=6)
            draw.rectangle(locator_box, outline=color, width=3)
            draw.rectangle(box, outline=color, width=2)
            label_anchor = locator_box
        else:
            draw.rectangle(box, outline=color, width=4)
            label_anchor = box
        if known_target_correction:
            label = f'{detection["class_id"]}:{detection["name"]} [KNOWN-TARGET CORRECTION]'
        else:
            label = f'{detection["class_id"]}:{detection["name"]} {detection["cls_conf"]:.2f}'
        label_box = draw.textbbox((0, 0), label, font=font)
        label_height = label_box[3] - label_box[1]
        label_y = max(0, label_anchor[1] - label_height - 5)
        text_box = draw.textbbox((label_anchor[0], label_y), label, font=font)
        draw.rectangle(text_box, fill=color)
        draw.text((label_anchor[0], label_y), label, fill="black", font=font)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
    image.save(output_path, quality=90, optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--classifier", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-side", type=int, default=1920)
    parser.add_argument("--det-conf", type=float, default=0.015)
    parser.add_argument("--start", type=int)
    parser.add_argument("--end", type=int)
    parser.add_argument("--numbers", type=str)
    args = parser.parse_args()

    images = sorted(path for path in args.source.glob("*") if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if args.start is not None:
        images = [path for path in images if image_number(path) >= args.start]
    if args.end is not None:
        images = [path for path in images if image_number(path) <= args.end]
    if args.numbers:
        selected_numbers = {int(value) for value in args.numbers.split(",")}
        images = [path for path in images if image_number(path) in selected_numbers]

    detector = YOLO(str(args.detector))
    classifier_model, transform, checkpoint = load_classifier(args.classifier, args.device)
    manifest = []
    class_counts = Counter()

    for index, source_path in enumerate(images, 1):
        number = image_number(source_path)
        normalized_path = args.output / "images" / source_path.name.lower()
        width, height = normalize_image(source_path, normalized_path, args.max_side)
        detections = []
        raw_candidates = []
        if number > 140:
            image = cv2.imread(str(normalized_path))
            prediction = detector.predict(
                image,
                imgsz=1280,
                conf=args.det_conf,
                iou=0.50,
                device=args.device,
                verbose=False,
            )[0]
            for box in prediction.boxes:
                raw_candidates.append(
                    {
                        "xyxy": box.xyxy.cpu().numpy().reshape(-1).tolist(),
                        "det_class_id": int(box.cls),
                        "det_name": CLASS_NAMES[int(box.cls)],
                        "det_conf": float(box.conf),
                    }
                )
            classifications = classify_candidates(
                classifier_model, transform, checkpoint, image, raw_candidates, args.device
            )
            candidates = []
            for candidate, classification in zip(raw_candidates, classifications):
                top = classification[0]
                candidates.append(
                    {
                        **candidate,
                        "class_id": top["class_id"],
                        "name": top["name"],
                        "cls_conf": top["confidence"],
                        "cls_top2": classification,
                    }
                )
            detections = select_final(candidates, width * height)

        label_path = args.output / "labels" / f"{normalized_path.stem}.txt"
        write_yolo(label_path, detections, width, height)
        preview_path = args.output / "previews" / f"{normalized_path.stem}.jpg"
        draw_preview(normalized_path, detections, preview_path)
        for detection in detections:
            class_counts[detection["class_id"]] += 1
        manifest.append(
            {
                "source": str(source_path),
                "image": str(normalized_path),
                "label": str(label_path),
                "preview": str(preview_path),
                "number": number,
                "is_environment_negative": number <= 140,
                "width": width,
                "height": height,
                "raw_candidate_count": len(raw_candidates),
                "detection_count": len(detections),
                "candidates": candidates if number > 140 else [],
                "detections": detections,
            }
        )
        if index % 10 == 0 or index == len(images):
            print(f"prelabeled {index}/{len(images)} {source_path.name} final={len(detections)}", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "source": str(args.source),
        "detector": str(args.detector),
        "classifier": str(args.classifier),
        "image_count": len(manifest),
        "class_names": CLASS_NAMES,
        "class_counts": {CLASS_NAMES[class_id]: class_counts[class_id] for class_id in CLASS_NAMES},
        "images": manifest,
    }
    (args.output / "prelabels.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report["class_counts"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
