from __future__ import annotations

import cv2
import numpy as np
import torch
from PIL import Image


FEELER_CLASS_ID = 4


class SquarePad:
    def __call__(self, image: Image.Image) -> Image.Image:
        side = max(image.size)
        result = Image.new("RGB", (side, side), (114, 114, 114))
        result.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
        return result


def load_feeler_gate(path, device):
    from torchvision import models, transforms

    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = models.resnet50(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval().to(device)
    transform = transforms.Compose([
        SquarePad(),
        transforms.Resize((checkpoint["imgsz"], checkpoint["imgsz"])),
        transforms.ToTensor(),
        transforms.Normalize(checkpoint["mean"], checkpoint["std"]),
    ])
    return model, transform, checkpoint


def _expanded_crop(image, box, context):
    x1, y1, x2, y2 = box
    width, height = max(2.0, x2 - x1), max(2.0, y2 - y1)
    center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
    return image.crop((
        max(0, int(center_x - width * (0.5 + context))),
        max(0, int(center_y - height * (0.5 + context))),
        min(image.width, int(center_x + width * (0.5 + context))),
        min(image.height, int(center_y + height * (0.5 + context))),
    ))


def _gate_probabilities(model, transform, checkpoint, image, candidates, device):
    if not candidates:
        return []
    crops = [_expanded_crop(image, item["xyxy"], checkpoint["context"]) for item in candidates]
    batch = torch.stack([transform(crop) for crop in crops]).to(device)
    with torch.no_grad():
        return torch.softmax(model(batch), dim=1)[:, 1].cpu().tolist()


def suppress_low_context_false_feelers(
    detections, normalized_bgr, gate_model, gate_transform, gate_checkpoint, device
):
    """Require extra evidence when a feeler is isolated in a sparse tool scene."""
    feelers = [item for item in detections if item["class_id"] == FEELER_CLASS_ID]
    other_count = len(detections) - len(feelers)
    if not feelers or other_count > 3:
        return detections, []

    image = Image.fromarray(cv2.cvtColor(normalized_bgr, cv2.COLOR_BGR2RGB))
    probabilities = _gate_probabilities(
        gate_model, gate_transform, gate_checkpoint, image, feelers, device
    )
    image_area = image.width * image.height
    kept, suppressed = [], []
    for detection, probability in zip(feelers, probabilities):
        x1, y1, x2, y2 = detection["xyxy"]
        area_fraction = (x2 - x1) * (y2 - y1) / image_area
        accepted = (
            probability >= 0.95
            and (area_fraction >= 0.0008 or detection["det_conf"] >= 0.50)
        )
        detection["feeler_gate_conf"] = probability
        if accepted:
            kept.append(detection)
        else:
            suppressed.append({
                "xyxy": detection["xyxy"],
                "det_conf": detection["det_conf"],
                "gate_conf": probability,
                "area_fraction": area_fraction,
                "reason": "low_context_false_positive_gate",
            })
    return [item for item in detections if item["class_id"] != FEELER_CLASS_ID] + kept, suppressed


def _positions(length, tile=640, overlap=0.25):
    if length <= tile:
        return [0]
    stride = round(tile * (1 - overlap))
    values = list(range(0, length - tile + 1, stride))
    if values[-1] != length - tile:
        values.append(length - tile)
    return values


def _iou(left, right):
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[2], right[2]), min(left[3], right[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    if not intersection:
        return 0.0
    left_area = (left[2] - left[0]) * (left[3] - left[1])
    right_area = (right[2] - right[0]) * (right[3] - right[1])
    return intersection / (left_area + right_area - intersection + 1e-9)


def _nms(candidates, threshold=0.45):
    kept = []
    for candidate in sorted(candidates, key=lambda item: item["det_conf"], reverse=True):
        if any(_iou(candidate["xyxy"], previous["xyxy"]) >= threshold for previous in kept):
            continue
        kept.append(candidate)
    return kept


def find_feeler_with_sliced_fallback(
    detector,
    original_image,
    base_detections,
    normalized_size,
    gate_model,
    gate_transform,
    gate_checkpoint,
    device,
):
    """Run class-specific low-threshold search only in multi-tool scenes missing class 4."""
    if any(item["class_id"] == FEELER_CLASS_ID for item in base_detections):
        return None, {"triggered": False, "reason": "base_feeler_present"}
    if len(base_detections) < 5:
        return None, {"triggered": False, "reason": "insufficient_tool_context"}

    image = original_image.copy()
    if max(image.size) > 2560:
        image.thumbnail((2560, 2560), Image.Resampling.LANCZOS)
    array = np.asarray(image)
    tiles, origins = [], []
    for y in _positions(image.height):
        for x in _positions(image.width):
            tiles.append(cv2.cvtColor(array[y:y + 640, x:x + 640], cv2.COLOR_RGB2BGR))
            origins.append((x, y))

    predictions = detector.predict(
        tiles, imgsz=1280, conf=0.001, iou=0.50, device=device, verbose=False
    )
    candidates = []
    for prediction, (offset_x, offset_y) in zip(predictions, origins):
        for box in prediction.boxes:
            if int(box.cls) != FEELER_CLASS_ID:
                continue
            x1, y1, x2, y2 = box.xyxy.cpu().numpy().reshape(-1).tolist()
            candidates.append({
                "xyxy": [x1 + offset_x, y1 + offset_y, x2 + offset_x, y2 + offset_y],
                "det_conf": float(box.conf),
                "source": "feeler_slice_640",
            })

    standard = detector.predict(
        cv2.cvtColor(array, cv2.COLOR_RGB2BGR), imgsz=1280, conf=0.001,
        iou=0.50, device=device, verbose=False,
    )[0]
    for box in standard.boxes:
        if int(box.cls) == FEELER_CLASS_ID:
            candidates.append({
                "xyxy": box.xyxy.cpu().numpy().reshape(-1).tolist(),
                "det_conf": float(box.conf),
                "source": "feeler_standard_low_threshold",
            })

    candidates = _nms(candidates)
    probabilities = _gate_probabilities(
        gate_model, gate_transform, gate_checkpoint, image, candidates, device
    )
    accepted = []
    for candidate, probability in zip(candidates, probabilities):
        x1, y1, x2, y2 = candidate["xyxy"]
        area_fraction = (x2 - x1) * (y2 - y1) / (image.width * image.height)
        strong = (
            candidate["det_conf"] >= 0.10
            and probability >= 0.90
            and area_fraction <= 0.00050
        )
        weak_tiny = (
            0.005 <= candidate["det_conf"] < 0.10
            and 0.05 <= probability <= 0.65
            and area_fraction <= 0.00025
        )
        candidate["gate_conf"] = probability
        candidate["area_fraction"] = area_fraction
        candidate["acceptance"] = "strong" if strong else "weak_tiny" if weak_tiny else None
        if strong or weak_tiny:
            accepted.append(candidate)

    debug = {
        "triggered": True,
        "tile_count": len(tiles),
        "candidate_count": len(candidates),
        "accepted_count": len(accepted),
        "candidates": sorted(candidates, key=lambda item: item["det_conf"], reverse=True)[:20],
    }
    if not accepted:
        debug["reason"] = "no_candidate_passed_suppression"
        return None, debug

    selected = max(
        accepted,
        key=lambda item: (item["acceptance"] == "strong", item["det_conf"]),
    )
    scale_x = normalized_size[0] / image.width
    scale_y = normalized_size[1] / image.height
    detection = {
        "xyxy": [
            selected["xyxy"][0] * scale_x,
            selected["xyxy"][1] * scale_y,
            selected["xyxy"][2] * scale_x,
            selected["xyxy"][3] * scale_y,
        ],
        "det_class_id": FEELER_CLASS_ID,
        "det_name": "feeler_gauge",
        "det_conf": selected["det_conf"],
        "inference_scale": "feeler_fallback_640+1280",
        "class_id": FEELER_CLASS_ID,
        "name": "feeler_gauge",
        "cls_conf": selected["gate_conf"],
        "feeler_fallback": True,
        "fallback_acceptance": selected["acceptance"],
    }
    debug["selected"] = selected
    return detection, debug
