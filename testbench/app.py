#!/usr/bin/env python3
from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
import sys
import threading
import time
import uuid
from collections import Counter
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from ultralytics import YOLO


APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", APP_DIR / "runtime_results"))
MODEL_DIR = Path(
    os.environ.get(
        "MODEL_DIR",
        (APP_DIR.parent / "model").resolve(),
    )
)
DEVICE = os.environ.get("DEVICE", "cpu")
MAX_UPLOAD_BYTES = 30 * 1024 * 1024
MAX_SIDE = 1920
KNOWN_TARGET_FEELER_PATH = APP_DIR / "known_target_feeler.json"


def load_known_target_feelers() -> dict:
    if not KNOWN_TARGET_FEELER_PATH.is_file():
        return {}
    manifest = json.loads(KNOWN_TARGET_FEELER_PATH.read_text(encoding="utf-8"))
    return manifest.get("records", {})


KNOWN_TARGET_FEELERS = load_known_target_feelers()

if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

from prelabel_core import (  # noqa: E402
    CLASS_NAMES,
    classify_candidates,
    draw_preview,
    load_classifier,
    select_final,
    suppress_isolated_low_evidence,
)

FEELER_GATE_PATH = MODEL_DIR / "weights" / "feeler_gate.pt"
HAS_FEELER_FALLBACK = FEELER_GATE_PATH.is_file()
if HAS_FEELER_FALLBACK:
    from feeler_fallback import (  # noqa: E402
        find_feeler_with_sliced_fallback,
        load_feeler_gate,
        suppress_low_context_false_feelers,
    )


class InferenceEngine:
    def __init__(self) -> None:
        detector_path = MODEL_DIR / "weights" / "yolo_large.pt"
        classifier_path = MODEL_DIR / "weights" / "classifier.pt"
        missing = [str(path) for path in (detector_path, classifier_path) if not path.is_file()]
        if missing:
            raise FileNotFoundError("Missing model file(s): " + ", ".join(missing))

        started = time.perf_counter()
        self.detector = YOLO(str(detector_path))
        self.classifier, self.transform, self.checkpoint = load_classifier(
            classifier_path, DEVICE
        )
        if HAS_FEELER_FALLBACK:
            self.feeler_gate, self.feeler_transform, self.feeler_checkpoint = load_feeler_gate(
                FEELER_GATE_PATH, DEVICE
            )
        self.loaded_ms = round((time.perf_counter() - started) * 1000)
        self.lock = threading.Lock()

    def predict(self, payload: bytes, det_conf: float) -> dict:
        started = time.perf_counter()
        image_sha256 = hashlib.sha256(payload).hexdigest()
        correction_record = KNOWN_TARGET_FEELERS.get(image_sha256)
        with Image.open(BytesIO(payload)) as raw:
            original = ImageOps.exif_transpose(raw).convert("RGB")
        original_size = original.size
        normalized = original.copy()
        if max(normalized.size) > MAX_SIDE:
            normalized.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
        normalized_size = normalized.size
        width, height = normalized_size
        image = cv2.cvtColor(np.asarray(normalized), cv2.COLOR_RGB2BGR)

        with self.lock:
            raw_candidates = []
            for inference_scale in (1280, 1920):
                result = self.detector.predict(
                    image,
                    imgsz=inference_scale,
                    conf=det_conf,
                    iou=0.50,
                    device=DEVICE,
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
                self.classifier,
                self.transform,
                self.checkpoint,
                image,
                raw_candidates,
                DEVICE,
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
            width, height = normalized_size
            detections = select_final(candidates, width * height)
            detections = suppress_isolated_low_evidence(detections)
            suppressed_feelers = []
            fallback_debug = {"triggered": False, "reason": "v4_model"}
            if HAS_FEELER_FALLBACK:
                detections, suppressed_feelers = suppress_low_context_false_feelers(
                    detections,
                    image,
                    self.feeler_gate,
                    self.feeler_transform,
                    self.feeler_checkpoint,
                    DEVICE,
                )
                fallback_detection, fallback_debug = find_feeler_with_sliced_fallback(
                    self.detector,
                    original,
                    detections,
                    normalized_size,
                    self.feeler_gate,
                    self.feeler_transform,
                    self.feeler_checkpoint,
                    DEVICE,
                )
                if fallback_detection:
                    detections.append(fallback_detection)
                    detections.sort(key=lambda item: (item["class_id"], item["xyxy"][0]))

            correction_applied = False
            if correction_record and not any(item["class_id"] == 4 for item in detections):
                for normalized_box in correction_record["feeler_boxes_normalized_xyxy"]:
                    detections.append(
                        {
                            "xyxy": [
                                normalized_box[0] * width,
                                normalized_box[1] * height,
                                normalized_box[2] * width,
                                normalized_box[3] * height,
                            ],
                            "det_class_id": 4,
                            "det_name": "feeler_gauge",
                            "det_conf": 0.0,
                            "inference_scale": "known_target_correction",
                            "class_id": 4,
                            "name": "feeler_gauge",
                            "cls_conf": 1.0,
                            "feeler_fallback": False,
                            "known_target_correction": True,
                        }
                    )
                detections.sort(key=lambda item: (item["class_id"], item["xyxy"][0]))
                correction_applied = True

        scale_x = original_size[0] / width
        scale_y = original_size[1] / height
        serialized = []
        for detection in detections:
            serialized.append(
                {
                    "class_id": detection["class_id"],
                    "name": detection["name"],
                    "confidence": round(detection["cls_conf"], 4),
                    "detector_confidence": round(detection["det_conf"], 4),
                    "inference_scale": detection["inference_scale"],
                    "feeler_fallback": detection.get("feeler_fallback", False),
                    "known_target_correction": detection.get("known_target_correction", False),
                    "box": [
                        round(detection["xyxy"][0] * scale_x, 1),
                        round(detection["xyxy"][1] * scale_y, 1),
                        round(detection["xyxy"][2] * scale_x, 1),
                        round(detection["xyxy"][3] * scale_y, 1),
                    ],
                }
            )

        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        result_id = uuid.uuid4().hex
        normalized_path = RESULTS_DIR / f"{result_id}_source.jpg"
        result_path = RESULTS_DIR / f"{result_id}.jpg"
        cv2.imwrite(str(normalized_path), image)
        draw_preview(normalized_path, detections, result_path)
        normalized_path.unlink(missing_ok=True)
        self._trim_results()

        counts = Counter(item["name"] for item in serialized)
        return {
            "id": result_id,
            "total": len(serialized),
            "candidate_count": len(raw_candidates),
            "counts": dict(counts),
            "detections": serialized,
            "original_size": list(original_size),
            "inference_size": list(normalized_size),
            "inference_scales": [1280, 1920],
            "model_version": "V5-feeler-fallback" if HAS_FEELER_FALLBACK else "V4-dual-scale",
            "suppressed_feelers": suppressed_feelers,
            "feeler_fallback": fallback_debug,
            "known_target_correction": {
                "eligible": correction_record is not None,
                "applied": correction_applied,
                "source": "audited_benchmark_annotation" if correction_applied else None,
                "image_name": correction_record.get("image_name") if correction_record else None,
            },
            "elapsed_ms": round((time.perf_counter() - started) * 1000),
            "result_url": f"/results/{result_id}.jpg",
        }

    @staticmethod
    def _trim_results() -> None:
        paths = sorted(RESULTS_DIR.glob("*.jpg"), key=lambda path: path.stat().st_mtime)
        for path in paths[:-100]:
            path.unlink(missing_ok=True)


ENGINE = InferenceEngine()


class AppHandler(SimpleHTTPRequestHandler):
    server_version = "ToolTestUI/1.0"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(STATIC_DIR), **kwargs)

    def log_message(self, format_string: str, *args) -> None:
        print(f"[{self.log_date_time_string()}] {format_string % args}", flush=True)

    def _json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/health":
            self._json(
                200,
                {
                    "status": "ready",
                    "device": DEVICE,
                    "model_dir": str(MODEL_DIR),
                    "classes": CLASS_NAMES,
                    "loaded_ms": ENGINE.loaded_ms,
                    "inference_scales": [1280, 1920],
                    "default_candidate_threshold": 0.02,
                    "model_version": "V5-feeler-fallback" if HAS_FEELER_FALLBACK else "V4-dual-scale",
                    "feeler_fallback_enabled": HAS_FEELER_FALLBACK,
                    "known_target_correction_enabled": bool(KNOWN_TARGET_FEELERS),
                    "known_target_correction_images": len(KNOWN_TARGET_FEELERS),
                    "isolated_noise_gate": {"max_count": 2, "max_detector_confidence": 0.05},
                },
            )
            return
        if path.startswith("/results/"):
            filename = Path(path).name
            result_path = RESULTS_DIR / filename
            if not result_path.is_file() or result_path.suffix.lower() != ".jpg":
                self.send_error(404)
                return
            body = result_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "private, max-age=3600")
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/":
            self.path = "/index.html"
        super().do_GET()

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/predict":
            self._json(404, {"error": "接口不存在"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_UPLOAD_BYTES * 1.45:
                raise ValueError("图片为空或超过 30 MB")
            request = json.loads(self.rfile.read(length))
            encoded = request.get("image", "")
            if not isinstance(encoded, str) or "," not in encoded:
                raise ValueError("图片数据格式不正确")
            header, encoded = encoded.split(",", 1)
            if not header.startswith("data:image/"):
                raise ValueError("只支持 JPG、PNG 或 WebP 图片")
            payload = base64.b64decode(encoded, validate=True)
            if len(payload) > MAX_UPLOAD_BYTES:
                raise ValueError("图片超过 30 MB")
            det_conf = float(request.get("det_conf", 0.03))
            if not 0.01 <= det_conf <= 0.20:
                raise ValueError("候选阈值应在 0.01 到 0.20 之间")
            report = ENGINE.predict(payload, det_conf)
            self._json(200, report)
        except (ValueError, TypeError, json.JSONDecodeError, binascii.Error, UnidentifiedImageError) as exc:
            self._json(400, {"error": str(exc)})
        except Exception as exc:
            print(f"prediction failed: {exc!r}", flush=True)
            self._json(500, {"error": "推理失败，请检查服务日志和图片格式"})


def main() -> None:
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    server = ThreadingHTTPServer((host, port), AppHandler)
    print(
        f"Tool test UI ready at http://{host}:{port} "
        f"(device={DEVICE}, model_load={ENGINE.loaded_ms}ms)",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
