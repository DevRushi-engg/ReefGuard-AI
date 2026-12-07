"""Coral region detection service via ONNX Runtime (v0.3 R5 / Phase 4)."""
from __future__ import annotations

import datetime as dt
import hashlib
from io import BytesIO
import json
import logging
from pathlib import Path
import time
from typing import Any
import uuid

import cv2
import numpy as np
from PIL import Image, ImageDraw
from sqlalchemy.orm import Session

from app.config import Settings
from app.exceptions import AppError
from app.models import Upload
from app.schemas.detection import DetectionBox, DetectionRequest, DetectionResponse
from app.services.preprocessing import load_saved_preprocessing_metadata
from app.services.storage import (
    atomic_write_bytes,
    create_artifact_record,
    resolve_artifact_path,
)
from app.services.vision import VisionClassifier

logger = logging.getLogger(__name__)

COCO_FORBIDDEN_LABELS = {"person", "bicycle", "car", "motorcycle", "airplane", "bus"}
DEFAULT_CONF_THRESHOLD = 0.25
DEFAULT_IOU_THRESHOLD = 0.45


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _render_detection_overlay_png(
    width: int, height: int, boxes: list[DetectionBox]
) -> bytes:
    """Render translucent RGBA bounding-box overlay matching (width, height)."""
    im = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    stroke_px = max(2, min(5, round(max(width, height) / 400)))
    for b in boxes:
        x0 = max(0, int(round(b.x * width)))
        y0 = max(0, int(round(b.y * height)))
        x1 = min(width - 1, int(round((b.x + b.w) * width)))
        y1 = min(height - 1, int(round((b.y + b.h) * height)))
        draw.rectangle([x0, y0, x1, y1], outline=(8, 185, 190, 235), width=stroke_px)
        draw.rectangle([x0, y0, x1, y1], fill=(8, 127, 131, 36))
    buf = BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


class CoralDetectorService:
    """Thread-safe ONNX coral detector sharing VisionClassifier's single-worker lane."""

    def __init__(self, settings: Settings, vision: VisionClassifier) -> None:
        self._settings = settings
        self._vision = vision
        self._status: str = (
            "disabled" if not settings.enable_coral_detection else "unavailable"
        )
        self._error_code: str | None = (
            "DETECTION_UNAVAILABLE" if not settings.enable_coral_detection else None
        )
        self._session: Any = None
        self._input_name: str | None = None
        self._imgsz: int = 640
        self._classes: list[str] = ["hard_coral"]
        self._model_id: str = "yolo11n-coral-onnx"
        self._revision: str = "unconfigured"
        self._license: str = "AGPL-3.0"
        self._sha256: str | None = None
        self._gate_passed: bool = False

    @property
    def status(self) -> str:
        return self._status

    @property
    def error_code(self) -> str | None:
        return self._error_code

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def revision(self) -> str:
        return self._revision

    @property
    def license(self) -> str:
        return self._license

    @property
    def gate_passed(self) -> bool:
        return self._gate_passed

    @property
    def is_ready(self) -> bool:
        return (
            self._settings.enable_coral_detection
            and self._status == "ready"
            and self._session is not None
            and self._input_name is not None
        )

    def load(self) -> None:
        self._gate_passed = False
        if not self._settings.enable_coral_detection:
            self._status = "disabled"
            self._error_code = "DETECTION_UNAVAILABLE"
            return

        if self._settings.skip_model_load:
            self._status = "unavailable"
            self._error_code = "DETECTION_LOAD_SKIPPED"
            return

        weights_path = self._settings.detector_weights_path
        if weights_path is None or not weights_path.is_file():
            self._status = "unavailable"
            self._error_code = "DETECTION_WEIGHTS_MISSING"
            return

        if weights_path.suffix.lower() != ".onnx":
            self._status = "failed"
            self._error_code = "DETECTION_UNSAFE_FORMAT"
            logger.error("Refusing non-ONNX detector weights: %s", weights_path)
            return

        try:
            meta_path = weights_path.with_suffix(".json")
            meta: dict[str, Any] = {}
            if meta_path.is_file():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))

            actual_sha = _sha256_file(weights_path)
            expected_sha = meta.get("sha256")
            if expected_sha and str(expected_sha).lower() != actual_sha.lower():
                self._status = "failed"
                self._error_code = "DETECTION_CHECKSUM_MISMATCH"
                return

            classes = meta.get("classes") or ["hard_coral"]
            if not isinstance(classes, list) or not classes:
                classes = ["hard_coral"]
            lower_classes = {str(c).strip().lower() for c in classes}
            if len(classes) == 80 or lower_classes & COCO_FORBIDDEN_LABELS:
                self._status = "failed"
                self._error_code = "DETECTION_GENERIC_COCO_PROHIBITED"
                logger.error("Generic COCO detector weights are prohibited.")
                return

            import onnxruntime as ort

            sess = ort.InferenceSession(
                str(weights_path), providers=["CPUExecutionProvider"]
            )
            inputs = sess.get_inputs()
            outputs = sess.get_outputs()
            if (
                not inputs
                or len(outputs) < 1
                or outputs[0].shape is None
                or len(outputs[0].shape) != 3
            ):
                self._session = None
                self._input_name = None
                self._status = "failed"
                self._error_code = "DETECTION_SCHEMA_MISMATCH"
                logger.error("ONNX detector output shape invalid: %s", [o.shape for o in outputs])
                return

            ch = outputs[0].shape[1]
            if not isinstance(ch, int) or ch < 5:
                self._session = None
                self._input_name = None
                self._status = "failed"
                self._error_code = "DETECTION_SCHEMA_MISMATCH"
                logger.error("ONNX detector channel dimension invalid: %r", ch)
                return

            num_classes = ch - 4
            if num_classes == 80:
                self._session = None
                self._input_name = None
                self._status = "failed"
                self._error_code = "DETECTION_GENERIC_COCO_PROHIBITED"
                logger.error("Generic 80-class COCO ONNX detector graph is prohibited.")
                return

            if num_classes != len(classes):
                self._session = None
                self._input_name = None
                self._status = "failed"
                self._error_code = "DETECTION_SCHEMA_MISMATCH"
                logger.error(
                    "ONNX detector channel count (%d classes) does not match configured classes (%d).",
                    num_classes,
                    len(classes),
                )
                return

            inp = inputs[0]
            self._session = sess
            self._input_name = inp.name
            self._imgsz = int(meta.get("imgsz", 640))
            self._classes = [str(c) for c in classes]
            self._model_id = str(meta.get("modelId", "yolo11n-coral-onnx"))
            self._revision = str(meta.get("revision", actual_sha[:12]))
            self._license = str(meta.get("license", "AGPL-3.0"))
            self._sha256 = actual_sha
            self._gate_passed = bool(meta.get("gatePassed", False))
            self._status = "ready"
            self._error_code = None
            logger.info("Loaded ONNX coral detector %s (%s)", self._model_id, actual_sha[:12])
        except Exception:
            self._session = None
            self._input_name = None
            self._gate_passed = False
            self._status = "failed"
            self._error_code = "DETECTION_LOAD_FAILED"
            logger.exception("Non-fatal coral detector load failure")

    def _infer_sync(
        self, rgb_image: Image.Image, conf_threshold: float
    ) -> tuple[list[DetectionBox], float]:
        orig_w, orig_h = rgb_image.size
        imgsz = self._imgsz

        # Aspect-preserving 114-padded letterbox matching Ultralytics predict/val
        r = min(float(imgsz) / float(orig_h), float(imgsz) / float(orig_w))
        new_unpad_w = max(1, int(round(orig_w * r)))
        new_unpad_h = max(1, int(round(orig_h * r)))
        pad_left = max(0, int(round((imgsz - new_unpad_w) / 2.0 - 0.1)))
        pad_top = max(0, int(round((imgsz - new_unpad_h) / 2.0 - 0.1)))
        pad_right = max(0, imgsz - new_unpad_w - pad_left)
        pad_bottom = max(0, imgsz - new_unpad_h - pad_top)

        img_np = np.asarray(rgb_image, dtype=np.uint8)
        if (orig_w, orig_h) != (new_unpad_w, new_unpad_h):
            resized_np = cv2.resize(
                img_np, (new_unpad_w, new_unpad_h), interpolation=cv2.INTER_LINEAR
            )
        else:
            resized_np = img_np
        letterboxed = cv2.copyMakeBorder(
            resized_np,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )
        arr = letterboxed.astype(np.float32).transpose(2, 0, 1)[None, ...] / 255.0

        t0 = time.perf_counter()
        raw = self._session.run(None, {self._input_name: arr})[0][0]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # Expect (4 + nc, num_anchors) matching configured classes
        if (
            raw.ndim != 2
            or raw.shape[0] < 5
            or (raw.shape[0] - 4) != len(self._classes)
        ):
            raise AppError(
                status_code=500,
                code="DETECTION_OUTPUT_INVALID",
                message="Detector returned unexpected tensor shape.",
            )

        cls_scores = raw[4:, :]
        best_cls = np.argmax(cls_scores, axis=0)
        best_conf = cls_scores[best_cls, np.arange(cls_scores.shape[1])]
        keep = best_conf >= conf_threshold
        if not np.any(keep):
            return [], elapsed_ms

        cx_lb = raw[0, keep]
        cy_lb = raw[1, keep]
        bw_lb = raw[2, keep]
        bh_lb = raw[3, keep]

        x1_orig = np.clip((cx_lb - bw_lb / 2.0 - float(pad_left)) / r, 0.0, float(orig_w))
        y1_orig = np.clip((cy_lb - bh_lb / 2.0 - float(pad_top)) / r, 0.0, float(orig_h))
        x2_orig = np.clip((cx_lb + bw_lb / 2.0 - float(pad_left)) / r, 0.0, float(orig_w))
        y2_orig = np.clip((cy_lb + bh_lb / 2.0 - float(pad_top)) / r, 0.0, float(orig_h))

        valid = (x2_orig > x1_orig) & (y2_orig > y1_orig)
        if not np.any(valid):
            return [], elapsed_ms

        x1_orig = x1_orig[valid]
        y1_orig = y1_orig[valid]
        x2_orig = x2_orig[valid]
        y2_orig = y2_orig[valid]
        kept_conf = best_conf[keep][valid]
        kept_cls = best_cls[keep][valid]

        xywh_px = [
            [
                float(x1_orig[i]),
                float(y1_orig[i]),
                float(x2_orig[i] - x1_orig[i]),
                float(y2_orig[i] - y1_orig[i]),
            ]
            for i in range(len(kept_conf))
        ]
        idxs = cv2.dnn.NMSBoxes(
            xywh_px, kept_conf.tolist(), conf_threshold, DEFAULT_IOU_THRESHOLD
        )
        boxes: list[DetectionBox] = []
        if len(idxs) > 0:
            flat_idxs = sorted(
                np.array(idxs).flatten().tolist(),
                key=lambda i: -float(kept_conf[i]),
            )
            for out_idx, idx in enumerate(flat_idxs[:50]):
                x0_norm = float(x1_orig[idx] / float(orig_w))
                y0_norm = float(y1_orig[idx] / float(orig_h))
                x1_norm = float(x2_orig[idx] / float(orig_w))
                y1_norm = float(y2_orig[idx] / float(orig_h))
                x0 = max(0.0, min(0.999, x0_norm))
                y0 = max(0.0, min(0.999, y0_norm))
                x1 = min(1.0, max(x0 + 1e-4, x1_norm))
                y1 = min(1.0, max(y0 + 1e-4, y1_norm))
                nx = round(x0, 6)
                ny = round(y0, 6)
                nw = round(min(1.0 - nx, max(1e-4, x1 - nx)), 6)
                nh = round(min(1.0 - ny, max(1e-4, y1 - ny)), 6)
                cid = int(kept_cls[idx])
                lbl = (
                    self._classes[cid]
                    if 0 <= cid < len(self._classes)
                    else "hard_coral"
                )
                boxes.append(
                    DetectionBox(
                        id=f"det-{out_idx + 1}",
                        x=nx,
                        y=ny,
                        w=nw,
                        h=nh,
                        confidence=round(float(kept_conf[idx]), 4),
                        label=lbl,
                    )
                )
        return boxes, elapsed_ms

    async def detect_upload(
        self,
        db: Session,
        *,
        upload: Upload,
        request_payload: DetectionRequest | None = None,
        owner_id: uuid.UUID | None = None,
    ) -> DetectionResponse:
        if not self._settings.enable_coral_detection:
            raise AppError(
                status_code=503,
                code="DETECTION_UNAVAILABLE",
                message="Coral region detection is currently disabled.",
            )
        if not self.is_ready:
            raise AppError(
                status_code=503,
                code=self._error_code or "DETECTION_UNAVAILABLE",
                message="Coral region detection model is currently unavailable.",
            )
        if upload.artifact is None:
            raise AppError(
                status_code=404,
                code="UPLOAD_ARTIFACT_MISSING",
                message="Upload artifact is missing.",
            )
        preview_path = resolve_artifact_path(
            self._settings.data_dir, upload.artifact.relative_path
        )
        if not preview_path.is_file():
            raise AppError(
                status_code=404,
                code="UPLOAD_ARTIFACT_MISSING",
                message="Upload image file is missing on disk.",
            )

        conf = (
            request_payload.confidence_threshold
            if request_payload and request_payload.confidence_threshold is not None
            else DEFAULT_CONF_THRESHOLD
        )

        preprocess_meta: dict[str, Any] | None = None
        if request_payload and request_payload.preprocess_id is not None:
            preprocess_meta = load_saved_preprocessing_metadata(
                self._settings.data_dir, request_payload.preprocess_id, upload.id
            )

        with Image.open(preview_path) as im:
            rgb = im.convert("RGB")
        orig_w, orig_h = rgb.size

        boxes, elapsed_ms = await self._vision.run_exclusive(
            lambda: self._infer_sync(rgb, conf)
        )

        det_id = uuid.uuid4()
        overlay_bytes = _render_detection_overlay_png(orig_w, orig_h, boxes)
        overlay_artifact = create_artifact_record(
            db,
            data_dir=self._settings.data_dir,
            kind="detection_overlay",
            relative_path=f"det/{det_id}_overlay.png",
            content_type="image/png",
            data=overlay_bytes,
            owner_id=owner_id if owner_id is not None else upload.owner_id,
        )
        db.commit()

        warnings_list = [
            "Coral detection boxes are localization candidates only; user confirmation of hard-coral ROIs remains mandatory before M1 classification.",
        ]
        if preprocess_meta is not None:
            warnings_list.append(
                "Detection ran on original EXIF-stripped RGB image; preprocessId was recorded for inspection provenance only."
            )
        if not boxes:
            warnings_list.append(
                f"No coral regions exceeded confidence threshold {conf:.2f}; lower threshold or draw ROI manually."
            )

        resp = DetectionResponse(
            detection_id=det_id,
            upload_id=upload.id,
            width=orig_w,
            height=orig_h,
            model_id=self.model_id,
            revision=self.revision,
            confidence_threshold=conf,
            boxes=boxes,
            overlay_url=f"/api/v1/artifacts/{overlay_artifact.id}",
            elapsed_ms=elapsed_ms,
            warnings=warnings_list,
        )

        meta_path = resolve_artifact_path(self._settings.data_dir, f"det/{det_id}.json")
        meta_payload: dict[str, Any] = {
            **resp.model_dump(mode="json", by_alias=True),
            "sha256": self._sha256,
            "preprocessId": str(request_payload.preprocess_id)
            if request_payload and request_payload.preprocess_id is not None
            else None,
            "createdAt": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        if preprocess_meta is not None:
            meta_payload["preprocessing"] = preprocess_meta
        atomic_write_bytes(
            meta_path,
            json.dumps(meta_payload, indent=2).encode("utf-8"),
        )
        return resp


def load_saved_detection_metadata(
    data_dir: Path, detection_id: uuid.UUID, upload_id: uuid.UUID
) -> dict[str, Any]:
    meta_path = resolve_artifact_path(data_dir, f"det/{detection_id}.json")
    if not meta_path.is_file():
        raise AppError(
            status_code=404,
            code="DETECTION_NOT_FOUND",
            message="Referenced detectionId was not found.",
            field="detectionId",
        )
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    if data.get("uploadId") != str(upload_id):
        raise AppError(
            status_code=422,
            code="DETECTION_UPLOAD_MISMATCH",
            message="detectionId does not belong to the specified uploadId.",
            field="detectionId",
        )
    return data
