"""SAM2.1 Hiera Tiny promptable segmentation service (v0.3 R2)."""
from __future__ import annotations

import datetime as dt
from io import BytesIO
import json
import logging
from pathlib import Path
import re
import time
from typing import Any
import uuid

import numpy as np
from PIL import Image
from sqlalchemy.orm import Session

from app.config import Settings
from app.exceptions import AppError
from app.models import Upload
from app.schemas.sam2 import Sam2SegmentRequest, Sam2SegmentResponse
from app.schemas.surveys import RoiBox
from app.services.image_validation import MIN_SIDE_PX
from app.services.preprocessing import load_saved_preprocessing_metadata
from app.services.storage import (
    atomic_write_bytes,
    create_artifact_record,
    resolve_artifact_path,
)
from app.services.vision import VisionClassifier

logger = logging.getLogger(__name__)
REVISION_RE = re.compile(r"^[a-fA-F0-9]{40}$")


def _render_sam2_mask_png(binary_mask: np.ndarray) -> bytes:
    """Save lossless binary PNG ('L' mode, 0/255) matching (orig_w, orig_h)."""
    arr = np.where(binary_mask, np.uint8(255), np.uint8(0))
    im = Image.fromarray(arr, mode="L")
    buf = BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _render_sam2_overlay_png(binary_mask: np.ndarray) -> bytes:
    """Save translucent RGBA overlay highlighting prompt-selected foreground."""
    h, w = binary_mask.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[binary_mask] = (8, 127, 131, 150)
    im = Image.fromarray(rgba, mode="RGBA")
    buf = BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def extract_sam2_roi_candidate(binary_mask: np.ndarray) -> RoiBox | None:
    """Compute normalized [0,1] bounding box from binary mask if >= MIN_SIDE_PX."""
    h, w = binary_mask.shape
    ys, xs = np.nonzero(binary_mask)
    if len(ys) == 0 or len(xs) == 0:
        return None
    x0 = int(xs.min())
    y0 = int(ys.min())
    x1 = int(xs.max()) + 1
    y1 = int(ys.max()) + 1
    if (x1 - x0) < MIN_SIDE_PX or (y1 - y0) < MIN_SIDE_PX:
        return None
    nx = round(x0 / w, 6)
    ny = round(y0 / h, 6)
    nw = round(min(1.0 - nx, max(1e-6, (x1 - x0) / w)), 6)
    nh = round(min(1.0 - ny, max(1e-6, (y1 - y0) / h)), 6)
    if nx >= 1.0 or ny >= 1.0 or nw <= 0.0 or nh <= 0.0:
        return None
    return RoiBox(x=nx, y=ny, w=nw, h=nh)


class Sam2Service:
    """Thread-safe SAM2.1 Hiera Tiny promptable segmentation sharing the vision lane."""

    def __init__(self, settings: Settings, vision: VisionClassifier) -> None:
        self._settings = settings
        self._vision = vision
        self._status: str = (
            "disabled" if not settings.enable_sam2_segmentation else "unavailable"
        )
        self._error_code: str | None = (
            "SAM2_UNAVAILABLE" if not settings.enable_sam2_segmentation else None
        )
        self._runtime_version: str | None = None
        self._device: str = settings.model_device
        self._processor: Any = None
        self._model: Any = None
        self._torch: Any = None

    @property
    def status(self) -> str:
        return self._status

    @property
    def error_code(self) -> str | None:
        return self._error_code

    @property
    def model_id(self) -> str:
        return self._settings.sam2_model_id

    @property
    def revision(self) -> str:
        return self._settings.sam2_model_revision

    @property
    def max_dim(self) -> int:
        return self._settings.sam2_max_dim

    @property
    def runtime_version(self) -> str | None:
        return self._runtime_version

    @property
    def is_ready(self) -> bool:
        return (
            self._settings.enable_sam2_segmentation
            and self._status == "ready"
            and self._processor is not None
            and self._model is not None
        )

    def load(self) -> None:
        if not self._settings.enable_sam2_segmentation:
            self._status = "disabled"
            self._error_code = "SAM2_UNAVAILABLE"
            return

        if self._settings.skip_model_load:
            self._status = "unavailable"
            self._error_code = "SAM2_LOAD_SKIPPED"
            return

        revision = (self._settings.sam2_model_revision or "").strip()
        if not REVISION_RE.fullmatch(revision):
            self._status = "unavailable"
            self._error_code = "SAM2_REVISION_UNCONFIGURED"
            return

        self._settings.export_hf_env()
        self._status = "loading"

        try:
            import torch
            import transformers
            from transformers import Sam2Model, Sam2Processor

            self._torch = torch
            self._runtime_version = (
                f"torch-{torch.__version__};transformers-{transformers.__version__}"
            )
            device = self._settings.model_device
            if device == "cuda" and not torch.cuda.is_available():
                device = "cpu"
            self._device = device

            opts: dict[str, Any] = {
                "revision": revision,
                "local_files_only": self._settings.model_offline,
                "trust_remote_code": False,
            }
            processor = Sam2Processor.from_pretrained(self.model_id, **opts)
            model = (
                Sam2Model.from_pretrained(
                    self.model_id,
                    use_safetensors=True,
                    **opts,
                )
                .to(device)
                .eval()
            )

            self._processor = processor
            self._model = model
            self._status = "ready"
            self._error_code = None
            logger.info("Loaded SAM2 model %s@%s on %s", self.model_id, revision, device)
        except Exception as exc:
            self._processor = None
            self._model = None
            msg = str(exc).lower()
            if (
                "localentrynotfound" in type(exc).__name__.lower()
                or "offline" in msg
                or "local_files_only" in msg
                or "cannot find the requested files" in msg
            ):
                self._status = "unavailable"
                self._error_code = "SAM2_CACHE_MISSING"
            else:
                self._status = "failed"
                self._error_code = "SAM2_LOAD_FAILED"
            logger.exception("Non-fatal SAM2 load failure (%s)", self._error_code)

    def _infer_prompt_sync(
        self, rgb_image: Image.Image, req: Sam2SegmentRequest
    ) -> tuple[np.ndarray, float, float]:
        torch = self._torch
        orig_w, orig_h = rgb_image.size
        resized = rgb_image
        if max(orig_w, orig_h) > self.max_dim:
            resized = rgb_image.copy()
            resized.thumbnail((self.max_dim, self.max_dim), Image.Resampling.BILINEAR)
        rw, rh = resized.size

        proc_kwargs: dict[str, Any] = {"images": resized, "return_tensors": "pt"}
        if req.points:
            proc_kwargs["input_points"] = [
                [[[pt.x * rw, pt.y * rh] for pt in req.points]]
            ]
            proc_kwargs["input_labels"] = [[[pt.label for pt in req.points]]]
        if req.box is not None:
            bx0 = req.box.x * rw
            by0 = req.box.y * rh
            bx1 = min(float(rw), (req.box.x + req.box.w) * rw)
            by1 = min(float(rh), (req.box.y + req.box.h) * rh)
            proc_kwargs["input_boxes"] = [[[bx0, by0, bx1, by1]]]

        t0 = time.perf_counter()
        inputs = self._processor(**proc_kwargs)
        model_inputs = {
            k: v.to(self._device) if hasattr(v, "to") else v for k, v in inputs.items()
        }
        with torch.inference_mode():
            outputs = self._model(**model_inputs)

        masks_list = self._processor.post_process_masks(
            outputs.pred_masks.cpu(), inputs["original_sizes"]
        )
        iou_scores = outputs.iou_scores[0, 0].cpu().numpy()
        best_idx = int(np.argmax(iou_scores))
        best_iou = round(float(iou_scores[best_idx]), 4)
        mask_small = masks_list[0][0, best_idx].numpy().astype(bool)

        if (rw, rh) != (orig_w, orig_h):
            mask_pil = Image.fromarray(np.where(mask_small, np.uint8(255), np.uint8(0)), mode="L")
            upsampled = mask_pil.resize((orig_w, orig_h), Image.Resampling.NEAREST)
            mask_full = np.asarray(upsampled, dtype=np.uint8) > 0
        else:
            mask_full = mask_small

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if mask_full.shape != (orig_h, orig_w):
            raise AppError(
                status_code=500,
                code="SAM2_SHAPE_MISMATCH",
                message="SAM2 mask dimensions did not match oriented image.",
            )
        return mask_full, best_iou, elapsed_ms

    async def segment_upload(
        self,
        db: Session,
        *,
        upload: Upload,
        request_payload: Sam2SegmentRequest,
        owner_id: uuid.UUID | None = None,
    ) -> Sam2SegmentResponse:
        if not self._settings.enable_sam2_segmentation:
            raise AppError(
                status_code=503,
                code="SAM2_UNAVAILABLE",
                message="SAM2.1 promptable segmentation is currently disabled.",
            )
        if not self.is_ready:
            raise AppError(
                status_code=503,
                code=self._error_code or "SAM2_UNAVAILABLE",
                message="SAM2.1 segmentation model is currently unavailable.",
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

        preprocess_meta: dict[str, Any] | None = None
        if request_payload.preprocess_id is not None:
            preprocess_meta = load_saved_preprocessing_metadata(
                self._settings.data_dir, request_payload.preprocess_id, upload.id
            )

        with Image.open(preview_path) as im:
            rgb = im.convert("RGB")
        orig_w, orig_h = rgb.size

        binary_mask, predicted_iou, elapsed_ms = await self._vision.run_exclusive(
            lambda: self._infer_prompt_sync(rgb, request_payload)
        )

        selected_pixels = int(binary_mask.sum())
        total_pixels = int(orig_w * orig_h)
        selected_fraction = round(float(selected_pixels / total_pixels), 6)
        roi_candidate = extract_sam2_roi_candidate(binary_mask)

        seg_id = uuid.uuid4()
        mask_bytes = _render_sam2_mask_png(binary_mask)
        overlay_bytes = _render_sam2_overlay_png(binary_mask)

        effective_owner = owner_id if owner_id is not None else upload.owner_id
        mask_artifact = create_artifact_record(
            db,
            data_dir=self._settings.data_dir,
            kind="sam2_mask",
            relative_path=f"sam2/{seg_id}_mask.png",
            content_type="image/png",
            data=mask_bytes,
            owner_id=effective_owner,
        )
        overlay_artifact = create_artifact_record(
            db,
            data_dir=self._settings.data_dir,
            kind="sam2_overlay",
            relative_path=f"sam2/{seg_id}_overlay.png",
            content_type="image/png",
            data=overlay_bytes,
            owner_id=effective_owner,
        )
        db.commit()

        warnings_list = [
            "SAM2.1 produces a class-agnostic promptable foreground mask, not a coral taxonomy or health label.",
            "Manual hard-coral ROI confirmation remains required before M1 health classification.",
        ]
        if preprocess_meta is not None:
            warnings_list.append(
                "SAM2.1 ran on original EXIF-stripped RGB image; preprocessId was recorded for inspection provenance only."
            )
        if max(orig_w, orig_h) > self.max_dim:
            warnings_list.append(
                f"Input resized to longest side <= {self.max_dim}px for bounded CPU inference, then nearest-neighbor upsampled to {orig_w}x{orig_h}."
            )
        if roi_candidate is None:
            warnings_list.append(
                "SAM2 mask bounding box is empty or smaller than 64x64 px; adjust prompts or select ROI manually."
            )

        response = Sam2SegmentResponse(
            segmentation_id=seg_id,
            upload_id=upload.id,
            width=orig_w,
            height=orig_h,
            model_id=self.model_id,
            revision=self.revision,
            mask_url=f"/api/v1/artifacts/{mask_artifact.id}",
            overlay_url=f"/api/v1/artifacts/{overlay_artifact.id}",
            hard_coral_pixel_count=selected_pixels,
            visible_selected_fraction=selected_fraction,
            roi_candidate=roi_candidate,
            predicted_iou=predicted_iou,
            elapsed_ms=elapsed_ms,
            warnings=warnings_list,
        )

        meta_path = resolve_artifact_path(
            self._settings.data_dir, f"sam2/{seg_id}.json"
        )
        meta_payload: dict[str, Any] = {
            **response.model_dump(mode="json", by_alias=True),
            "method": "sam2_prompt",
            "prompt": request_payload.model_dump(mode="json", by_alias=True),
            "preprocessId": str(request_payload.preprocess_id)
            if request_payload.preprocess_id is not None
            else None,
            "createdAt": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        if preprocess_meta is not None:
            meta_payload["preprocessing"] = preprocess_meta
        atomic_write_bytes(
            meta_path,
            json.dumps(meta_payload, indent=2).encode("utf-8"),
        )
        return response


def load_saved_sam2_metadata(
    data_dir: Path, segmentation_id: uuid.UUID, upload_id: uuid.UUID
) -> dict[str, Any]:
    meta_path = resolve_artifact_path(data_dir, f"sam2/{segmentation_id}.json")
    if not meta_path.is_file():
        raise AppError(
            status_code=404,
            code="SEGMENTATION_NOT_FOUND",
            message="Referenced sam2SegmentationId was not found.",
            field="sam2SegmentationId",
        )
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    if data.get("uploadId") != str(upload_id):
        raise AppError(
            status_code=422,
            code="SEGMENTATION_UPLOAD_MISMATCH",
            message="sam2SegmentationId does not belong to the specified uploadId.",
            field="sam2SegmentationId",
        )
    return data
