"""EfficientNetV2-S coral morphology/genus taxonomy service (v0.3 R5 / Phase 5)."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
from pathlib import Path
import time
from typing import Any
import uuid

from PIL import Image
from sqlalchemy.orm import Session

from app.config import Settings
from app.exceptions import AppError
from app.models import Upload
from app.schemas.taxonomy import TaxonomyRequest, TaxonomyResponse
from app.services.image_validation import roi_to_pixel_box
from app.services.storage import atomic_write_bytes, resolve_artifact_path
from app.services.vision import VisionClassifier

logger = logging.getLogger(__name__)

DEFAULT_TAXONOMY_THRESHOLD = 0.55
DEFAULT_MEAN = (0.485, 0.456, 0.406)
DEFAULT_STD = (0.229, 0.224, 0.225)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class TaxonomyService:
    """Thread-safe EfficientNetV2-S morphology/genus classifier on confirmed hard-coral ROIs."""

    def __init__(self, settings: Settings, vision: VisionClassifier) -> None:
        self._settings = settings
        self._vision = vision
        self._status: str = (
            "disabled" if not settings.enable_species_taxonomy else "unavailable"
        )
        self._error_code: str | None = (
            "TAXONOMY_UNAVAILABLE" if not settings.enable_species_taxonomy else None
        )
        self._torch: Any = None
        self._model: Any = None
        self._device: str = "cpu"
        self._classes: list[str] = []
        self._display_labels: dict[str, str] = {}
        self._level: str = "morphology"
        self._threshold: float = DEFAULT_TAXONOMY_THRESHOLD
        self._input_size: int = 224
        self._mean: tuple[float, float, float] = DEFAULT_MEAN
        self._std: tuple[float, float, float] = DEFAULT_STD
        self._model_id: str = "reefguard-efficientnetv2s-coral-morphology"
        self._revision: str = "unconfigured"
        self._license: str = "Apache-2.0"
        self._sha256: str | None = None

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
    def level(self) -> str:
        return self._level

    @property
    def is_ready(self) -> bool:
        return (
            self._settings.enable_species_taxonomy
            and self._status == "ready"
            and self._model is not None
            and len(self._classes) >= 2
        )

    def load(self) -> None:
        if not self._settings.enable_species_taxonomy:
            self._status = "disabled"
            self._error_code = "TAXONOMY_UNAVAILABLE"
            return

        if self._settings.skip_model_load:
            self._status = "unavailable"
            self._error_code = "TAXONOMY_LOAD_SKIPPED"
            return

        weights_path = self._settings.taxonomy_weights_path
        if weights_path is None or not weights_path.is_file():
            self._status = "unavailable"
            self._error_code = "TAXONOMY_WEIGHTS_MISSING"
            return

        meta_path = weights_path.with_suffix(".json")
        if not meta_path.is_file():
            self._status = "failed"
            self._error_code = "TAXONOMY_METADATA_MISSING"
            return

        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            classes = meta.get("classes")
            if not isinstance(classes, list) or len(classes) < 2:
                self._status = "failed"
                self._error_code = "TAXONOMY_CONFIG_INVALID"
                return

            actual_sha = _sha256_file(weights_path)
            expected_sha = meta.get("weightsSha256")
            if expected_sha and str(expected_sha).lower() != actual_sha.lower():
                self._status = "failed"
                self._error_code = "TAXONOMY_CHECKSUM_MISMATCH"
                return

            import torch
            import torch.nn as nn
            from torchvision.models import efficientnet_v2_s

            model = efficientnet_v2_s(weights=None)
            in_features = model.classifier[1].in_features
            model.classifier = nn.Sequential(
                nn.Dropout(p=0.2, inplace=True),
                nn.Linear(in_features, len(classes)),
            )

            suffix = weights_path.suffix.lower()
            if suffix == ".safetensors":
                from safetensors.torch import load_file

                state_dict = load_file(str(weights_path), device="cpu")
            elif suffix in {".pt", ".pth"}:
                state_dict = torch.load(
                    str(weights_path), map_location="cpu", weights_only=True
                )
            else:
                self._status = "failed"
                self._error_code = "TAXONOMY_UNSAFE_FORMAT"
                return

            model.load_state_dict(state_dict, strict=True)
            device = self._settings.model_device
            if device == "cuda" and not torch.cuda.is_available():
                device = "cpu"
            model.to(device).eval()

            self._torch = torch
            self._model = model
            self._device = device
            self._classes = [str(c) for c in classes]
            raw_disp = meta.get("displayLabels") or {}
            self._display_labels = {
                c: str(raw_disp.get(c, c.replace("_", " ").title()))
                for c in self._classes
            }
            lvl = str(meta.get("level", "morphology"))
            self._level = lvl if lvl in ("genus", "morphology") else "morphology"
            self._threshold = float(meta.get("threshold", DEFAULT_TAXONOMY_THRESHOLD))
            self._input_size = int(meta.get("inputSize", 224))
            mean = meta.get("mean", list(DEFAULT_MEAN))
            std = meta.get("std", list(DEFAULT_STD))
            self._mean = (float(mean[0]), float(mean[1]), float(mean[2]))
            self._std = (float(std[0]), float(std[1]), float(std[2]))
            self._model_id = str(
                meta.get("modelId", "reefguard-efficientnetv2s-coral-morphology")
            )
            self._revision = str(meta.get("revision", actual_sha[:12]))
            self._license = str(meta.get("license", "Apache-2.0"))
            self._sha256 = actual_sha
            self._status = "ready"
            self._error_code = None
            logger.info(
                "Loaded taxonomy model %s (%s, %d classes)",
                self._model_id,
                actual_sha[:12],
                len(self._classes),
            )
        except Exception:
            self._model = None
            self._status = "failed"
            self._error_code = "TAXONOMY_LOAD_FAILED"
            logger.exception("Non-fatal taxonomy model load failure")

    def _predict_crop_sync(self, rgb_crop: Image.Image) -> dict[str, Any]:
        torch = self._torch
        import numpy as np

        t0 = time.perf_counter()
        resized = rgb_crop.convert("RGB").resize(
            (self._input_size, self._input_size), Image.Resampling.BILINEAR
        )
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        mean = np.array(self._mean, dtype=np.float32).reshape(1, 1, 3)
        std = np.array(self._std, dtype=np.float32).reshape(1, 1, 3)
        norm = (arr - mean) / std
        tensor = torch.from_numpy(norm.transpose(2, 0, 1)).unsqueeze(0).to(self._device)

        with torch.inference_mode():
            logits = self._model(tensor)
            probs = logits.softmax(dim=-1)[0].cpu()

        if probs.shape != (len(self._classes),) or not torch.isfinite(probs).all():
            raise AppError(
                status_code=500,
                code="TAXONOMY_INFERENCE_INVALID",
                message="Taxonomy classifier returned invalid probability output.",
            )

        best_idx = int(probs.argmax())
        predicted_class = self._classes[best_idx]
        confidence = round(float(probs[best_idx]), 6)
        scores = {
            cls: round(float(probs[i]), 6) for i, cls in enumerate(self._classes)
        }
        review_required = confidence < self._threshold
        display_label = (
            "Unresolved / low confidence"
            if review_required
            else self._display_labels.get(predicted_class, predicted_class)
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "predicted_class": predicted_class,
            "display_label": display_label,
            "scores": scores,
            "confidence": confidence,
            "review_required": review_required,
            "elapsed_ms": elapsed_ms,
        }

    async def classify_upload_roi(
        self,
        *,
        upload: Upload,
        request_payload: TaxonomyRequest,
    ) -> TaxonomyResponse:
        if not self._settings.enable_species_taxonomy:
            raise AppError(
                status_code=503,
                code="TAXONOMY_UNAVAILABLE",
                message="Coral morphology/genus taxonomy classifier is currently disabled.",
            )
        if not self.is_ready:
            raise AppError(
                status_code=503,
                code=self._error_code or "TAXONOMY_UNAVAILABLE",
                message="Coral morphology/genus taxonomy classifier is currently unavailable.",
            )
        if not request_payload.hard_coral_confirmed:
            raise AppError(
                status_code=422,
                code="HARD_CORAL_CONFIRMATION_REQUIRED",
                message="Taxonomy classification requires an explicitly confirmed hard-coral ROI.",
                field="hardCoralConfirmed",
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

        with Image.open(preview_path) as im:
            rgb = im.convert("RGB")
            box = roi_to_pixel_box(request_payload.roi, rgb.width, rgb.height)
            cropped = rgb.crop(box).convert("RGB")

        out = await self._vision.run_exclusive(lambda: self._predict_crop_sync(cropped))

        warnings_list = [
            f"Experimental {self._level}-level prediction on the confirmed hard-coral ROI only; does not claim species identity.",
            "Taxonomy output is independent of and never overrides M1 hard-coral bleaching health classification.",
        ]
        if out["review_required"]:
            warnings_list.append(
                f"Top confidence ({out['confidence']:.3f}) is below the {self._threshold:.2f} review threshold; marked Unresolved / low confidence."
            )

        tax_id = uuid.uuid4()
        resp = TaxonomyResponse(
            taxonomy_id=tax_id,
            upload_id=upload.id,
            status="complete",
            level="genus" if self._level == "genus" else "morphology",
            predicted_class=out["predicted_class"],
            display_label=out["display_label"],
            scores=out["scores"],
            confidence=out["confidence"],
            threshold=self._threshold,
            review_required=out["review_required"],
            model_id=self.model_id,
            revision=self.revision,
            device=self._device,
            roi=request_payload.roi,
            elapsed_ms=out["elapsed_ms"],
            warnings=warnings_list,
        )

        meta_path = resolve_artifact_path(self._settings.data_dir, f"tax/{tax_id}.json")
        atomic_write_bytes(
            meta_path,
            json.dumps(
                {
                    **resp.model_dump(mode="json", by_alias=True),
                    "sha256": self._sha256,
                    "createdAt": dt.datetime.now(dt.timezone.utc).isoformat(),
                },
                indent=2,
            ).encode("utf-8"),
        )
        return resp
