"""OpenCV underwater image preprocessing service (v0.3 R2)."""
from __future__ import annotations

import datetime as dt
from io import BytesIO
import json
from pathlib import Path
import time
from typing import Any
import uuid

import cv2
import numpy as np
from PIL import Image
from sqlalchemy.orm import Session

from app.config import Settings
from app.exceptions import AppError
from app.models import Upload
from app.schemas.preprocessing import PreprocessConfig, PreprocessResponse
from app.services.storage import (
    atomic_write_bytes,
    create_artifact_record,
    resolve_artifact_path,
)

# Guardrail: M1 ViT and M3 SegFormer run on original EXIF-stripped RGB by default unless
# empirical compatibility on D1 passes all SPEC §4.3 thresholds.
PREPROCESSING_APPLIED_TO_CLASSIFIER = False


def _apply_white_balance(arr_rgb: np.ndarray, mode: str) -> np.ndarray:
    if mode == "none":
        return arr_rgb

    img_f = arr_rgb.astype(np.float32)
    if mode == "gray_world":
        channel_stats = img_f.mean(axis=(0, 1))
    elif mode == "shades_of_gray":
        # Minkowski p=6 norm per channel normalized to [0, 1] scale first to avoid overflow
        scaled = np.clip(img_f / 255.0, 0.0, 1.0)
        channel_stats = np.power(np.mean(np.power(scaled, 6.0), axis=(0, 1)), 1.0 / 6.0) * 255.0
    else:
        return arr_rgb

    target = float(np.mean(channel_stats))
    if target <= 1e-6:
        return arr_rgb
    gains = np.clip(target / np.maximum(channel_stats, 1e-3), 0.5, 2.0)
    balanced = np.clip(img_f * gains[None, None, :], 0.0, 255.0)
    return balanced.astype(np.uint8)


def apply_underwater_preprocessing(
    rgb_image: Image.Image, config: PreprocessConfig
) -> Image.Image:
    """Apply deterministic OpenCV underwater color/contrast/denoise enhancement to RGB PIL image."""
    arr = np.asarray(rgb_image.convert("RGB"), dtype=np.uint8)

    # 1. White balance / color-cast correction with clamped gains [0.5, 2.0]
    arr = _apply_white_balance(arr, config.white_balance)

    # 2. CLAHE strictly on L channel in CIE LAB
    if config.clahe_enabled:
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(
            clipLimit=float(config.clahe_clip_limit),
            tileGridSize=(int(config.clahe_tile_grid_size), int(config.clahe_tile_grid_size)),
        )
        l_eq = clahe.apply(l_ch)
        lab_eq = cv2.merge((l_eq, a_ch, b_ch))
        arr = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2RGB)

    # 3. Conservative contrast scaling around mean luminance/intensity
    if abs(config.contrast_alpha - 1.0) > 1e-6:
        arr_f = arr.astype(np.float32)
        mean_val = float(arr_f.mean())
        arr = np.clip(mean_val + config.contrast_alpha * (arr_f - mean_val), 0.0, 255.0).astype(
            np.uint8
        )

    # 4. Noise reduction
    if config.denoise_method == "bilateral":
        sigma_color = float(config.denoise_strength * 6.0)
        sigma_space = float(config.denoise_strength * 3.0)
        arr = cv2.bilateralFilter(arr, d=5, sigmaColor=sigma_color, sigmaSpace=sigma_space)
    elif config.denoise_method == "gaussian":
        ksize = max(3, (int(config.denoise_strength) // 2) * 2 + 1)
        arr = cv2.GaussianBlur(arr, (ksize, ksize), sigmaX=0.0)

    return Image.fromarray(arr, mode="RGB")


def preprocess_upload(
    db: Session,
    *,
    upload: Upload,
    config: PreprocessConfig,
    settings: Settings,
    owner_id: uuid.UUID | None = None,
) -> PreprocessResponse:
    if not settings.enable_preprocessing:
        raise AppError(
            status_code=503,
            code="PREPROCESSING_UNAVAILABLE",
            message="OpenCV underwater preprocessing is currently disabled.",
        )
    if upload.artifact is None:
        raise AppError(
            status_code=404,
            code="UPLOAD_ARTIFACT_MISSING",
            message="Upload artifact is missing.",
            field="uploadId",
        )
    preview_path = resolve_artifact_path(settings.data_dir, upload.artifact.relative_path)
    if not preview_path.is_file():
        raise AppError(
            status_code=404,
            code="UPLOAD_ARTIFACT_MISSING",
            message="Upload image file is missing on disk.",
            field="uploadId",
        )

    t0 = time.perf_counter()
    with Image.open(preview_path) as im:
        orig_rgb = im.convert("RGB")
        orig_w, orig_h = orig_rgb.size
        enhanced = apply_underwater_preprocessing(orig_rgb, config)

    buf = BytesIO()
    enhanced.save(buf, format="PNG")
    png_bytes = buf.getvalue()
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    prep_id = uuid.uuid4()
    artifact = create_artifact_record(
        db,
        data_dir=settings.data_dir,
        kind="preprocessed_preview",
        relative_path=f"prep/{prep_id}.png",
        content_type="image/png",
        data=png_bytes,
        owner_id=owner_id if owner_id is not None else upload.owner_id,
    )
    db.commit()

    warnings_list = [
        "Preprocessing is a visual aid only; original EXIF-stripped RGB image is preserved untouched.",
        "M1 ViT health classifier and M3 SegFormer run on the original EXIF-stripped RGB image by default (appliedToClassifier=false) to preserve model input distribution.",
    ]

    response = PreprocessResponse(
        preprocess_id=prep_id,
        upload_id=upload.id,
        width=orig_w,
        height=orig_h,
        preview_url=f"/api/v1/artifacts/{artifact.id}",
        config=config,
        applied_to_classifier=PREPROCESSING_APPLIED_TO_CLASSIFIER,
        elapsed_ms=elapsed_ms,
        warnings=warnings_list,
    )

    meta_path = resolve_artifact_path(settings.data_dir, f"prep/{prep_id}.json")
    atomic_write_bytes(
        meta_path,
        json.dumps(
            {
                "preprocessId": str(prep_id),
                "uploadId": str(upload.id),
                "preprocessedArtifactId": str(artifact.id),
                "previewUrl": response.preview_url,
                "config": config.model_dump(mode="json", by_alias=True),
                "appliedToClassifier": PREPROCESSING_APPLIED_TO_CLASSIFIER,
                "compatibilityNote": (
                    "Visual inspection enhancement only; classifier runs on original EXIF-stripped RGB."
                ),
                "elapsedMs": elapsed_ms,
                "createdAt": dt.datetime.now(dt.timezone.utc).isoformat(),
            },
            indent=2,
        ).encode("utf-8"),
    )
    return response


def load_saved_preprocessing_metadata(
    data_dir: Path, preprocess_id: uuid.UUID, upload_id: uuid.UUID
) -> dict[str, Any]:
    meta_path = resolve_artifact_path(data_dir, f"prep/{preprocess_id}.json")
    if not meta_path.is_file():
        raise AppError(
            status_code=404,
            code="PREPROCESSING_NOT_FOUND",
            message="Referenced preprocessingId was not found.",
            field="preprocessingId",
        )
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    if data.get("uploadId") != str(upload_id):
        raise AppError(
            status_code=422,
            code="PREPROCESSING_UPLOAD_MISMATCH",
            message="preprocessingId does not belong to the specified uploadId.",
            field="preprocessingId",
        )
    return data
