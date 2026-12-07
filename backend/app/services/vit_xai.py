"""ViT Visual Explainability service (Phase 6A — Gradient-Weighted Attention Rollout)."""
from __future__ import annotations

from io import BytesIO
import time
from typing import Any
import uuid

import cv2
import numpy as np
from PIL import Image
from sqlalchemy.orm import Session

from app.config import Settings
from app.exceptions import AppError
from app.services.storage import create_artifact_record
from app.services.vision import EXPECTED_ID2LABEL, VisionClassifier

LABEL_TO_IDX = {v: k for k, v in EXPECTED_ID2LABEL.items()}
XAI_METHOD = "gradient_weighted_attention_rollout"
XAI_DISCLAIMER = (
    "ViT Gradient-Weighted Attention Rollout highlights coarse 14x14 image patches "
    "influencing the M1 binary classifier logit. It is NOT a pixel-level semantic "
    "segmentation mask (unlike SegFormer M3 or SAM2.1) and does not verify coral "
    "taxonomy or ecological causality."
)


def render_xai_heatmap_png(rgb_crop: Image.Image, grid_14x14: np.ndarray) -> bytes:
    """Upsample 14x14 attribution grid to crop size and blend as a PNG overlay."""
    crop_rgb = rgb_crop.convert("RGB")
    w, h = crop_rgb.size
    base = np.asarray(crop_rgb, dtype=np.float32)

    upsampled = cv2.resize(
        grid_14x14.astype(np.float32),
        (w, h),
        interpolation=cv2.INTER_LINEAR,
    )
    upsampled = np.clip(upsampled, 0.0, 1.0)
    heat_u8 = np.clip(upsampled * 255.0, 0, 255).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_TURBO)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

    alpha = (0.18 + 0.52 * upsampled)[..., None]
    blended = np.clip(base * (1.0 - alpha) + colored_rgb * alpha, 0, 255).astype(np.uint8)

    im = Image.fromarray(blended, mode="RGB")
    buf = BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


class VitXaiService:
    """Class-conditional ViT attribution sharing VisionClassifier's single-worker lane."""

    def __init__(self, settings: Settings, vision: VisionClassifier) -> None:
        self._settings = settings
        self._vision = vision

    @property
    def is_ready(self) -> bool:
        if not self._settings.enable_vit_xai or not self._vision.is_ready:
            return False
        model = self._vision._model
        attn_impl = getattr(getattr(model, "config", None), "_attn_implementation", None)
        return attn_impl == "eager" or attn_impl is None

    @property
    def status(self) -> str:
        if not self._settings.enable_vit_xai:
            return "disabled"
        if not self._vision.is_ready:
            return "unavailable"
        return "ready"

    @property
    def error_code(self) -> str | None:
        if not self._settings.enable_vit_xai:
            return "VIT_XAI_DISABLED"
        if not self._vision.is_ready:
            return self._vision.error_code or "VIT_XAI_UNAVAILABLE"
        return None

    def compute_attribution_sync(
        self,
        rgb_crop: Image.Image,
        *,
        target_label: str,
    ) -> dict[str, Any]:
        """Run inside VisionClassifier.run_exclusive using torch.enable_grad()."""
        if not self._settings.enable_vit_xai:
            raise AppError(
                status_code=503,
                code="VIT_XAI_DISABLED",
                message="ViT Visual Explainability is disabled in configuration.",
            )
        if not self._vision.is_ready:
            raise AppError(
                status_code=503,
                code=self._vision.error_code or "VIT_XAI_UNAVAILABLE",
                message="ViT Visual Explainability requires a ready M1 vision model.",
            )
        if target_label not in LABEL_TO_IDX:
            raise AppError(
                status_code=422,
                code="INVALID_XAI_TARGET_CLASS",
                message=f"Unsupported XAI target class '{target_label}'.",
            )

        torch = self._vision._torch
        model = self._vision._model
        processor = self._vision._processor
        device = self._vision.device
        target_idx = LABEL_TO_IDX[target_label]

        t0 = time.perf_counter()
        patch = rgb_crop.convert("RGB")
        inputs = processor(images=patch, return_tensors="pt")
        model_inputs = {k: v.to(device) for k, v in inputs.items()}

        model.zero_grad(set_to_none=True)
        try:
            with torch.enable_grad():
                outputs = model(**model_inputs, output_attentions=True)
                attentions = outputs.attentions
                if not attentions:
                    raise AppError(
                        status_code=500,
                        code="VIT_XAI_ATTENTIONS_UNAVAILABLE",
                        message="M1 ViT model did not return attention weights (requires attn_implementation='eager').",
                    )
                for attn in attentions:
                    attn.retain_grad()

                logits = outputs.logits
                probs = logits.softmax(dim=-1)[0].detach().cpu()
                target_score = logits[0, target_idx]
                target_score.backward()

                num_tokens = attentions[0].shape[-1]
                rollout = torch.eye(num_tokens, dtype=torch.float32)
                eye = torch.eye(num_tokens, dtype=torch.float32)
                for attn in attentions:
                    if attn.grad is None:
                        continue
                    grad = attn.grad[0].detach().cpu().clamp(min=0.0)
                    a = attn[0].detach().cpu()
                    weighted = (a * grad).mean(dim=0)
                    mat = weighted + eye
                    mat = mat / mat.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                    rollout = mat @ rollout
        finally:
            model.zero_grad(set_to_none=True)

        cls_patches = rollout[0, 1:].numpy()
        side = int(round(np.sqrt(cls_patches.shape[0])))
        grid = cls_patches.reshape(side, side).astype(np.float32)
        gmin = float(grid.min())
        gmax = float(grid.max())
        if gmax > gmin + 1e-12:
            norm_grid = (grid - gmin) / (gmax - gmin)
        else:
            norm_grid = np.zeros_like(grid, dtype=np.float32)

        peak_flat = int(np.argmax(norm_grid))
        peak_row, peak_col = divmod(peak_flat, side)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "grid": norm_grid,
            "grid_side": side,
            "num_layers": len(attentions),
            "target_class": target_label,
            "target_prob": round(float(probs[target_idx]), 6),
            "peak_patch": {"row": int(peak_row), "col": int(peak_col)},
            "elapsed_ms": elapsed_ms,
        }

    def persist_xai_artifact_and_metadata(
        self,
        db: Session,
        *,
        survey_id: uuid.UUID,
        cropped_image: Image.Image,
        xai_out: dict[str, Any],
        owner_id: uuid.UUID | None = None,
    ) -> dict[str, Any]:
        png_bytes = render_xai_heatmap_png(cropped_image, xai_out["grid"])
        art = create_artifact_record(
            db,
            data_dir=self._settings.data_dir,
            kind="xai_heatmap",
            relative_path=f"xai/{survey_id}.png",
            content_type="image/png",
            data=png_bytes,
            owner_id=owner_id,
        )
        return {
            "method": XAI_METHOD,
            "targetClass": xai_out["target_class"],
            "targetScore": xai_out["target_prob"],
            "gridSize": [xai_out["grid_side"], xai_out["grid_side"]],
            "numLayers": xai_out["num_layers"],
            "peakPatch": xai_out["peak_patch"],
            "modelId": self._vision.model_id,
            "revision": self._vision.revision,
            "heatmapUrl": f"/api/v1/artifacts/{art.id}",
            "artifactId": str(art.id),
            "elapsedMs": xai_out["elapsed_ms"],
            "disclaimer": XAI_DISCLAIMER,
        }
