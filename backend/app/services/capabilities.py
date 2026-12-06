"""Central capability & model-readiness registry (v0.3 §4.1)."""
from __future__ import annotations

from typing import Any

from app.config import Settings
from app.schemas.capabilities import CapabilityInfo, CapabilityStatus
from app.services.segmentation import SegmentationService
from app.services.vision import M1_LICENSE, VisionClassifier


def _map_runtime_status(raw: str) -> CapabilityStatus:
    if raw == "ready":
        return "ready"
    if raw == "disabled":
        return "disabled"
    if raw == "failed":
        return "failed"
    return "unavailable"


def build_capabilities_map(
    settings: Settings,
    *,
    vision: VisionClassifier,
    segmentation: SegmentationService,
    sam2: Any | None = None,
) -> dict[str, CapabilityInfo]:
    sam2_status: CapabilityStatus = "disabled"
    sam2_error: str | None = "SAM2_DISABLED"
    sam2_ready = False
    if settings.enable_sam2_segmentation:
        if sam2 is not None:
            sam2_status = _map_runtime_status(getattr(sam2, "status", "unavailable"))
            sam2_error = getattr(sam2, "error_code", None)
            sam2_ready = bool(getattr(sam2, "is_ready", False))
        else:
            sam2_status = "unavailable"
            sam2_error = "SAM2_UNAVAILABLE"

    return {
        "bleaching_classifier": CapabilityInfo(
            id="bleaching_classifier",
            label="M1 Hard-Coral Bleaching Classifier (ViT)",
            category="Production / Baseline Retained (Pretrained Verified)",
            status=_map_runtime_status(vision.status),
            enabled=True,
            live_integrated=True,
            model_id=vision.model_id,
            revision=vision.revision,
            license=M1_LICENSE,
            disclaimer=(
                "Closed-set binary classifier on user-confirmed hard-coral patches only; "
                "softmax scores are not calibrated ecological certainty."
            ),
            error_code=vision.error_code,
        ),
        "semantic_segmentation": CapabilityInfo(
            id="semantic_segmentation",
            label="M3 Semantic Coral Segmentation (SegFormer-B2 Coralscapes)",
            category="Production / Baseline Retained (Pretrained Verified)",
            status=_map_runtime_status(segmentation.status),
            enabled=settings.enable_segmentation,
            live_integrated=settings.enable_segmentation and segmentation.is_ready,
            model_id=segmentation.model_id,
            revision=segmentation.revision,
            license="apache-2.0",
            disclaimer=(
                "Experimental semantic segmentation covering 40 Coralscapes classes (13 hard-coral allowlisted); "
                "manual hard-coral ROI confirmation remains mandatory."
            ),
            error_code=segmentation.error_code,
        ),
        "underwater_preprocessing": CapabilityInfo(
            id="underwater_preprocessing",
            label="OpenCV Underwater Visual Preprocessing",
            category="Integrated — Pretrained / Deterministic Pipeline",
            status="ready" if settings.enable_preprocessing else "disabled",
            enabled=settings.enable_preprocessing,
            live_integrated=settings.enable_preprocessing,
            model_id="opencv-lab-clahe-wb-v1",
            revision="5.1.0",
            license="apache-2.0",
            disclaimer=(
                "Visual inspection enhancement only (gray-world/shades-of-gray, LAB-L CLAHE, conservative contrast, denoise). "
                "Original EXIF-stripped RGB is preserved and passed to M1/M3 classifiers (appliedToClassifier=false)."
            ),
            error_code=None if settings.enable_preprocessing else "PREPROCESSING_DISABLED",
        ),
        "sam2_segmentation": CapabilityInfo(
            id="sam2_segmentation",
            label="SAM2.1 Hiera Tiny Promptable Segmentation",
            category=(
                "Integrated — Pretrained / Deterministic Pipeline"
                if settings.enable_sam2_segmentation
                else "pending"
            ),
            status=sam2_status,
            enabled=settings.enable_sam2_segmentation,
            live_integrated=settings.enable_sam2_segmentation and sam2_ready,
            model_id=settings.sam2_model_id,
            revision=settings.sam2_model_revision or None,
            license="apache-2.0",
            disclaimer=(
                "Promptable binary foreground mask from user points/box alongside SegFormer M3; "
                "not a taxonomic classifier and manual hard-coral confirmation remains mandatory."
            ),
            error_code=sam2_error,
        ),
        "sst_forecast": CapabilityInfo(
            id="sst_forecast",
            label="PyTorch LSTM Experimental SST Forecasting",
            category="pending",
            status="experimental" if settings.enable_sst_forecast else "disabled",
            enabled=settings.enable_sst_forecast,
            live_integrated=False,
            model_id="reefguard-lstm-sst-v03",
            revision=None,
            license="agpl-3.0",
            disclaimer=(
                "Experimental regional SST trajectory module; requires >=60 valid NOAA calendar days and is never presented as validated bleaching prediction."
            ),
            error_code=None if settings.enable_sst_forecast else "SST_FORECAST_DISABLED",
        ),
        "bleaching_risk_xgboost": CapabilityInfo(
            id="bleaching_risk_xgboost",
            label="XGBoost Bleaching Model + TreeExplainer SHAP (Research)",
            category="pending",
            status="experimental" if settings.enable_bleaching_risk_model else "disabled",
            enabled=settings.enable_bleaching_risk_model,
            live_integrated=False,
            model_id="reefguard-xgb-bcodmo-773466",
            revision=None,
            license="agpl-3.0",
            disclaimer=(
                "Research evaluation module trained on BCO-DMO 773466; not connected to live NOAA Virtual Station rows due to missing benthic site predictors."
            ),
            error_code=(
                None if settings.enable_bleaching_risk_model else "BLEACHING_RISK_DISABLED"
            ),
        ),
        "coral_detection": CapabilityInfo(
            id="coral_detection",
            label="YOLO11 Coral Region Detection",
            category="pending",
            status="experimental" if settings.enable_coral_detection else "disabled",
            enabled=settings.enable_coral_detection,
            live_integrated=False,
            model_id=None,
            revision=None,
            license=None,
            disclaimer=(
                "Gated experimental detector; generic COCO models are never exposed as coral detectors."
            ),
            error_code=None if settings.enable_coral_detection else "CORAL_DETECTION_DISABLED",
        ),
        "species_taxonomy": CapabilityInfo(
            id="species_taxonomy",
            label="EfficientNetV2-S Coral Genus/Morphology Taxonomy",
            category="pending",
            status="experimental" if settings.enable_species_taxonomy else "disabled",
            enabled=settings.enable_species_taxonomy,
            live_integrated=False,
            model_id=None,
            revision=None,
            license=None,
            disclaimer=(
                "Gated taxonomy classifier on confirmed hard-coral ROIs only; never overrides M1 health classification."
            ),
            error_code=None if settings.enable_species_taxonomy else "TAXONOMY_DISABLED",
        ),
        "vit_xai": CapabilityInfo(
            id="vit_xai",
            label="ViT Visual Explainability (Class-Conditional Attribution)",
            category="pending",
            status="experimental" if settings.enable_vit_xai else "disabled",
            enabled=settings.enable_vit_xai,
            live_integrated=False,
            model_id=vision.model_id,
            revision=vision.revision,
            license=M1_LICENSE,
            disclaimer=(
                "Class-conditional ViT patch attribution over 14x14 tokens; distinct from SegFormer semantic masks."
            ),
            error_code=None if settings.enable_vit_xai else "VIT_XAI_DISABLED",
        ),
        "copernicus_marine": CapabilityInfo(
            id="copernicus_marine",
            label="Copernicus Marine Service Integration",
            category="Blocked / Deferred (Data, Compute, License, or API Constraint)",
            status="ready" if settings.enable_copernicus else "blocked",
            enabled=settings.enable_copernicus,
            live_integrated=False,
            model_id=None,
            revision=None,
            license="Copernicus Marine Service License",
            disclaimer=(
                "External ocean current/biogeochemical data requires Copernicus Marine account credentials; no credentials or synthetic data are bundled."
            ),
            error_code=None if settings.enable_copernicus else "COPERNICUS_CREDENTIALS_REQUIRED",
        ),
    }
