"""Central capability & model-readiness registry (v0.3 §4.1 & Phase 7)."""
from __future__ import annotations

import json
from typing import Any

from app.config import Settings
from app.schemas.capabilities import CapabilityInfo, CapabilityStatus
from app.services.bleaching_risk_operational import (
    OPERATIONAL_DISCLAIMER,
    OperationalBleachingRiskService,
)
from app.services.copernicus import (
    COPERNICUS_DISCLAIMER,
    COPERNICUS_LICENSE,
    COPERNICUS_PRODUCT_ID,
    CopernicusService,
)
from app.services.segmentation import SegmentationService
from app.services.sst_forecast import SstForecastService
from app.services.vision import M1_LICENSE, VisionClassifier
from app.services.vit_xai import XAI_DISCLAIMER


def _map_runtime_status(raw: str) -> CapabilityStatus:
    if raw == "ready":
        return "ready"
    if raw == "disabled":
        return "disabled"
    if raw == "failed":
        return "failed"
    if raw == "experimental":
        return "experimental"
    if raw == "blocked":
        return "blocked"
    return "unavailable"


def build_capabilities_map(
    settings: Settings,
    *,
    vision: VisionClassifier,
    segmentation: SegmentationService,
    sam2: Any | None = None,
    taxonomy: Any | None = None,
    coral_detector: Any | None = None,
    copernicus: Any | None = None,
    db: Any | None = None,
) -> dict[str, CapabilityInfo]:
    # 1. SAM2.1 promptable segmentation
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

    # 2. LSTM SST Forecast (custom-trained & validated, experimental SST trajectory only)
    lstm_ready = False
    lstm_status: CapabilityStatus = "disabled"
    lstm_error: str | None = "SST_FORECAST_DISABLED"
    lstm_model_id = "reefguard-lstm-sst-v03"
    lstm_license = "agpl-3.0"
    if settings.enable_sst_forecast:
        svc_lstm = SstForecastService(settings.lstm_model_dir, settings.lstm_artifact_dir)
        if svc_lstm.is_available():
            lstm_status = "ready"
            lstm_error = None
            lstm_ready = True
            cfg_path = settings.lstm_model_dir / "config.json"
            try:
                cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
                lstm_model_id = str(cfg_data.get("model_id", lstm_model_id))
                lstm_license = str(cfg_data.get("license", lstm_license))
            except Exception:
                pass
        else:
            lstm_status = "unavailable"
            lstm_error = "SST_FORECAST_UNAVAILABLE"

    # 3. XGBoost + TreeExplainer SHAP (Research-only, never live-station integrated)
    xgb_status: CapabilityStatus = "disabled"
    xgb_error: str | None = "BLEACHING_RISK_DISABLED"
    if settings.enable_bleaching_risk_model:
        xgb_dir = settings.xgboost_model_dir.resolve()
        xgb_art = settings.xgboost_artifact_dir.resolve()
        has_xgb_files = (
            (xgb_dir / "metadata.json").is_file()
            and ((xgb_dir / "model.ubj").is_file() or (xgb_dir / "model.json").is_file())
            and (xgb_art / "eval_metrics.json").is_file()
            and (xgb_art / "bcodmo_audit.json").is_file()
        )
        if has_xgb_files:
            xgb_status = "experimental"
            xgb_error = None
        else:
            xgb_status = "unavailable"
            xgb_error = "BLEACHING_RISK_UNAVAILABLE"

    # 3b. Operational NOAA CRW v3.1 XGBoost + TreeExplainer SHAP
    noaa_xgb_status: CapabilityStatus = "disabled"
    noaa_xgb_error: str | None = "BLEACHING_RISK_NOAA_DISABLED"
    noaa_xgb_ready = False
    noaa_xgb_model_id = "reefguard-xgb-noaa-crw-v31"
    if settings.enable_noaa_bleaching_risk:
        noaa_svc = OperationalBleachingRiskService(settings)
        ok, err_code = noaa_svc.verify_artifacts_on_disk()
        if ok:
            noaa_xgb_status = "ready"
            noaa_xgb_error = None
            noaa_xgb_ready = True
            try:
                manifest_data = json.loads(
                    (settings.xgboost_noaa_model_dir.resolve() / "manifest.json").read_text(
                        encoding="utf-8"
                    )
                )
                noaa_xgb_model_id = str(manifest_data.get("model_id", noaa_xgb_model_id))
            except Exception:
                pass
        else:
            noaa_xgb_status = "unavailable"
            noaa_xgb_error = err_code or "BLEACHING_RISK_NOAA_UNAVAILABLE"

    # 4. YOLO11 Coral Detection (failed held-out gate -> disabled unless gatePassed=True)
    det_status: CapabilityStatus = "disabled"
    det_error: str | None = "CORAL_DETECTION_DISABLED"
    det_model_id: str | None = None
    det_revision: str | None = None
    det_license: str | None = None
    det_gate_passed = False
    if settings.enable_coral_detection:
        if coral_detector is not None:
            det_status = _map_runtime_status(getattr(coral_detector, "status", "unavailable"))
            det_error = getattr(coral_detector, "error_code", None)
            if getattr(coral_detector, "is_ready", False):
                det_model_id = getattr(coral_detector, "model_id", None)
                det_revision = getattr(coral_detector, "revision", None)
                det_license = getattr(coral_detector, "license", None)
                det_gate_passed = bool(getattr(coral_detector, "gate_passed", False))
        else:
            det_status = "unavailable"
            det_error = "DETECTION_UNAVAILABLE"

    det_live = bool(
        settings.enable_coral_detection
        and coral_detector is not None
        and getattr(coral_detector, "is_ready", False)
        and det_gate_passed
    )
    det_category = (
        "Integrated — Custom Trained & Validated"
        if det_live
        else "Experimental / Research-Only (Gated — Not Live Integrated)"
    )
    det_disclaimer = (
        "Custom-trained YOLO11 hard-coral detector passed held-out evaluation gate; "
        "bounding boxes are localization candidates only and manual hard-coral ROI confirmation remains mandatory before M1 classification."
        if det_live
        else "Gated out of live UI after sequence-grouped evaluation (mAP50=0.3914, recall=0.3879 below 0.45 gate); generic COCO models are never exposed."
    )

    # 5. EfficientNetV2-S Morphology Taxonomy (passed dive-site-disjoint gate -> live integrated)
    tax_status: CapabilityStatus = "disabled"
    tax_error: str | None = "TAXONOMY_DISABLED"
    tax_ready = False
    tax_model_id: str | None = "reefguard-efficientnetv2s-coral-morphology"
    tax_revision: str | None = None
    tax_license: str | None = "Apache-2.0"
    if settings.enable_species_taxonomy:
        if taxonomy is not None:
            tax_status = _map_runtime_status(getattr(taxonomy, "status", "unavailable"))
            tax_error = getattr(taxonomy, "error_code", None)
            tax_ready = bool(getattr(taxonomy, "is_ready", False))
            tax_model_id = getattr(taxonomy, "model_id", tax_model_id)
            rev = getattr(taxonomy, "revision", None)
            tax_revision = rev if rev and rev != "unconfigured" else None
            tax_license = getattr(taxonomy, "license", tax_license)
        elif settings.skip_model_load:
            tax_status = "unavailable"
            tax_error = "TAXONOMY_LOAD_SKIPPED"
        else:
            wp = settings.taxonomy_weights_path
            if wp is not None and wp.is_file() and wp.with_suffix(".json").is_file():
                try:
                    meta = json.loads(wp.with_suffix(".json").read_text(encoding="utf-8"))
                    tax_model_id = str(meta.get("modelId", tax_model_id))
                    tax_revision = str(meta.get("revision", "")) or None
                    tax_license = str(meta.get("license", tax_license))
                    tax_status = "ready"
                    tax_error = None
                    tax_ready = True
                except Exception:
                    tax_status = "failed"
                    tax_error = "TAXONOMY_LOAD_FAILED"
            else:
                tax_status = "unavailable"
                tax_error = "TAXONOMY_WEIGHTS_MISSING"

    # 6. ViT Visual Explainability (passed eager-vs-sdpa parity & class distinctness gates)
    xai_status: CapabilityStatus = "disabled"
    xai_error: str | None = "VIT_XAI_DISABLED"
    xai_ready = False
    if settings.enable_vit_xai:
        if vision.is_ready:
            xai_status = "ready"
            xai_error = None
            xai_ready = True
        else:
            xai_status = "unavailable"
            xai_error = vision.error_code or "VIT_XAI_UNAVAILABLE"

    # 7. Copernicus Marine Service (verified functional/cached readiness only)
    cop_svc = copernicus if copernicus is not None else CopernicusService(settings)
    if hasattr(cop_svc, "evaluate_state"):
        cop_raw_status, cop_error, cop_live = cop_svc.evaluate_state(db=db)
    else:
        cop_raw_status = getattr(cop_svc, "status", "blocked")
        cop_error = getattr(cop_svc, "error_code", "CREDENTIALS_REQUIRED")
        cop_live = bool(getattr(cop_svc, "live_integrated", False))
    cop_status = _map_runtime_status(cop_raw_status)
    cop_category = (
        "Integrated — External Data Feed (Copernicus Marine)"
        if cop_status == "ready"
        else "Blocked / Deferred (Data, Compute, License, or API Constraint)"
    )

    return {
        "bleaching_classifier": CapabilityInfo(
            id="bleaching_classifier",
            label="M1 Hard-Coral Bleaching Classifier (ViT)",
            category="Production / Baseline Retained (Pretrained Verified)",
            status=_map_runtime_status(vision.status),
            enabled=True,
            live_integrated=vision.is_ready,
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
            category="Integrated — Pretrained / Deterministic Pipeline",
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
            category="Integrated — Custom Trained & Validated",
            status=lstm_status,
            enabled=settings.enable_sst_forecast,
            live_integrated=settings.enable_sst_forecast and lstm_ready,
            model_id=lstm_model_id,
            revision=None,
            license=lstm_license,
            disclaimer=(
                "Experimental regional SST trajectory module (7/14/30-day horizons); requires >=60 valid NOAA calendar days and is never presented as validated bleaching prediction."
            ),
            error_code=lstm_error,
        ),
        "bleaching_risk_xgboost": CapabilityInfo(
            id="bleaching_risk_xgboost",
            label="XGBoost Bleaching Model + TreeExplainer SHAP (Research)",
            category="Experimental / Research-Only (Gated — Not Live Integrated)",
            status=xgb_status,
            enabled=settings.enable_bleaching_risk_model,
            live_integrated=False,
            model_id="reefguard-xgb-bcodmo-773466",
            revision=None,
            license="agpl-3.0",
            disclaimer=(
                "Research evaluation module trained on BCO-DMO 773466; not connected to live NOAA Virtual Station rows due to missing benthic site predictors."
            ),
            error_code=xgb_error,
        ),
        "bleaching_risk_noaa": CapabilityInfo(
            id="bleaching_risk_noaa",
            label="Operational NOAA CRW v3.1 XGBoost + TreeExplainer SHAP",
            category="Integrated — Custom Trained & Validated",
            status=noaa_xgb_status,
            enabled=settings.enable_noaa_bleaching_risk,
            live_integrated=settings.enable_noaa_bleaching_risk and noaa_xgb_ready,
            model_id=noaa_xgb_model_id,
            revision=None,
            license="agpl-3.0",
            disclaimer=OPERATIONAL_DISCLAIMER,
            error_code=noaa_xgb_error,
        ),
        "coral_detection": CapabilityInfo(
            id="coral_detection",
            label="YOLO11 Coral Region Detection",
            category=det_category,
            status=det_status,
            enabled=settings.enable_coral_detection,
            live_integrated=det_live,
            model_id=det_model_id,
            revision=det_revision,
            license=det_license,
            disclaimer=det_disclaimer,
            error_code=det_error,
        ),
        "species_taxonomy": CapabilityInfo(
            id="species_taxonomy",
            label="EfficientNetV2-S Coral Morphology Taxonomy (4-Class)",
            category="Integrated — Custom Trained & Validated",
            status=tax_status,
            enabled=settings.enable_species_taxonomy,
            live_integrated=settings.enable_species_taxonomy and tax_ready,
            model_id=tax_model_id,
            revision=tax_revision,
            license=tax_license,
            disclaimer=(
                "Morphology-level classifier (branching, massive_meandering, table_acropora, other_coral) on user-confirmed hard-coral ROIs only; never claims species identity or overrides M1 health."
            ),
            error_code=tax_error,
        ),
        "vit_xai": CapabilityInfo(
            id="vit_xai",
            label="ViT Visual Explainability (Gradient-Weighted Attention Rollout)",
            category="Integrated — Pretrained / Deterministic Pipeline",
            status=xai_status,
            enabled=settings.enable_vit_xai,
            live_integrated=settings.enable_vit_xai and xai_ready,
            model_id=vision.model_id,
            revision=vision.revision,
            license=M1_LICENSE,
            disclaimer=XAI_DISCLAIMER,
            error_code=xai_error,
        ),
        "copernicus_marine": CapabilityInfo(
            id="copernicus_marine",
            label="Copernicus Marine Service Integration",
            category=cop_category,
            status=cop_status,
            enabled=settings.enable_copernicus,
            live_integrated=cop_live,
            model_id=COPERNICUS_PRODUCT_ID,
            revision=None,
            license=COPERNICUS_LICENSE,
            disclaimer=COPERNICUS_DISCLAIMER,
            error_code=cop_error,
        ),
    }
