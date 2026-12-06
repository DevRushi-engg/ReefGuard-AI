"""Research evaluation & TreeExplainer SHAP service for BCO-DMO 773466 XGBoost model."""
from __future__ import annotations

import json
import math
from pathlib import Path
import threading
from typing import Any

import numpy as np
import shap
import xgboost as xgb

from app.config import Settings
from app.exceptions import AppError
from app.schemas.bleaching_risk import (
    BleachingRiskEvaluationResponse,
    BleachingRiskExplainRequest,
    BleachingRiskExplainResponse,
    FeatureMetadataItem,
    HeldoutSamplePreview,
    ShapFeatureContribution,
)

ALLOWED_PLOT_FILES = {
    "shap_summary_bar.png",
    "shap_beeswarm.png",
    "shap_waterfall_high_risk.png",
    "shap_waterfall_low_risk.png",
}

RESEARCH_DISCLAIMER = (
    "Research Evaluation Module trained on BCO-DMO 773466 (van Woesik & Kratochwill 2022, CC-BY-4.0). "
    "This retrospective classifier is NOT connected to live Indian NOAA Virtual Stations because NOAA "
    ".txt feeds lack required benthic/site predictors (Depth_m, Exposure, Turbidity, Cyclone_Frequency, "
    "Distance_to_Shore) and use 90th-percentile HotSpot definitions incompatible with CoRTAD predictors. "
    "Outputs are research model probabilities, not calibrated ecological diagnoses."
)


class BleachingRiskService:
    """Thread-safe lazy loader & inference/SHAP service for the .ubj/.json XGBoost model."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._lock = threading.Lock()
        self._loaded = False
        self._booster: xgb.Booster | None = None
        self._explainer: shap.TreeExplainer | None = None
        self._metadata: dict[str, Any] | None = None
        self._heldout_samples: list[dict[str, Any]] | None = None
        self._samples_by_id: dict[str, dict[str, Any]] = {}

    def _model_dir(self) -> Path:
        return self._settings.xgboost_model_dir.resolve()

    def _artifact_dir(self) -> Path:
        return self._settings.xgboost_artifact_dir.resolve()

    def _ensure_loaded(self) -> None:
        if self._loaded and self._booster is not None and self._explainer is not None:
            return
        with self._lock:
            if self._loaded and self._booster is not None and self._explainer is not None:
                return
            model_dir = self._model_dir()
            meta_path = model_dir / "metadata.json"
            ubj_path = model_dir / "model.ubj"
            json_model_path = model_dir / "model.json"
            samples_path = model_dir / "heldout_samples.json"

            model_path = ubj_path if ubj_path.is_file() else json_model_path
            if not meta_path.is_file() or not model_path.is_file():
                raise AppError(
                    status_code=503,
                    code="BLEACHING_RISK_UNAVAILABLE",
                    message=(
                        "XGBoost bleaching research model artifacts (.ubj/.json and metadata.json) "
                        "are not present on disk."
                    ),
                )

            try:
                metadata = json.loads(meta_path.read_text(encoding="utf-8"))
                booster = xgb.Booster()
                booster.load_model(str(model_path))
                booster.set_param({"nthread": 4})

                try:
                    explainer = shap.TreeExplainer(booster)
                except ValueError:
                    cfg = json.loads(booster.save_config())
                    raw_bs = cfg["learner"]["learner_model_param"]["base_score"]
                    if isinstance(raw_bs, str) and raw_bs.startswith("[") and raw_bs.endswith("]"):
                        cfg["learner"]["learner_model_param"]["base_score"] = raw_bs.strip("[]")
                        booster.load_config(json.dumps(cfg))
                    explainer = shap.TreeExplainer(booster)

                heldout: list[dict[str, Any]] = []
                if samples_path.is_file():
                    heldout = json.loads(samples_path.read_text(encoding="utf-8"))
            except AppError:
                raise
            except Exception as exc:
                raise AppError(
                    status_code=503,
                    code="BLEACHING_RISK_UNAVAILABLE",
                    message=f"Failed to load XGBoost/SHAP research artifacts: {type(exc).__name__}",
                ) from exc

            self._metadata = metadata
            self._booster = booster
            self._explainer = explainer
            self._heldout_samples = heldout
            self._samples_by_id = {str(item["sample_id"]): item for item in heldout}
            self._loaded = True

    def get_evaluation(self) -> BleachingRiskEvaluationResponse:
        self._ensure_loaded()
        assert self._metadata is not None
        assert self._heldout_samples is not None

        art_dir = self._artifact_dir()
        eval_path = art_dir / "eval_metrics.json"
        audit_path = art_dir / "bcodmo_audit.json"
        if not eval_path.is_file() or not audit_path.is_file():
            raise AppError(
                status_code=503,
                code="BLEACHING_RISK_UNAVAILABLE",
                message="BCO-DMO 773466 audit or XGBoost evaluation JSON is missing.",
            )

        eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
        audit_data = json.loads(audit_path.read_text(encoding="utf-8"))

        feature_names: list[str] = list(self._metadata["feature_names"])
        feature_desc: dict[str, dict[str, str]] = self._metadata["feature_descriptions"]
        feature_schema = [
            FeatureMetadataItem(
                name=fname,
                unit=feature_desc[fname]["unit"],
                description=feature_desc[fname]["description"],
            )
            for fname in feature_names
        ]

        plot_urls: dict[str, str] = {}
        for key, fname in eval_data.get("shap_verification", {}).get("plots", {}).items():
            if fname in ALLOWED_PLOT_FILES and (art_dir / fname).is_file():
                plot_urls[key] = f"/api/v1/research/bleaching-risk/plots/{fname}"

        heldout_previews = [
            HeldoutSamplePreview(
                sample_id=str(s["sample_id"]),
                site_id=int(s["site_id"]),
                date=str(s["date"]),
                ocean_name=s.get("ocean_name"),
                country_name=s.get("country_name"),
                observed_percent_bleaching=float(s["observed_percent_bleaching"]),
                observed_label=int(s["observed_label"]),
                features=dict(s["features"]),
            )
            for s in self._heldout_samples
        ]

        warnings = [
            "Model trained on retrospective BCO-DMO 773466 survey events (>=10% mean event bleaching); not a live Indian station forecast.",
            "Informative missingness bias detected in BCO-DMO 773466: Depth_m=NaN correlates with historical bleaching compilations (69.2% vs 24.8% positive).",
            "Softmax/logistic probabilities under scale_pos_weight weighting are shifted toward positive recall and are not calibrated ecological certainty.",
        ]

        return BleachingRiskEvaluationResponse(
            model_id=str(self._metadata["model_id"]),
            status="experimental",
            live_integration_allowed=False,
            live_integration_gate=eval_data["live_integration_gate"],
            dataset_provenance=audit_data["provenance"],
            dataset_summary=eval_data["dataset_summary"],
            split_methodology=eval_data["split_methodology"],
            site_grouped_evaluation=eval_data["site_grouped_evaluation"],
            chronological_evaluation=eval_data["chronological_evaluation"],
            shap_verification=eval_data["shap_verification"],
            feature_schema=feature_schema,
            heldout_samples=heldout_previews,
            plot_urls=plot_urls,
            warnings=warnings,
            disclaimer=RESEARCH_DISCLAIMER,
        )

    def explain(self, payload: BleachingRiskExplainRequest) -> BleachingRiskExplainResponse:
        self._ensure_loaded()
        assert self._metadata is not None
        assert self._booster is not None
        assert self._explainer is not None

        feature_names: list[str] = list(self._metadata["feature_names"])
        feature_desc: dict[str, dict[str, str]] = self._metadata["feature_descriptions"]

        observed_pb: float | None = None
        observed_label: int | None = None
        base_features: dict[str, float | None] = {f: None for f in feature_names}

        if payload.sample_id:
            sample = self._samples_by_id.get(payload.sample_id)
            if sample is None:
                raise AppError(
                    status_code=404,
                    code="SAMPLE_NOT_FOUND",
                    message=f"Held-out sample '{payload.sample_id}' was not found.",
                    field="sampleId",
                )
            observed_pb = float(sample["observed_percent_bleaching"])
            observed_label = int(sample["observed_label"])
            for k, v in sample["features"].items():
                if k in base_features:
                    base_features[k] = v

        if payload.features is not None:
            unknown = sorted(set(payload.features.keys()) - set(feature_names))
            if unknown:
                raise AppError(
                    status_code=422,
                    code="UNKNOWN_FEATURES",
                    message=f"Unknown feature keys: {', '.join(unknown)}",
                    field="features",
                )
            for k, v in payload.features.items():
                base_features[k] = v

        # Validate semantic ranges for provided features
        month_val = base_features.get("Date_Month")
        if month_val is not None and not (1.0 <= month_val <= 12.0):
            raise AppError(
                status_code=422,
                code="INVALID_FEATURE_RANGE",
                message="Date_Month must be between 1 and 12.",
                field="features.Date_Month",
            )
        depth_val = base_features.get("Depth_m")
        if depth_val is not None and not (0.0 <= depth_val <= 150.0):
            raise AppError(
                status_code=422,
                code="INVALID_FEATURE_RANGE",
                message="Depth_m must be between 0 and 150 meters.",
                field="features.Depth_m",
            )

        vec = np.array(
            [
                np.nan if base_features[f] is None else float(base_features[f])  # type: ignore[arg-type]
                for f in feature_names
            ],
            dtype=np.float32,
        ).reshape(1, -1)

        with self._lock:
            dmat = xgb.DMatrix(vec, feature_names=feature_names, missing=np.nan)
            prob = float(self._booster.predict(dmat)[0])
            margin = float(self._booster.predict(dmat, output_margin=True)[0])
            shap_arr = np.asarray(self._explainer.shap_values(vec), dtype=np.float64)[0]
            # Read expected_value AFTER shap_values() so xgboost 3.x pred_contribs bias is populated
            base_val = float(np.ravel(self._explainer.expected_value)[0])

        prob = max(0.0, min(1.0, prob))
        shap_sum = float(np.sum(shap_arr))
        additivity_err = float(abs((base_val + shap_sum) - margin))

        missing_features = [f for f in feature_names if base_features[f] is None]
        contributions: list[ShapFeatureContribution] = []
        for idx, fname in enumerate(feature_names):
            sv = float(shap_arr[idx])
            if not math.isfinite(sv):
                sv = 0.0
            direction: str
            if sv > 1e-6:
                direction = "increases_risk"
            elif sv < -1e-6:
                direction = "decreases_risk"
            else:
                direction = "neutral"
            contributions.append(
                ShapFeatureContribution(
                    feature=fname,
                    value=base_features[fname],
                    shap_value=round(sv, 6),
                    abs_shap_value=round(abs(sv), 6),
                    direction=direction,  # type: ignore[arg-type]
                    unit=feature_desc[fname]["unit"],
                    description=feature_desc[fname]["description"],
                )
            )
        contributions.sort(key=lambda c: c.abs_shap_value, reverse=True)

        warnings: list[str] = [
            "Predicted probability reflects BCO-DMO 773466 training distribution with scale_pos_weight balancing, not calibrated field risk."
        ]
        if "Depth_m" in missing_features:
            warnings.append(
                "Depth_m is missing (NaN): in BCO-DMO 773466, missing Depth_m strongly correlates with historical bleaching compilations; treat missing-depth SHAP attribution cautiously."
            )
        if len(missing_features) >= 6:
            warnings.append(
                f"{len(missing_features)}/{len(feature_names)} predictors are missing and routed via XGBoost native missing branches."
            )

        return BleachingRiskExplainResponse(
            model_id=str(self._metadata["model_id"]),
            model_format=str(self._metadata["model_format"]),
            model_sha256=str(self._metadata["model_sha256"]),
            task_name=str(self._metadata["task"]["name"]),
            sample_id=payload.sample_id,
            observed_percent_bleaching=observed_pb,
            observed_label=observed_label,
            predicted_probability=round(prob, 6),
            predicted_label=1 if prob >= 0.5 else 0,
            decision_threshold=0.5,
            raw_margin=round(margin, 6),
            shap_base_value=round(base_val, 6),
            shap_sum=round(shap_sum, 6),
            additivity_error=additivity_err,
            contributions=contributions,
            missing_features=missing_features,
            warnings=warnings,
            disclaimer=RESEARCH_DISCLAIMER,
        )

    def resolve_plot_path(self, plot_name: str) -> Path:
        if plot_name not in ALLOWED_PLOT_FILES:
            raise AppError(
                status_code=404,
                code="PLOT_NOT_FOUND",
                message="Requested SHAP evaluation plot is not recognized.",
            )
        art_dir = self._artifact_dir()
        candidate = (art_dir / plot_name).resolve()
        if not candidate.is_relative_to(art_dir) or not candidate.is_file():
            raise AppError(
                status_code=404,
                code="PLOT_NOT_FOUND",
                message="Requested SHAP evaluation plot file is not available on disk.",
            )
        return candidate


_SERVICE_CACHE_LOCK = threading.Lock()
_SERVICE_CACHE: dict[tuple[str, str], BleachingRiskService] = {}


def get_cached_bleaching_risk_service(settings: Settings) -> BleachingRiskService:
    key = (
        str(settings.xgboost_model_dir.resolve()),
        str(settings.xgboost_artifact_dir.resolve()),
    )
    with _SERVICE_CACHE_LOCK:
        svc = _SERVICE_CACHE.get(key)
        if svc is None:
            svc = BleachingRiskService(settings)
            _SERVICE_CACHE[key] = svc
        return svc
