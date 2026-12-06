"""Pydantic schemas for the BCO-DMO 773466 XGBoost + TreeExplainer SHAP research module."""
from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator

from app.schemas.common import CamelModel


class FeatureMetadataItem(CamelModel):
    name: str
    unit: str
    description: str


class HeldoutSamplePreview(CamelModel):
    sample_id: str
    site_id: int
    date: str
    ocean_name: str | None = None
    country_name: str | None = None
    observed_percent_bleaching: float
    observed_label: int
    features: dict[str, float | None]


class ShapFeatureContribution(CamelModel):
    feature: str
    value: float | None = None
    shap_value: float
    abs_shap_value: float
    direction: Literal["increases_risk", "decreases_risk", "neutral"]
    unit: str
    description: str


class BleachingRiskExplainRequest(CamelModel):
    sample_id: str | None = None
    features: dict[str, float | None] | None = None

    @field_validator("features")
    @classmethod
    def validate_finite_features(
        cls, v: dict[str, float | None] | None
    ) -> dict[str, float | None] | None:
        if v is None:
            return None
        for key, val in v.items():
            if val is not None and not math.isfinite(val):
                raise ValueError(f"Feature '{key}' must be finite.")
        return v

    @model_validator(mode="after")
    def require_sample_or_features(self) -> BleachingRiskExplainRequest:
        if not self.sample_id and self.features is None:
            raise ValueError("Provide either sampleId or an explicit features dictionary.")
        return self


class BleachingRiskExplainResponse(CamelModel):
    model_id: str
    model_format: str
    model_sha256: str
    task_name: str
    sample_id: str | None = None
    observed_percent_bleaching: float | None = None
    observed_label: int | None = None
    predicted_probability: float = Field(ge=0.0, le=1.0)
    predicted_label: int = Field(ge=0, le=1)
    decision_threshold: float = Field(ge=0.0, le=1.0)
    raw_margin: float
    shap_base_value: float
    shap_sum: float
    additivity_error: float = Field(ge=0.0)
    contributions: list[ShapFeatureContribution]
    missing_features: list[str]
    warnings: list[str]
    disclaimer: str


class BleachingRiskEvaluationResponse(CamelModel):
    model_id: str
    status: Literal["experimental"]
    live_integration_allowed: bool
    live_integration_gate: dict[str, Any]
    dataset_provenance: dict[str, Any]
    dataset_summary: dict[str, Any]
    split_methodology: dict[str, Any]
    site_grouped_evaluation: dict[str, Any]
    chronological_evaluation: dict[str, Any]
    shap_verification: dict[str, Any]
    feature_schema: list[FeatureMetadataItem]
    heldout_samples: list[HeldoutSamplePreview]
    plot_urls: dict[str, str]
    warnings: list[str]
    disclaimer: str
