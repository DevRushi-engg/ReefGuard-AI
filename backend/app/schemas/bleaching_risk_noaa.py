"""Pydantic schemas for the operational NOAA CRW v3.1 XGBoost + TreeExplainer SHAP module."""
from __future__ import annotations

import datetime as dt
import math
from typing import Any, Literal

from pydantic import Field, field_validator

from app.schemas.common import CamelModel


class NoaaFeatureMetadataItem(CamelModel):
    name: str
    unit: str
    description: str


class NoaaPresetLocation(CamelModel):
    id: str
    label: str
    latitude_deg: float
    longitude_deg: float
    region_note: str


class NoaaShapContribution(CamelModel):
    feature: str
    value: float | None = None
    shap_value: float
    abs_shap_value: float
    direction: Literal["increases_risk", "decreases_risk", "neutral"]
    unit: str
    description: str


class NoaaCrwInputProvenance(CamelModel):
    erddap_dataset_ids: list[str]
    erddap_server: str
    matched_grid_lat: float
    matched_grid_lon: float
    grid_distance_km: float
    assessment_date: str
    fetched_at: str
    cache_hit: bool
    history_days_used: int = Field(ge=0)
    valid_days_84d: int = Field(ge=0)


class NoaaBleachingModelInfoResponse(CamelModel):
    model_id: str
    model_format: str
    model_sha256: str
    task_name: str
    status: Literal["ready", "unavailable", "disabled"]
    decision_threshold: float = Field(ge=0.0, le=1.0)
    dataset_provenance: dict[str, Any]
    feature_schema: list[NoaaFeatureMetadataItem]
    site_grouped_evaluation: dict[str, Any]
    chronological_evaluation: dict[str, Any]
    indian_region_evaluation: dict[str, Any]
    matching_audit_summary: dict[str, Any]
    lstm_feasibility_verdict: dict[str, Any]
    preset_locations: list[NoaaPresetLocation]
    limitations: list[str]
    disclaimer: str


class NoaaBleachingAssessRequest(CamelModel):
    latitude_deg: float
    longitude_deg: float
    assessment_date: str | dt.date | None = None
    use_cache: bool = True

    @field_validator("latitude_deg", "longitude_deg")
    @classmethod
    def validate_finite_coord(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("Coordinate must be a finite number.")
        return v

    @field_validator("assessment_date")
    @classmethod
    def validate_assessment_date_input(
        cls, v: str | dt.date | None
    ) -> dt.date | None:
        if v is None:
            return None
        if isinstance(v, dt.datetime):
            return v.date()
        if isinstance(v, dt.date):
            return v
        if isinstance(v, str):
            if "\x00" in v:
                raise ValueError("assessmentDate must not contain NUL bytes.")
            stripped = v.strip()
            if not stripped:
                return None
            try:
                return dt.date.fromisoformat(stripped)
            except ValueError as exc:
                raise ValueError(
                    "assessmentDate must be a valid ISO date (YYYY-MM-DD)."
                ) from exc
        raise ValueError("assessmentDate must be a valid ISO date (YYYY-MM-DD).")


class NoaaBleachingAssessResponse(CamelModel):
    model_id: str
    model_format: str
    model_sha256: str
    task_name: str
    predicted_probability: float = Field(ge=0.0, le=1.0)
    predicted_label: int = Field(ge=0, le=1)
    decision_threshold: float = Field(ge=0.0, le=1.0)
    risk_category: Literal["low", "moderate", "high"]
    raw_margin: float
    shap_base_value: float
    shap_sum: float
    additivity_error: float = Field(ge=0.0)
    contributions: list[NoaaShapContribution]
    computed_features: dict[str, float]
    input_provenance: NoaaCrwInputProvenance
    warnings: list[str]
    limitations: list[str]
    disclaimer: str
