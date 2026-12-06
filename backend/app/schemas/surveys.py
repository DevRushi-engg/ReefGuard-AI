"""Survey creation, detail, and list schemas."""
from __future__ import annotations

import datetime as dt
import math
from typing import Any, Literal
import uuid

from pydantic import Field, field_validator, model_validator

from app.schemas.climate import ClimateResult
from app.schemas.common import CamelModel


class RoiBox(CamelModel):
    x: float
    y: float
    w: float
    h: float

    @model_validator(mode="after")
    def validate_bounds(self) -> RoiBox:
        for name, val in (("x", self.x), ("y", self.y), ("w", self.w), ("h", self.h)):
            if not math.isfinite(val):
                raise ValueError(f"ROI {name} must be finite")
        if self.x < 0.0 or self.x >= 1.0:
            raise ValueError("ROI x must be in [0, 1)")
        if self.y < 0.0 or self.y >= 1.0:
            raise ValueError("ROI y must be in [0, 1)")
        if self.w <= 0.0 or self.h <= 0.0:
            raise ValueError("ROI width and height must be > 0")
        if self.x + self.w > 1.0 + 1e-6:
            raise ValueError("ROI x + w exceeds normalized image width 1.0")
        if self.y + self.h > 1.0 + 1e-6:
            raise ValueError("ROI y + h exceeds normalized image height 1.0")
        return self


class ImageOrigin(CamelModel):
    label: str | None = Field(default=None, max_length=200)
    lat: float | None = Field(default=None, ge=-90.0, le=90.0)
    lon: float | None = Field(default=None, ge=-180.0, le=180.0)
    captured_on: dt.date | None = None
    provenance: Literal["known", "unknown"] = "unknown"

    @field_validator("label", mode="before")
    @classmethod
    def normalize_label(cls, v: Any) -> str | None:
        if v is None:
            return None
        s = v if isinstance(v, str) else str(v)
        if "\x00" in s:
            raise ValueError("label must not contain NUL bytes")
        s = s.strip()
        return s or None


class SurveyCreateRequest(CamelModel):
    upload_id: uuid.UUID
    roi: RoiBox
    roi_method: Literal["manual", "segmentation_assisted"] = "manual"
    hard_coral_confirmed: bool
    image_origin: ImageOrigin = Field(default_factory=ImageOrigin)
    environment_region_id: str | None = None
    environment_as_of: dt.date | None = None
    pairing_confirmed: bool = False
    segmentation_id: uuid.UUID | None = None
    preprocessing_id: uuid.UUID | None = None
    sam2_segmentation_id: uuid.UUID | None = None
    detection_id: uuid.UUID | None = None
    selected_detection_box_id: str | None = Field(default=None, max_length=100)
    enable_xai: bool = False
    enable_taxonomy: bool = False
    notes: str = Field(default="", max_length=2000)

    @field_validator("environment_region_id", mode="before")
    @classmethod
    def normalize_region_id(cls, v: Any) -> str | None:
        if v is None:
            return None
        s = v if isinstance(v, str) else str(v)
        if "\x00" in s:
            raise ValueError("environmentRegionId must not contain NUL bytes")
        s = s.strip()
        return s or None

    @field_validator("selected_detection_box_id", mode="before")
    @classmethod
    def normalize_selected_detection_box_id(cls, v: Any) -> str | None:
        if v is None:
            return None
        s = v if isinstance(v, str) else str(v)
        if "\x00" in s:
            raise ValueError("selectedDetectionBoxId must not contain NUL bytes")
        s = s.strip()
        return s or None

    @field_validator("notes")
    @classmethod
    def reject_nul_in_notes(cls, v: str) -> str:
        if "\x00" in v:
            raise ValueError("notes must not contain NUL bytes")
        return v


class HealthResult(CamelModel):
    status: Literal["complete", "unavailable", "failed"]
    raw_label: Literal["CORAL", "CORAL_BL"] | None = None
    display_label: Literal["Healthy hard coral", "Bleached hard coral"] | None = None
    scores: dict[str, float] | None = None
    review_required: bool
    threshold: float
    model_id: str
    revision: str
    device: str
    roi: RoiBox
    roi_method: Literal["manual", "segmentation_assisted"]
    preprocessing_version: str
    runtime_version: str
    elapsed_ms: float | None = None
    error_code: str | None = None
    warnings: list[str]


class SurveyImageMeta(CamelModel):
    upload_id: uuid.UUID
    width: int
    height: int
    original_sha256: str
    preview_url: str
    crop_url: str


class RecommendationItem(CamelModel):
    rule_id: str
    text: str
    evidence: list[str]


class SurveyRecord(CamelModel):
    id: uuid.UUID
    created_at: dt.datetime
    status: Literal["complete", "partial", "running", "failed"]
    image: SurveyImageMeta
    image_origin: ImageOrigin
    environment_region_id: str | None = None
    environment_as_of: dt.date | None = None
    pairing_confirmed: bool
    pairing_status: Literal["paired", "unpaired", "climate_unavailable"]
    temporal_context: Literal[
        "matched_observation",
        "historical_context",
        "unverified_temporal_match",
        "unpaired",
    ] = "unpaired"
    geographical_match: Literal["matched", "mismatched", "unverified"] = "unverified"
    legacy_rule_warning: str | None = None
    notes: str
    health: HealthResult | None = None
    climate: ClimateResult | None = None
    segmentation: dict[str, Any] | None = None
    preprocessing: dict[str, Any] | None = None
    detection: dict[str, Any] | None = None
    taxonomy: dict[str, Any] | None = None
    xai: dict[str, Any] | None = None
    environmental_models: dict[str, Any] | None = None
    recommendations: list[RecommendationItem]
    rule_version: str
    warnings: list[str]


class SurveyListResponse(CamelModel):
    items: list[SurveyRecord]
    total: int
    limit: int
    offset: int
