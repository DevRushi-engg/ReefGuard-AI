"""SAM2.1 promptable segmentation schemas (v0.3 R2)."""
from __future__ import annotations

import math
from typing import Literal
import uuid

from pydantic import Field, field_validator, model_validator

from app.schemas.common import CamelModel
from app.schemas.surveys import RoiBox


class Sam2Point(CamelModel):
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    label: Literal[0, 1]

    @field_validator("x", "y")
    @classmethod
    def check_finite(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("Point coordinates must be finite")
        return v


class Sam2SegmentRequest(CamelModel):
    points: list[Sam2Point] = Field(default_factory=list, max_length=16)
    box: RoiBox | None = None
    preprocess_id: uuid.UUID | None = None

    @model_validator(mode="after")
    def require_at_least_one_prompt(self) -> Sam2SegmentRequest:
        if not self.points and self.box is None:
            raise ValueError("At least one point prompt or bounding box prompt is required.")
        return self


class Sam2SegmentResponse(CamelModel):
    segmentation_id: uuid.UUID
    upload_id: uuid.UUID
    width: int
    height: int
    model_id: str
    revision: str
    mask_url: str
    overlay_url: str
    hard_coral_pixel_count: int
    visible_selected_fraction: float
    roi_candidate: RoiBox | None = None
    predicted_iou: float | None = None
    elapsed_ms: float
    warnings: list[str]
