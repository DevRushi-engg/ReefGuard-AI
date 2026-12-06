"""Coral region detection schemas (v0.3 R5 / Phase 4)."""
from __future__ import annotations

import math
import uuid

from pydantic import Field, field_validator, model_validator

from app.schemas.common import CamelModel


class DetectionRequest(CamelModel):
    confidence_threshold: float | None = Field(default=None, ge=0.05, le=0.95)
    preprocess_id: uuid.UUID | None = None


class DetectionBox(CamelModel):
    id: str
    x: float
    y: float
    w: float
    h: float
    confidence: float = Field(ge=0.0, le=1.0)
    label: str

    @field_validator("confidence")
    @classmethod
    def check_finite_conf(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("confidence must be finite")
        return v

    @model_validator(mode="after")
    def validate_bounds(self) -> DetectionBox:
        for name, val in (("x", self.x), ("y", self.y), ("w", self.w), ("h", self.h)):
            if not math.isfinite(val):
                raise ValueError(f"Box {name} must be finite")
        if self.x < 0.0 or self.x >= 1.0:
            raise ValueError("Box x must be in [0, 1)")
        if self.y < 0.0 or self.y >= 1.0:
            raise ValueError("Box y must be in [0, 1)")
        if self.w <= 0.0 or self.h <= 0.0:
            raise ValueError("Box width and height must be > 0")
        if self.x + self.w > 1.0 + 1e-6:
            raise ValueError("Box x + w exceeds normalized width 1.0")
        if self.y + self.h > 1.0 + 1e-6:
            raise ValueError("Box y + h exceeds normalized height 1.0")
        return self


class DetectionResponse(CamelModel):
    detection_id: uuid.UUID
    upload_id: uuid.UUID
    width: int
    height: int
    model_id: str
    revision: str
    confidence_threshold: float
    boxes: list[DetectionBox]
    overlay_url: str
    elapsed_ms: float
    warnings: list[str]
