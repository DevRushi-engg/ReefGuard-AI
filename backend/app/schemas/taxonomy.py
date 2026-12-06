"""Coral genus/morphology taxonomy schemas (v0.3 R5 / Phase 5)."""
from __future__ import annotations

from typing import Literal
import uuid

from pydantic import Field

from app.schemas.common import CamelModel
from app.schemas.surveys import RoiBox


class TaxonomyRequest(CamelModel):
    roi: RoiBox
    hard_coral_confirmed: bool
    preprocess_id: uuid.UUID | None = None


class TaxonomyResponse(CamelModel):
    taxonomy_id: uuid.UUID
    upload_id: uuid.UUID
    status: Literal["complete", "unavailable", "failed"]
    level: Literal["genus", "morphology"]
    predicted_class: str
    display_label: str
    scores: dict[str, float]
    confidence: float = Field(ge=0.0, le=1.0)
    threshold: float = Field(ge=0.0, le=1.0)
    review_required: bool
    model_id: str
    revision: str
    device: str
    roi: RoiBox
    elapsed_ms: float
    warnings: list[str]
