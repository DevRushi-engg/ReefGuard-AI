"""P1 semantic segmentation schemas (S11 / T23)."""
from __future__ import annotations

import uuid

from app.schemas.common import CamelModel


class PixelBox(CamelModel):
    x0: int
    y0: int
    x1: int
    y1: int


class RoiCandidate(CamelModel):
    id: str
    x: float
    y: float
    w: float
    h: float
    pixel_box: PixelBox
    occupancy: float
    meets_occupancy_threshold: bool
    hard_coral_pixels: int


class SemanticClassStat(CamelModel):
    class_id: int
    label: str
    is_hard_coral: bool
    pixel_count: int
    fraction: float


class SegmentationResponse(CamelModel):
    segmentation_id: uuid.UUID
    upload_id: uuid.UUID
    width: int
    height: int
    model_id: str
    revision: str
    allowlist_version: str
    mask_url: str
    overlay_url: str
    visible_hard_coral_fraction: float
    hard_coral_pixel_count: int
    class_counts: list[SemanticClassStat]
    roi_candidates: list[RoiCandidate]
    elapsed_ms: float
    warnings: list[str]
