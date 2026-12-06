"""OpenCV underwater image preprocessing schemas (v0.3 R2)."""
from __future__ import annotations

from typing import Literal
import uuid

from pydantic import Field

from app.schemas.common import CamelModel


class PreprocessConfig(CamelModel):
    white_balance: Literal["none", "gray_world", "shades_of_gray"] = "gray_world"
    clahe_enabled: bool = True
    clahe_clip_limit: float = Field(default=2.0, ge=0.5, le=4.0)
    clahe_tile_grid_size: int = Field(default=8, ge=4, le=16)
    contrast_alpha: float = Field(default=1.05, ge=0.8, le=1.4)
    denoise_method: Literal["none", "bilateral", "gaussian"] = "bilateral"
    denoise_strength: int = Field(default=5, ge=1, le=15)


class PreprocessResponse(CamelModel):
    preprocess_id: uuid.UUID
    upload_id: uuid.UUID
    width: int
    height: int
    preview_url: str
    config: PreprocessConfig
    applied_to_classifier: bool = False
    elapsed_ms: float
    warnings: list[str]
