"""Health endpoint schemas."""
from __future__ import annotations

import datetime as dt
from typing import Literal

from app.schemas.capabilities import CapabilityInfo
from app.schemas.common import CamelModel


class DbHealth(CamelModel):
    status: Literal["ok", "unavailable"]
    latency_ms: float | None = None


class ModelHealth(CamelModel):
    status: Literal["ready", "loading", "unavailable", "failed"]
    model_id: str
    revision: str
    device: str
    runtime_version: str | None = None
    error_code: str | None = None


class SegmentationHealth(CamelModel):
    status: Literal["ready", "loading", "unavailable", "failed", "disabled"]
    model_id: str
    revision: str
    device: str
    max_dim: int
    allowlist_version: str
    runtime_version: str | None = None
    error_code: str | None = None


class NoaaCacheHealth(CamelModel):
    regions_cached: int
    oldest_fetched_at: dt.datetime | None = None
    newest_fetched_at: dt.datetime | None = None


class HealthResponse(CamelModel):
    status: Literal["ok", "degraded"]
    db: DbHealth
    model: ModelHealth
    segmentation: SegmentationHealth | None = None
    noaa_cache: NoaaCacheHealth
    version: str
    capabilities: dict[str, CapabilityInfo] | None = None
