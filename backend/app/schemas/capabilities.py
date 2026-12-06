"""Capability & model-readiness schemas for v0.3."""
from __future__ import annotations

from typing import Literal

from app.schemas.common import CamelModel


CapabilityStatus = Literal[
    "ready",
    "experimental",
    "disabled",
    "unavailable",
    "failed",
    "blocked",
]


class CapabilityInfo(CamelModel):
    id: str
    label: str
    category: str
    status: CapabilityStatus
    enabled: bool
    live_integrated: bool
    model_id: str | None = None
    revision: str | None = None
    license: str | None = None
    disclaimer: str
    error_code: str | None = None


class CapabilitiesResponse(CamelModel):
    version: str
    capabilities: dict[str, CapabilityInfo]
