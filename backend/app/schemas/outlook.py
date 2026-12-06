"""P1 external NOAA 4-month bleaching outlook schemas (S13 / T25)."""
from __future__ import annotations

from typing import Literal

from app.schemas.common import CamelModel


class OutlookResponse(CamelModel):
    status: Literal["live", "cached", "unavailable"]
    source_url: str
    product_page_url: str
    product_name: str
    resolution: str
    issued_at: str | None = None
    valid_period: str | None = None
    fetched_at: str | None = None
    raw_sha256: str | None = None
    disclaimer: str
    warnings: list[str]
