"""Region and NOAA climate response schemas.

Note: ClimateRow metric fields remain snake_case per SPEC.md §4.1 and docs/05.
"""
from __future__ import annotations

import datetime as dt
from typing import Literal

from pydantic import BaseModel, ConfigDict

from app.schemas.common import CamelModel


class GeoMarker(CamelModel):
    lat: float
    lon: float


class RegionSummary(CamelModel):
    id: str
    name: str
    marker: GeoMarker | None = None
    source_url: str
    latest_observation_date: dt.date | None = None
    fetched_at: dt.datetime | None = None
    status: Literal["live", "cached", "cached_stale", "unavailable"]


class RegionListResponse(CamelModel):
    regions: list[RegionSummary]


class ClimateRow(BaseModel):
    """Explicit snake_case daily NOAA observation row."""

    model_config = ConfigDict(populate_by_name=True, from_attributes=True)

    date: str
    sst_min_c: float | None = None
    sst_max_c: float | None = None
    sst_c: float | None = None
    anomaly_c: float | None = None
    hotspot_c: float | None = None
    dhw_c_weeks: float | None = None
    alert_code: int | None = None


class ClimateResult(CamelModel):
    station_id: str
    station_name: str
    marker: GeoMarker | None = None
    source_url: str
    fetched_at: str | None = None
    observation_date: str | None = None
    status: Literal["live", "cached", "cached_stale", "unavailable"]
    delayed: bool
    latest: ClimateRow | None = None
    latest_alert_label: str | None = None
    rows: list[ClimateRow]
    warnings: list[str]
    raw_sha256: str | None = None
    parser_version: str
