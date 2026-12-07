"""Copernicus Marine Service response schemas (M3)."""
from __future__ import annotations

from typing import Literal

from app.schemas.climate import GeoMarker
from app.schemas.common import CamelModel


class CopernicusBbox(CamelModel):
    min_lon: float
    max_lon: float
    min_lat: float
    max_lat: float


class CopernicusRow(CamelModel):
    date: str
    uo_ms: float | None = None
    vo_ms: float | None = None
    current_speed_ms: float | None = None
    current_dir_deg: float | None = None
    thetao_c: float | None = None
    so_psu: float | None = None


class CopernicusResult(CamelModel):
    region_id: str
    region_name: str
    marker: GeoMarker | None = None
    product_id: str
    dataset_ids: dict[str, str]
    bbox: CopernicusBbox | None = None
    depth_m: float | None = None
    fetched_at: str | None = None
    observation_date: str | None = None
    status: Literal["live", "cached", "cached_stale", "unavailable"]
    current_convention: str
    resolution: str
    license: str
    latest: CopernicusRow | None = None
    rows: list[CopernicusRow]
    warnings: list[str]
    disclaimer: str
    raw_sha256: str | None = None
    raw_artifact_id: str | None = None
    parser_version: str
