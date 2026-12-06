"""Copernicus Marine Service feasibility & blocked-status service (Phase 6B)."""
from __future__ import annotations

from typing import Any

from app.config import Settings

COPERNICUS_PRODUCT_ID = "GLOBAL_ANALYSISFORECAST_PHY_001_024"
COPERNICUS_DATASET_ID = "cmems_mod_glo_phy-cur_anfc_0.083deg_P1D-m"
COPERNICUS_LICENSE = "Copernicus Marine Service License"
COPERNICUS_RESOLUTION = "1/12 degree (~0.083 deg, ~9 km at equator), 50 depth levels, hourly/daily"
COPERNICUS_DISCLAIMER = (
    "External Copernicus Marine ocean current (uo/vo) and physical analysis data "
    "(GLOBAL_ANALYSISFORECAST_PHY_001_024, 1/12 deg) requires registered Copernicus Marine "
    "Service credentials. No credentials or synthetic current fields are bundled."
)


class CopernicusService:
    """Explicitly gated Copernicus Marine Service wrapper (blocked without credentials)."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    @property
    def status(self) -> str:
        return "ready" if self._settings.enable_copernicus else "blocked"

    @property
    def error_code(self) -> str | None:
        return None if self._settings.enable_copernicus else "CREDENTIALS_REQUIRED"

    def describe_feasibility(self) -> dict[str, Any]:
        return {
            "id": "copernicus_marine",
            "status": self.status,
            "errorCode": self.error_code,
            "enabled": self._settings.enable_copernicus,
            "productId": COPERNICUS_PRODUCT_ID,
            "datasetId": COPERNICUS_DATASET_ID,
            "variables": ["uo", "vo", "thetao", "so"],
            "resolution": COPERNICUS_RESOLUTION,
            "license": COPERNICUS_LICENSE,
            "disclaimer": COPERNICUS_DISCLAIMER,
        }
