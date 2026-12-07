"""Experimental LSTM SST forecast router (v0.3 Phase 2)."""
from __future__ import annotations

import datetime as dt
from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.deps import get_app_settings, get_current_user
from app.config import Settings
from app.db import get_db
from app.schemas.forecast import SstForecastResponse
from app.services.sst_forecast import SstForecastService, generate_region_forecast

router = APIRouter(
    prefix="/regions",
    tags=["forecast"],
    dependencies=[Depends(get_current_user)],
)


@lru_cache(maxsize=8)
def _get_forecast_service(model_dir_str: str, artifact_dir_str: str) -> SstForecastService:
    return SstForecastService(
        model_dir=Path(model_dir_str),
        artifact_dir=Path(artifact_dir_str),
    )


@router.get("/{region_id}/forecast", response_model=SstForecastResponse)
def get_region_sst_forecast(
    region_id: str,
    as_of: dt.date | None = Query(default=None),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
) -> SstForecastResponse:
    """Return experimental 7/14/30-day SST trajectory forecast from cached NOAA history."""
    service = _get_forecast_service(
        str(settings.lstm_model_dir),
        str(settings.lstm_artifact_dir),
    )
    return generate_region_forecast(
        db,
        region_id=region_id,
        as_of=as_of,
        settings=settings,
        service=service,
    )
