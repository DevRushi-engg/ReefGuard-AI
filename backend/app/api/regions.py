"""Allowlisted reef regions and NOAA station endpoints."""
from __future__ import annotations

import datetime as dt

from fastapi import APIRouter, Depends, Query
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from app.api.deps import get_app_settings, get_current_user
from app.config import Settings
from app.db import get_db
from app.schemas.climate import ClimateResult, RegionListResponse
from app.services.climate import (
    list_regions_with_status,
    read_cached_climate,
    refresh_region_climate,
)

router = APIRouter(
    prefix="/regions",
    tags=["regions"],
    dependencies=[Depends(get_current_user)],
)


@router.get("", response_model=RegionListResponse)
def list_regions(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
) -> RegionListResponse:
    return RegionListResponse(regions=list_regions_with_status(db, settings))


@router.get("/{region_id}/climate", response_model=ClimateResult)
def get_region_climate(
    region_id: str,
    days: int = Query(default=90, ge=1, le=365),
    as_of: dt.date | None = Query(default=None),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
) -> ClimateResult:
    """Strictly cache-read-only endpoint; never triggers outbound NOAA fetches."""
    return read_cached_climate(
        db,
        region_id=region_id,
        days=days,
        as_of=as_of,
        settings=settings,
    )


@router.post("/{region_id}/refresh", response_model=ClimateResult)
async def post_refresh_region(
    region_id: str,
    days: int = Query(default=90, ge=1, le=365),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
) -> ClimateResult:
    """Fetch bounded live NOAA station text and atomically update local snapshot cache."""
    return await run_in_threadpool(
        refresh_region_climate,
        db,
        region_id=region_id,
        settings=settings,
        days=days,
    )
