"""Copernicus Marine Service regional oceanography endpoints (M3)."""
from __future__ import annotations

import datetime as dt

from fastapi import APIRouter, Depends, Query
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from app.api.deps import get_copernicus_service, get_current_user
from app.db import get_db
from app.schemas.copernicus import CopernicusResult
from app.services.copernicus import CopernicusService

router = APIRouter(
    prefix="/regions",
    tags=["copernicus"],
    dependencies=[Depends(get_current_user)],
)


@router.get("/{region_id}/copernicus", response_model=CopernicusResult)
def get_region_copernicus(
    region_id: str,
    days: int = Query(default=30, ge=1, le=90),
    as_of: dt.date | None = Query(default=None),
    db: Session = Depends(get_db),
    copernicus: CopernicusService = Depends(get_copernicus_service),
) -> CopernicusResult:
    """Strictly cache-read-only endpoint; never triggers outbound Copernicus fetches."""
    return copernicus.read_cached_region(
        db,
        region_id=region_id,
        days=days,
        as_of=as_of,
    )


@router.post("/{region_id}/copernicus/refresh", response_model=CopernicusResult)
async def post_refresh_region_copernicus(
    region_id: str,
    days: int = Query(default=30, ge=1, le=90),
    db: Session = Depends(get_db),
    copernicus: CopernicusService = Depends(get_copernicus_service),
) -> CopernicusResult:
    """Fetch bounded live Copernicus Marine NetCDF subsets and atomically update cache."""
    return await run_in_threadpool(
        copernicus.refresh_region,
        db,
        region_id=region_id,
        days=days,
    )
