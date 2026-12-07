"""P1 external NOAA 4-month bleaching outlook endpoints (S13 / T25)."""
from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.concurrency import run_in_threadpool

from app.api.deps import get_app_settings, get_current_user
from app.config import Settings
from app.schemas.outlook import OutlookResponse
from app.services.outlook import read_cached_outlook, refresh_outlook

router = APIRouter(
    prefix="/outlook",
    tags=["outlook"],
    dependencies=[Depends(get_current_user)],
)


@router.get("", response_model=OutlookResponse)
def get_outlook(
    settings: Settings = Depends(get_app_settings),
) -> OutlookResponse:
    """Strictly cache-read-only external NOAA 4-month outlook metadata."""
    return read_cached_outlook(settings)


@router.post("/refresh", response_model=OutlookResponse)
async def post_refresh_outlook(
    settings: Settings = Depends(get_app_settings),
) -> OutlookResponse:
    """Fetch bounded metadata from official NOAA CRW 4-month CFSv2 outlook."""
    return await run_in_threadpool(refresh_outlook, settings)
