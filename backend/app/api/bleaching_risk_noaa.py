"""Operational NOAA CRW v3.1 XGBoost + TreeExplainer SHAP endpoints."""
from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from app.api.deps import get_current_user
from app.config import Settings, get_settings
from app.exceptions import AppError
from app.schemas.bleaching_risk_noaa import (
    NoaaBleachingAssessRequest,
    NoaaBleachingAssessResponse,
    NoaaBleachingModelInfoResponse,
)
from app.services.bleaching_risk_operational import (
    OperationalBleachingRiskService,
    get_cached_operational_bleaching_risk_service,
)

router = APIRouter(
    prefix="/bleaching-risk/noaa",
    tags=["bleaching-risk-noaa"],
    dependencies=[Depends(get_current_user)],
)


def _resolve_settings(request: Request) -> Settings:
    app_settings = getattr(request.app.state, "settings", None)
    if isinstance(app_settings, Settings):
        return app_settings
    return get_settings()


def _resolve_service(
    request: Request, settings: Settings = Depends(_resolve_settings)
) -> OperationalBleachingRiskService:
    svc = getattr(request.app.state, "bleaching_risk_noaa", None)
    if isinstance(svc, OperationalBleachingRiskService):
        return svc
    return get_cached_operational_bleaching_risk_service(settings)


def _require_enabled(settings: Settings) -> None:
    if not settings.enable_noaa_bleaching_risk:
        raise AppError(
            status_code=503,
            code="BLEACHING_RISK_NOAA_DISABLED",
            message=(
                "Operational NOAA CRW v3.1 bleaching risk module is disabled "
                "(enable_noaa_bleaching_risk=false)."
            ),
        )


@router.get("/model-info", response_model=NoaaBleachingModelInfoResponse)
def get_noaa_bleaching_model_info(
    settings: Settings = Depends(_resolve_settings),
    service: OperationalBleachingRiskService = Depends(_resolve_service),
) -> NoaaBleachingModelInfoResponse:
    _require_enabled(settings)
    return service.get_model_info()


@router.post("/assess", response_model=NoaaBleachingAssessResponse)
def assess_noaa_bleaching_risk(
    payload: NoaaBleachingAssessRequest,
    settings: Settings = Depends(_resolve_settings),
    service: OperationalBleachingRiskService = Depends(_resolve_service),
) -> NoaaBleachingAssessResponse:
    _require_enabled(settings)
    return service.assess(payload)
