"""Research Evaluation Module endpoints for XGBoost bleaching risk + TreeExplainer SHAP."""
from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from fastapi.responses import FileResponse

from app.api.deps import get_current_user
from app.config import Settings, get_settings
from app.exceptions import AppError
from app.schemas.bleaching_risk import (
    BleachingRiskEvaluationResponse,
    BleachingRiskExplainRequest,
    BleachingRiskExplainResponse,
)
from app.services.bleaching_risk import (
    BleachingRiskService,
    get_cached_bleaching_risk_service,
)

router = APIRouter(
    prefix="/research/bleaching-risk",
    tags=["bleaching-risk"],
    dependencies=[Depends(get_current_user)],
)


def _resolve_settings(request: Request) -> Settings:
    app_settings = getattr(request.app.state, "settings", None)
    if isinstance(app_settings, Settings):
        return app_settings
    return get_settings()


def _resolve_service(
    request: Request, settings: Settings = Depends(_resolve_settings)
) -> BleachingRiskService:
    svc = getattr(request.app.state, "bleaching_risk", None)
    if isinstance(svc, BleachingRiskService):
        return svc
    return get_cached_bleaching_risk_service(settings)


def _require_enabled(settings: Settings) -> None:
    if not settings.enable_bleaching_risk_model:
        raise AppError(
            status_code=503,
            code="BLEACHING_RISK_DISABLED",
            message=(
                "XGBoost bleaching research evaluation module is disabled "
                "(enable_bleaching_risk_model=false)."
            ),
        )


@router.get("/evaluation", response_model=BleachingRiskEvaluationResponse)
def get_bleaching_risk_evaluation(
    settings: Settings = Depends(_resolve_settings),
    service: BleachingRiskService = Depends(_resolve_service),
) -> BleachingRiskEvaluationResponse:
    _require_enabled(settings)
    return service.get_evaluation()


@router.post("/explain", response_model=BleachingRiskExplainResponse)
def explain_bleaching_risk(
    payload: BleachingRiskExplainRequest,
    settings: Settings = Depends(_resolve_settings),
    service: BleachingRiskService = Depends(_resolve_service),
) -> BleachingRiskExplainResponse:
    _require_enabled(settings)
    return service.explain(payload)


@router.get("/plots/{plot_name}")
def get_bleaching_risk_plot(
    plot_name: str,
    settings: Settings = Depends(_resolve_settings),
    service: BleachingRiskService = Depends(_resolve_service),
) -> FileResponse:
    _require_enabled(settings)
    path = service.resolve_plot_path(plot_name)
    return FileResponse(
        path=path,
        media_type="image/png",
        headers={"X-Content-Type-Options": "nosniff"},
    )
