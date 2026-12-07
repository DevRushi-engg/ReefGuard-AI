"""FastAPI dependency helpers."""
from __future__ import annotations

import uuid

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.config import Settings
from app.db import get_db
from app.exceptions import AppError
from app.models import AuthSession, User
from app.services.auth import AuthRateLimiter, verify_bearer_token
from app.services.bleaching_risk import BleachingRiskService
from app.services.copernicus import CopernicusService
from app.services.coral_detection import CoralDetectorService
from app.services.sam2_segmentation import Sam2Service
from app.services.segmentation import SegmentationService
from app.services.sst_forecast import SstForecastService
from app.services.taxonomy import TaxonomyService
from app.services.vision import VisionClassifier
from app.services.vit_xai import VitXaiService

_bearer_scheme = HTTPBearer(auto_error=False)


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_auth_rate_limiter(request: Request) -> AuthRateLimiter:
    return request.app.state.auth_rate_limiter


def get_current_session_and_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
) -> tuple[User, AuthSession]:
    if (
        credentials is None
        or credentials.scheme.lower() != "bearer"
        or not credentials.credentials
    ):
        raise AppError(
            status_code=401,
            code="UNAUTHORIZED",
            message="Authentication credentials are missing.",
        )
    return verify_bearer_token(db, settings=settings, token=credentials.credentials)


def get_current_user(
    pair: tuple[User, AuthSession] = Depends(get_current_session_and_user),
) -> User:
    return pair[0]


def get_current_session(
    pair: tuple[User, AuthSession] = Depends(get_current_session_and_user),
) -> AuthSession:
    return pair[1]


def require_admin(current_user: User = Depends(get_current_user)) -> User:
    if current_user.role != "administrator":
        raise AppError(
            status_code=403,
            code="FORBIDDEN",
            message="Administrator privileges are required.",
        )
    return current_user


def ensure_owner_or_admin(
    *,
    owner_id: uuid.UUID | None,
    current_user: User,
    detail: str = "You do not have permission to access this resource.",
) -> None:
    if current_user.role == "administrator":
        return
    if owner_id is None or owner_id != current_user.id:
        raise AppError(
            status_code=403,
            code="FORBIDDEN",
            message=detail,
        )


def get_vision_classifier(request: Request) -> VisionClassifier:
    return request.app.state.vision


def get_segmentation_service(request: Request) -> SegmentationService:
    return request.app.state.segmentation


def get_sam2_service(request: Request) -> Sam2Service:
    return request.app.state.sam2


def get_sst_forecast_service(request: Request) -> SstForecastService:
    return request.app.state.sst_forecast


def get_bleaching_risk_service(request: Request) -> BleachingRiskService:
    return request.app.state.bleaching_risk


def get_coral_detector_service(request: Request) -> CoralDetectorService:
    return request.app.state.coral_detector


def get_taxonomy_service(request: Request) -> TaxonomyService:
    return request.app.state.taxonomy


def get_vit_xai_service(request: Request) -> VitXaiService:
    return request.app.state.vit_xai


def get_copernicus_service(request: Request) -> CopernicusService:
    return request.app.state.copernicus
