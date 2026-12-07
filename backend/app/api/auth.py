"""Authentication endpoints: register, login, logout, and current-user profile."""
from __future__ import annotations

from fastapi import APIRouter, Depends, Request, status
from sqlalchemy.orm import Session

from app.api.deps import (
    get_app_settings,
    get_auth_rate_limiter,
    get_current_session,
    get_current_user,
)
from app.config import Settings
from app.db import get_db
from app.models import AuthSession, User
from app.schemas.auth import (
    AuthTokenResponse,
    LoginRequest,
    LogoutResponse,
    RegisterRequest,
    UserSummary,
)
from app.services.auth import (
    AuthRateLimiter,
    authenticate_user,
    register_researcher,
    revoke_session,
    user_to_summary,
)

router = APIRouter(prefix="/auth", tags=["auth"])


def _extract_client_ip(request: Request) -> str:
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


@router.post(
    "/register",
    response_model=AuthTokenResponse,
    status_code=status.HTTP_201_CREATED,
)
def register(
    payload: RegisterRequest,
    request: Request,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    rate_limiter: AuthRateLimiter = Depends(get_auth_rate_limiter),
) -> AuthTokenResponse:
    rate_limiter.check_and_record(
        client_ip=_extract_client_ip(request),
        email=payload.email,
        max_attempts=settings.auth_rate_limit_max_attempts,
        window_seconds=settings.auth_rate_limit_window_seconds,
    )
    return register_researcher(
        db,
        settings=settings,
        email=payload.email,
        full_name=payload.full_name,
        password=payload.password,
    )


@router.post("/login", response_model=AuthTokenResponse)
def login(
    payload: LoginRequest,
    request: Request,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    rate_limiter: AuthRateLimiter = Depends(get_auth_rate_limiter),
) -> AuthTokenResponse:
    rate_limiter.check_and_record(
        client_ip=_extract_client_ip(request),
        email=payload.email,
        max_attempts=settings.auth_rate_limit_max_attempts,
        window_seconds=settings.auth_rate_limit_window_seconds,
    )
    return authenticate_user(
        db,
        settings=settings,
        email=payload.email,
        password=payload.password,
    )


@router.post("/logout", response_model=LogoutResponse)
def logout(
    db: Session = Depends(get_db),
    session: AuthSession = Depends(get_current_session),
) -> LogoutResponse:
    revoke_session(db, session=session)
    return LogoutResponse(ok=True)


@router.get("/me", response_model=UserSummary)
def get_me(
    current_user: User = Depends(get_current_user),
) -> UserSummary:
    return user_to_summary(current_user)
