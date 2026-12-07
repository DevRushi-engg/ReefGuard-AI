"""Coral region detection endpoint (v0.3 R5 / Phase 4)."""
from __future__ import annotations

import datetime as dt
import uuid

from fastapi import APIRouter, Body, Depends, Request
from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from app.api.deps import ensure_owner_or_admin, get_app_settings, get_current_user
from app.config import Settings
from app.db import get_db
from app.exceptions import AppError
from app.models import Upload, User
from app.schemas.detection import DetectionRequest, DetectionResponse
from app.services.coral_detection import CoralDetectorService

router = APIRouter(prefix="/uploads", tags=["detection"])


def get_coral_detector(request: Request) -> CoralDetectorService:
    svc = getattr(request.app.state, "coral_detector", None)
    if svc is None:
        raise AppError(
            status_code=503,
            code="DETECTION_UNAVAILABLE",
            message="Coral region detection is currently disabled or unavailable.",
        )
    return svc


@router.post("/{upload_id}/detect", response_model=DetectionResponse)
async def detect_upload_coral(
    upload_id: uuid.UUID,
    payload: DetectionRequest | None = Body(default=None),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    detector: CoralDetectorService = Depends(get_coral_detector),
    current_user: User = Depends(get_current_user),
) -> DetectionResponse:
    if not settings.enable_coral_detection:
        raise AppError(
            status_code=503,
            code="DETECTION_UNAVAILABLE",
            message="Coral region detection is currently disabled.",
        )

    upload = db.scalar(
        select(Upload)
        .options(joinedload(Upload.artifact))
        .where(Upload.id == upload_id)
    )
    if upload is None:
        raise AppError(
            status_code=404,
            code="UPLOAD_NOT_FOUND",
            message="Referenced uploadId does not exist.",
            field="uploadId",
        )
    ensure_owner_or_admin(
        owner_id=upload.owner_id,
        current_user=current_user,
        detail="You do not have permission to run detection on this upload.",
    )

    now_utc = dt.datetime.now(dt.timezone.utc)
    expires_at = upload.expires_at
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=dt.timezone.utc)
    if expires_at < now_utc:
        raise AppError(
            status_code=422,
            code="UPLOAD_EXPIRED",
            message="Uploaded image has expired; please upload the image again.",
            field="uploadId",
        )

    return await detector.detect_upload(
        db, upload=upload, request_payload=payload, owner_id=upload.owner_id
    )
