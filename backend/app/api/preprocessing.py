"""OpenCV underwater preprocessing endpoint (v0.3 R2)."""
from __future__ import annotations

import datetime as dt
import uuid

from fastapi import APIRouter, Body, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from app.api.deps import get_app_settings
from app.config import Settings
from app.db import get_db
from app.exceptions import AppError
from app.models import Upload
from app.schemas.preprocessing import PreprocessConfig, PreprocessResponse
from app.services.preprocessing import preprocess_upload

router = APIRouter(prefix="/uploads", tags=["preprocessing"])


@router.post("/{upload_id}/preprocess", response_model=PreprocessResponse)
def preprocess_upload_endpoint(
    upload_id: uuid.UUID,
    config: PreprocessConfig = Body(default_factory=PreprocessConfig),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
) -> PreprocessResponse:
    if not settings.enable_preprocessing:
        raise AppError(
            status_code=503,
            code="PREPROCESSING_UNAVAILABLE",
            message="OpenCV underwater preprocessing is currently disabled.",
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

    return preprocess_upload(db, upload=upload, config=config, settings=settings)
