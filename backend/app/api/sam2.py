"""SAM2.1 promptable segmentation endpoint (v0.3 R2)."""
from __future__ import annotations

import datetime as dt
import uuid

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from app.api.deps import (
    ensure_owner_or_admin,
    get_app_settings,
    get_current_user,
    get_sam2_service,
)
from app.config import Settings
from app.db import get_db
from app.exceptions import AppError
from app.models import Upload, User
from app.schemas.sam2 import Sam2SegmentRequest, Sam2SegmentResponse
from app.services.sam2_segmentation import Sam2Service

router = APIRouter(prefix="/uploads", tags=["sam2"])


@router.post("/{upload_id}/segment-sam2", response_model=Sam2SegmentResponse)
async def segment_upload_sam2(
    upload_id: uuid.UUID,
    payload: Sam2SegmentRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    sam2: Sam2Service = Depends(get_sam2_service),
    current_user: User = Depends(get_current_user),
) -> Sam2SegmentResponse:
    if not settings.enable_sam2_segmentation:
        raise AppError(
            status_code=503,
            code="SAM2_UNAVAILABLE",
            message="SAM2.1 promptable segmentation is currently disabled.",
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
        detail="You do not have permission to segment this upload.",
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

    return await sam2.segment_upload(
        db, upload=upload, request_payload=payload, owner_id=upload.owner_id
    )
