"""Image upload and P1 SegFormer semantic segmentation endpoints."""
from __future__ import annotations

import datetime as dt
import uuid

from fastapi import APIRouter, Depends, File, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from app.api.deps import get_app_settings, get_segmentation_service
from app.config import Settings
from app.db import get_db
from app.exceptions import AppError
from app.models import Upload
from app.schemas.segmentation import SegmentationResponse
from app.schemas.uploads import UploadResponse
from app.services.image_validation import save_validated_upload, stream_upload_bytes
from app.services.segmentation import SegmentationService

router = APIRouter(prefix="/uploads", tags=["uploads"])


@router.post("", response_model=UploadResponse, status_code=status.HTTP_201_CREATED)
async def create_upload(
    image: UploadFile = File(...),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
) -> UploadResponse:
    raw_bytes = await stream_upload_bytes(image, settings.max_upload_bytes)
    upload = save_validated_upload(raw_bytes, db=db, settings=settings)
    return UploadResponse(
        upload_id=upload.id,
        width=upload.width,
        height=upload.height,
        content_type="image/png",
        original_sha256=upload.original_sha256,
        preview_url=f"/api/v1/artifacts/{upload.artifact_id}",
        expires_at=upload.expires_at,
    )


@router.post("/{upload_id}/segment", response_model=SegmentationResponse)
async def segment_upload(
    upload_id: uuid.UUID,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    segmentation: SegmentationService = Depends(get_segmentation_service),
) -> SegmentationResponse:
    if not settings.enable_segmentation:
        raise AppError(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            code="SEGMENTATION_UNAVAILABLE",
            message="Automatic coral segmentation (P1) is disabled.",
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

    return await segmentation.segment_upload(db, upload=upload)
