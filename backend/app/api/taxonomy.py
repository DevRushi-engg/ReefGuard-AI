"""Coral genus/morphology taxonomy endpoint (v0.3 R5 / Phase 5)."""
from __future__ import annotations

import datetime as dt
import uuid

from fastapi import APIRouter, Depends, Request
from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from app.api.deps import ensure_owner_or_admin, get_app_settings, get_current_user
from app.config import Settings
from app.db import get_db
from app.exceptions import AppError
from app.models import Upload, User
from app.schemas.taxonomy import TaxonomyRequest, TaxonomyResponse
from app.services.taxonomy import TaxonomyService

router = APIRouter(prefix="/uploads", tags=["taxonomy"])


def get_taxonomy_service(request: Request) -> TaxonomyService:
    svc = getattr(request.app.state, "taxonomy", None)
    if svc is None:
        raise AppError(
            status_code=503,
            code="TAXONOMY_UNAVAILABLE",
            message="Coral taxonomy classification is currently disabled or unavailable.",
        )
    return svc


@router.post("/{upload_id}/classify-taxonomy", response_model=TaxonomyResponse)
async def classify_upload_taxonomy(
    upload_id: uuid.UUID,
    payload: TaxonomyRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    taxonomy: TaxonomyService = Depends(get_taxonomy_service),
    current_user: User = Depends(get_current_user),
) -> TaxonomyResponse:
    if not settings.enable_species_taxonomy:
        raise AppError(
            status_code=503,
            code="TAXONOMY_UNAVAILABLE",
            message="Coral taxonomy classification is currently disabled.",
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
        detail="You do not have permission to classify this upload.",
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

    return await taxonomy.classify_upload_roi(upload=upload, request_payload=payload)
