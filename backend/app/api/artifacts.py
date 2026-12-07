"""Safe UUID-indexed artifact download endpoint."""
from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.api.deps import get_app_settings, get_current_user
from app.config import Settings
from app.db import get_db
from app.exceptions import AppError
from app.models import Artifact, User
from app.services.storage import resolve_artifact_path

router = APIRouter(prefix="/artifacts", tags=["artifacts"])


@router.get("/{artifact_id}")
def get_artifact(
    artifact_id: uuid.UUID,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    current_user: User = Depends(get_current_user),
) -> FileResponse:
    artifact = db.get(Artifact, artifact_id)
    if artifact is None:
        raise AppError(
            status_code=404,
            code="ARTIFACT_NOT_FOUND",
            message="Requested artifact was not found.",
        )
    if artifact.kind not in ("noaa_raw", "copernicus_raw"):
        from app.api.deps import ensure_owner_or_admin

        ensure_owner_or_admin(
            owner_id=artifact.owner_id,
            current_user=current_user,
            detail="You do not have permission to access this artifact.",
        )
    file_path = resolve_artifact_path(settings.data_dir, artifact.relative_path)
    if not file_path.is_file():
        raise AppError(
            status_code=404,
            code="ARTIFACT_NOT_FOUND",
            message="Artifact file is missing from storage.",
        )
    return FileResponse(
        path=file_path,
        media_type=artifact.content_type,
        headers={
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "private, max-age=3600",
        },
    )
