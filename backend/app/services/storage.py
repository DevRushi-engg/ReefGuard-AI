"""Artifact storage, path containment, and unreferenced upload cleanup."""
from __future__ import annotations

import datetime as dt
import hashlib
import os
from pathlib import Path
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.exceptions import AppError
from app.models import Artifact, Survey, Upload


def ensure_data_dirs(data_dir: Path) -> None:
    for sub in ("uploads", "crops", "noaa", "seg", "outlook"):
        (data_dir / sub).mkdir(parents=True, exist_ok=True)


def atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, target)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def resolve_artifact_path(data_dir: Path, relative_path: str) -> Path:
    base = data_dir.resolve()
    rel = Path(relative_path)
    if rel.is_absolute() or ".." in rel.parts:
        raise AppError(
            status_code=404,
            code="ARTIFACT_NOT_FOUND",
            message="Requested artifact could not be located.",
        )
    candidate = (base / rel).resolve()
    if not candidate.is_relative_to(base):
        raise AppError(
            status_code=404,
            code="ARTIFACT_NOT_FOUND",
            message="Requested artifact could not be located.",
        )
    return candidate


def create_artifact_record(
    db: Session,
    *,
    data_dir: Path,
    kind: str,
    relative_path: str,
    content_type: str,
    data: bytes,
    artifact_id: uuid.UUID | None = None,
    owner_id: uuid.UUID | None = None,
) -> Artifact:
    target = resolve_artifact_path(data_dir, relative_path)
    atomic_write_bytes(target, data)
    digest = hashlib.sha256(data).hexdigest()
    artifact = Artifact(
        id=artifact_id or uuid.uuid4(),
        owner_id=owner_id,
        kind=kind,
        relative_path=relative_path,
        content_type=content_type,
        sha256=digest,
        bytes=len(data),
        created_at=dt.datetime.now(dt.timezone.utc),
    )
    db.add(artifact)
    return artifact


def cleanup_expired_unreferenced_uploads(db: Session, data_dir: Path) -> int:
    """Remove expired uploads that are NOT referenced by any survey."""
    now = dt.datetime.now(dt.timezone.utc)
    referenced_subq = select(Survey.upload_id)
    expired_uploads = db.scalars(
        select(Upload).where(
            Upload.expires_at < now,
            ~Upload.id.in_(referenced_subq),
        )
    ).all()
    removed = 0
    for upload in expired_uploads:
        artifact = upload.artifact
        db.delete(upload)
        db.flush()
        if artifact is not None:
            try:
                file_path = resolve_artifact_path(data_dir, artifact.relative_path)
                file_path.unlink(missing_ok=True)
            except AppError:
                pass
            db.delete(artifact)
        removed += 1
    if removed:
        db.commit()
    return removed
