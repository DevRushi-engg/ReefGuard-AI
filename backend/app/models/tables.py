"""SQLAlchemy 2 table definitions matching SPEC.md §4.3."""
from __future__ import annotations

import datetime as dt
import uuid
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    CHAR,
    CheckConstraint,
    Date,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    JSON,
    Numeric,
    SmallInteger,
    Text,
    UniqueConstraint,
    Uuid,
    desc,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base

JSONB_COMPAT = JSONB().with_variant(JSON(), "sqlite")


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


class User(Base):
    __tablename__ = "users"
    __table_args__ = (
        CheckConstraint(
            "role IN ('researcher', 'administrator')",
            name="ck_users_role",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    email: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    full_name: Mapped[str] = mapped_column(Text, nullable=False)
    password_hash: Mapped[str] = mapped_column(Text, nullable=False)
    role: Mapped[str] = mapped_column(Text, nullable=False, default="researcher")
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class AuthSession(Base):
    __tablename__ = "auth_sessions"
    __table_args__ = (
        Index("ix_auth_sessions_user_id", "user_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    jti: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    expires_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    revoked_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    user: Mapped[User] = relationship()


class Region(Base):
    __tablename__ = "regions"
    __table_args__ = (
        CheckConstraint("lat IS NULL OR (lat >= -90 AND lat <= 90)", name="ck_regions_lat"),
        CheckConstraint("lon IS NULL OR (lon >= -180 AND lon <= 180)", name="ck_regions_lon"),
    )

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    lat: Mapped[float | None] = mapped_column(Numeric(8, 5), nullable=True)
    lon: Mapped[float | None] = mapped_column(Numeric(9, 5), nullable=True)
    source_url: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class Artifact(Base):
    __tablename__ = "artifacts"
    __table_args__ = (
        CheckConstraint(
            "kind IN ('upload_preview', 'survey_crop', 'noaa_raw', 'seg_mask', 'seg_overlay', "
            "'preprocessed_preview', 'sam2_mask', 'sam2_overlay', 'xai_heatmap', 'detection_overlay', "
            "'copernicus_raw')",
            name="ck_artifacts_kind",
        ),
        CheckConstraint("bytes >= 0", name="ck_artifacts_bytes"),
        CheckConstraint(
            "kind IN ('noaa_raw', 'copernicus_raw') OR owner_id IS NOT NULL",
            name="ck_artifacts_owner_required",
        ),
        Index("ix_artifacts_owner_id", "owner_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    owner_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="RESTRICT"), nullable=True
    )
    kind: Mapped[str] = mapped_column(Text, nullable=False)
    relative_path: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    content_type: Mapped[str] = mapped_column(Text, nullable=False)
    sha256: Mapped[str] = mapped_column(CHAR(64), nullable=False)
    bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    owner: Mapped[User | None] = relationship()


class ClimateSnapshot(Base):
    __tablename__ = "climate_snapshots"
    __table_args__ = (
        Index("ix_climate_snapshots_region_fetched", "region_id", desc("fetched_at")),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    region_id: Mapped[str] = mapped_column(
        Text, ForeignKey("regions.id", ondelete="RESTRICT"), nullable=False
    )
    raw_sha256: Mapped[str] = mapped_column(CHAR(64), nullable=False)
    fetched_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    raw_artifact_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("artifacts.id", ondelete="RESTRICT"), nullable=False
    )
    parser_version: Mapped[str] = mapped_column(Text, nullable=False)
    latest_observation_date: Mapped[dt.date | None] = mapped_column(Date, nullable=True)

    region: Mapped[Region] = relationship()
    raw_artifact: Mapped[Artifact] = relationship()
    rows: Mapped[list[ClimateRowRecord]] = relationship(
        back_populates="snapshot",
        order_by="ClimateRowRecord.date",
        cascade="all, delete-orphan",
    )


class ClimateRowRecord(Base):
    __tablename__ = "climate_rows"
    __table_args__ = (
        CheckConstraint(
            "alert_code IS NULL OR (alert_code >= 0 AND alert_code <= 7)",
            name="ck_climate_rows_alert_code",
        ),
        Index("ix_climate_rows_date", "date"),
    )

    snapshot_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("climate_snapshots.id", ondelete="RESTRICT"),
        primary_key=True,
    )
    date: Mapped[dt.date] = mapped_column(Date, primary_key=True)
    sst_min_c: Mapped[float | None] = mapped_column(Numeric(8, 4), nullable=True)
    sst_max_c: Mapped[float | None] = mapped_column(Numeric(8, 4), nullable=True)
    sst_c: Mapped[float | None] = mapped_column(Numeric(8, 4), nullable=True)
    anomaly_c: Mapped[float | None] = mapped_column(Numeric(8, 4), nullable=True)
    hotspot_c: Mapped[float | None] = mapped_column(Numeric(8, 4), nullable=True)
    dhw_c_weeks: Mapped[float | None] = mapped_column(Numeric(9, 4), nullable=True)
    alert_code: Mapped[int | None] = mapped_column(SmallInteger, nullable=True)

    snapshot: Mapped[ClimateSnapshot] = relationship(back_populates="rows")


class Upload(Base):
    __tablename__ = "uploads"
    __table_args__ = (
        CheckConstraint("width >= 64 AND height >= 64", name="ck_uploads_dimensions"),
        Index("ix_uploads_owner_id", "owner_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    owner_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="RESTRICT"), nullable=False
    )
    artifact_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("artifacts.id", ondelete="RESTRICT"), nullable=False
    )
    original_sha256: Mapped[str] = mapped_column(CHAR(64), nullable=False)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    expires_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    owner: Mapped[User] = relationship()
    artifact: Mapped[Artifact] = relationship()


class ModelVersion(Base):
    __tablename__ = "model_versions"
    __table_args__ = (
        UniqueConstraint("model_id", "revision", "runtime_version", name="uq_model_version_identity"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    model_id: Mapped[str] = mapped_column(Text, nullable=False)
    revision: Mapped[str] = mapped_column(CHAR(40), nullable=False)
    artifact_sha256: Mapped[str | None] = mapped_column(Text, nullable=True)
    runtime_version: Mapped[str] = mapped_column(Text, nullable=False)
    label_mapping: Mapped[dict[str, Any]] = mapped_column(JSONB_COMPAT, nullable=False)
    license: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class Survey(Base):
    __tablename__ = "surveys"
    __table_args__ = (
        CheckConstraint(
            "status IN ('complete', 'partial', 'running', 'failed')",
            name="ck_surveys_status",
        ),
        UniqueConstraint("owner_id", "idempotency_key", name="uq_surveys_owner_idempotency"),
        Index("ix_surveys_created_at_desc", desc("created_at")),
        Index("ix_surveys_region_created_at_desc", "region_id", desc("created_at")),
        Index("ix_surveys_owner_created_at_desc", "owner_id", desc("created_at")),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    owner_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="RESTRICT"), nullable=False
    )
    upload_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("uploads.id", ondelete="RESTRICT"), nullable=False
    )
    crop_artifact_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("artifacts.id", ondelete="RESTRICT"), nullable=False
    )
    region_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey("regions.id", ondelete="RESTRICT"), nullable=True
    )
    status: Mapped[str] = mapped_column(Text, nullable=False)
    image_origin: Mapped[dict[str, Any]] = mapped_column(JSONB_COMPAT, nullable=False)
    roi: Mapped[dict[str, Any]] = mapped_column(JSONB_COMPAT, nullable=False)
    pairing_confirmed: Mapped[bool] = mapped_column(Boolean, nullable=False)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    notes: Mapped[str] = mapped_column(Text, nullable=False, default="")
    idempotency_key: Mapped[str] = mapped_column(Text, nullable=False)
    request_hash: Mapped[str] = mapped_column(CHAR(64), nullable=False)

    owner: Mapped[User] = relationship()
    upload: Mapped[Upload] = relationship()
    crop_artifact: Mapped[Artifact] = relationship()
    region: Mapped[Region | None] = relationship()
    analysis_result: Mapped[AnalysisResult | None] = relationship(
        back_populates="survey", uselist=False
    )


class AnalysisResult(Base):
    __tablename__ = "analysis_results"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    survey_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("surveys.id", ondelete="RESTRICT"),
        nullable=False,
        unique=True,
    )
    model_version_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("model_versions.id", ondelete="RESTRICT"), nullable=True
    )
    health: Mapped[dict[str, Any] | None] = mapped_column(JSONB_COMPAT, nullable=True)
    climate_snapshot_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("climate_snapshots.id", ondelete="RESTRICT"),
        nullable=True,
    )
    climate_as_of: Mapped[dt.date | None] = mapped_column(Date, nullable=True)
    climate_evidence: Mapped[dict[str, Any] | None] = mapped_column(JSONB_COMPAT, nullable=True)
    segmentation: Mapped[dict[str, Any] | None] = mapped_column(JSONB_COMPAT, nullable=True)
    preprocessing: Mapped[dict[str, Any] | None] = mapped_column(JSONB_COMPAT, nullable=True)
    detection: Mapped[dict[str, Any] | None] = mapped_column(JSONB_COMPAT, nullable=True)
    taxonomy: Mapped[dict[str, Any] | None] = mapped_column(JSONB_COMPAT, nullable=True)
    xai: Mapped[dict[str, Any] | None] = mapped_column(JSONB_COMPAT, nullable=True)
    environmental_models: Mapped[dict[str, Any] | None] = mapped_column(
        JSONB_COMPAT, nullable=True
    )
    recommendations: Mapped[list[dict[str, Any]]] = mapped_column(JSONB_COMPAT, nullable=False)
    warnings: Mapped[list[str]] = mapped_column(JSONB_COMPAT, nullable=False)
    rule_version: Mapped[str] = mapped_column(Text, nullable=False)
    elapsed_ms: Mapped[float | None] = mapped_column(Numeric(12, 2), nullable=True)

    survey: Mapped[Survey] = relationship(back_populates="analysis_result")
    model_version: Mapped[ModelVersion | None] = relationship()
    climate_snapshot: Mapped[ClimateSnapshot | None] = relationship()


class CopernicusSnapshot(Base):
    __tablename__ = "copernicus_snapshots"
    __table_args__ = (
        Index("ix_copernicus_snapshots_region_fetched", "region_id", desc("fetched_at")),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    region_id: Mapped[str] = mapped_column(
        Text, ForeignKey("regions.id", ondelete="RESTRICT"), nullable=False
    )
    product_id: Mapped[str] = mapped_column(Text, nullable=False)
    dataset_ids: Mapped[dict[str, Any]] = mapped_column(JSONB_COMPAT, nullable=False)
    bbox: Mapped[dict[str, Any]] = mapped_column(JSONB_COMPAT, nullable=False)
    depth_m: Mapped[float] = mapped_column(Numeric(8, 4), nullable=False)
    raw_sha256: Mapped[str] = mapped_column(CHAR(64), nullable=False)
    fetched_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    raw_artifact_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("artifacts.id", ondelete="RESTRICT"), nullable=True
    )
    parser_version: Mapped[str] = mapped_column(Text, nullable=False)
    latest_observation_date: Mapped[dt.date | None] = mapped_column(Date, nullable=True)

    region: Mapped[Region] = relationship()
    raw_artifact: Mapped[Artifact | None] = relationship()
    rows: Mapped[list[CopernicusRowRecord]] = relationship(
        back_populates="snapshot",
        order_by="CopernicusRowRecord.date",
        cascade="all, delete-orphan",
    )


class CopernicusRowRecord(Base):
    __tablename__ = "copernicus_rows"
    __table_args__ = (
        Index("ix_copernicus_rows_date", "date"),
    )

    snapshot_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("copernicus_snapshots.id", ondelete="RESTRICT"),
        primary_key=True,
    )
    date: Mapped[dt.date] = mapped_column(Date, primary_key=True)
    uo_ms: Mapped[float | None] = mapped_column(Numeric(9, 5), nullable=True)
    vo_ms: Mapped[float | None] = mapped_column(Numeric(9, 5), nullable=True)
    current_speed_ms: Mapped[float | None] = mapped_column(Numeric(9, 5), nullable=True)
    current_dir_deg: Mapped[float | None] = mapped_column(Numeric(8, 3), nullable=True)
    thetao_c: Mapped[float | None] = mapped_column(Numeric(8, 4), nullable=True)
    so_psu: Mapped[float | None] = mapped_column(Numeric(8, 4), nullable=True)

    snapshot: Mapped[CopernicusSnapshot] = relationship(back_populates="rows")
