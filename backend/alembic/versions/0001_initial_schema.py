"""Initial ReefGuard AI P0 schema and allowlisted regions seed.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-05 00:00:00+00:00
"""
from __future__ import annotations

import datetime as dt

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None

JSONB_TYPE = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")


def upgrade() -> None:
    op.create_table(
        "regions",
        sa.Column("id", sa.Text(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("lat", sa.Numeric(precision=8, scale=5), nullable=True),
        sa.Column("lon", sa.Numeric(precision=9, scale=5), nullable=True),
        sa.Column("source_url", sa.Text(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("lat IS NULL OR (lat >= -90 AND lat <= 90)", name="ck_regions_lat"),
        sa.CheckConstraint("lon IS NULL OR (lon >= -180 AND lon <= 180)", name="ck_regions_lon"),
        sa.PrimaryKeyConstraint("id"),
    )

    op.create_table(
        "artifacts",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("relative_path", sa.Text(), nullable=False),
        sa.Column("content_type", sa.Text(), nullable=False),
        sa.Column("sha256", sa.CHAR(length=64), nullable=False),
        sa.Column("bytes", sa.BigInteger(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "kind IN ('upload_preview', 'survey_crop', 'noaa_raw', 'seg_mask', 'seg_overlay')",
            name="ck_artifacts_kind",
        ),
        sa.CheckConstraint("bytes >= 0", name="ck_artifacts_bytes"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("relative_path"),
    )

    op.create_table(
        "climate_snapshots",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("region_id", sa.Text(), nullable=False),
        sa.Column("raw_sha256", sa.CHAR(length=64), nullable=False),
        sa.Column("fetched_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("raw_artifact_id", sa.Uuid(), nullable=False),
        sa.Column("parser_version", sa.Text(), nullable=False),
        sa.Column("latest_observation_date", sa.Date(), nullable=True),
        sa.ForeignKeyConstraint(["raw_artifact_id"], ["artifacts.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["region_id"], ["regions.id"], ondelete="RESTRICT"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_climate_snapshots_region_fetched",
        "climate_snapshots",
        ["region_id", sa.text("fetched_at DESC")],
        unique=False,
    )

    op.create_table(
        "climate_rows",
        sa.Column("snapshot_id", sa.Uuid(), nullable=False),
        sa.Column("date", sa.Date(), nullable=False),
        sa.Column("sst_min_c", sa.Numeric(precision=8, scale=4), nullable=True),
        sa.Column("sst_max_c", sa.Numeric(precision=8, scale=4), nullable=True),
        sa.Column("sst_c", sa.Numeric(precision=8, scale=4), nullable=True),
        sa.Column("anomaly_c", sa.Numeric(precision=8, scale=4), nullable=True),
        sa.Column("hotspot_c", sa.Numeric(precision=8, scale=4), nullable=True),
        sa.Column("dhw_c_weeks", sa.Numeric(precision=9, scale=4), nullable=True),
        sa.Column("alert_code", sa.SmallInteger(), nullable=True),
        sa.CheckConstraint(
            "alert_code IS NULL OR (alert_code >= 0 AND alert_code <= 7)",
            name="ck_climate_rows_alert_code",
        ),
        sa.ForeignKeyConstraint(["snapshot_id"], ["climate_snapshots.id"], ondelete="RESTRICT"),
        sa.PrimaryKeyConstraint("snapshot_id", "date"),
    )
    op.create_index("ix_climate_rows_date", "climate_rows", ["date"], unique=False)

    op.create_table(
        "uploads",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("artifact_id", sa.Uuid(), nullable=False),
        sa.Column("original_sha256", sa.CHAR(length=64), nullable=False),
        sa.Column("width", sa.Integer(), nullable=False),
        sa.Column("height", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("width >= 64 AND height >= 64", name="ck_uploads_dimensions"),
        sa.ForeignKeyConstraint(["artifact_id"], ["artifacts.id"], ondelete="RESTRICT"),
        sa.PrimaryKeyConstraint("id"),
    )

    op.create_table(
        "model_versions",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("model_id", sa.Text(), nullable=False),
        sa.Column("revision", sa.CHAR(length=40), nullable=False),
        sa.Column("artifact_sha256", sa.Text(), nullable=True),
        sa.Column("runtime_version", sa.Text(), nullable=False),
        sa.Column("label_mapping", JSONB_TYPE, nullable=False),
        sa.Column("license", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("model_id", "revision", "runtime_version", name="uq_model_version_identity"),
    )

    op.create_table(
        "surveys",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("upload_id", sa.Uuid(), nullable=False),
        sa.Column("crop_artifact_id", sa.Uuid(), nullable=False),
        sa.Column("region_id", sa.Text(), nullable=True),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("image_origin", JSONB_TYPE, nullable=False),
        sa.Column("roi", JSONB_TYPE, nullable=False),
        sa.Column("pairing_confirmed", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("notes", sa.Text(), nullable=False),
        sa.Column("idempotency_key", sa.Text(), nullable=False),
        sa.Column("request_hash", sa.CHAR(length=64), nullable=False),
        sa.CheckConstraint(
            "status IN ('complete', 'partial', 'running', 'failed')",
            name="ck_surveys_status",
        ),
        sa.ForeignKeyConstraint(["crop_artifact_id"], ["artifacts.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["region_id"], ["regions.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["upload_id"], ["uploads.id"], ondelete="RESTRICT"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("idempotency_key"),
    )
    op.create_index(
        "ix_surveys_created_at_desc",
        "surveys",
        [sa.text("created_at DESC")],
        unique=False,
    )
    op.create_index(
        "ix_surveys_region_created_at_desc",
        "surveys",
        ["region_id", sa.text("created_at DESC")],
        unique=False,
    )

    op.create_table(
        "analysis_results",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("survey_id", sa.Uuid(), nullable=False),
        sa.Column("model_version_id", sa.Uuid(), nullable=True),
        sa.Column("health", JSONB_TYPE, nullable=True),
        sa.Column("climate_snapshot_id", sa.Uuid(), nullable=True),
        sa.Column("climate_as_of", sa.Date(), nullable=True),
        sa.Column("climate_evidence", JSONB_TYPE, nullable=True),
        sa.Column("segmentation", JSONB_TYPE, nullable=True),
        sa.Column("recommendations", JSONB_TYPE, nullable=False),
        sa.Column("warnings", JSONB_TYPE, nullable=False),
        sa.Column("rule_version", sa.Text(), nullable=False),
        sa.Column("elapsed_ms", sa.Numeric(precision=12, scale=2), nullable=True),
        sa.ForeignKeyConstraint(["climate_snapshot_id"], ["climate_snapshots.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["model_version_id"], ["model_versions.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["survey_id"], ["surveys.id"], ondelete="RESTRICT"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("survey_id"),
    )

    now = dt.datetime.now(dt.timezone.utc)
    regions_table = sa.table(
        "regions",
        sa.column("id", sa.Text()),
        sa.column("name", sa.Text()),
        sa.column("lat", sa.Numeric()),
        sa.column("lon", sa.Numeric()),
        sa.column("source_url", sa.Text()),
        sa.column("updated_at", sa.DateTime(timezone=True)),
    )
    op.bulk_insert(
        regions_table,
        [
            {
                "id": "lakshadweep",
                "name": "Lakshadweep, India",
                "lat": None,
                "lon": None,
                "source_url": "https://www.coralreefwatch.noaa.gov/product/vs/data/lakshadweep.txt",
                "updated_at": now,
            },
            {
                "id": "gulf_of_kutch",
                "name": "Gulf of Kutch, India",
                "lat": None,
                "lon": None,
                "source_url": "https://www.coralreefwatch.noaa.gov/product/vs/data/gulf_of_kutch.txt",
                "updated_at": now,
            },
            {
                "id": "gulf_of_mannar",
                "name": "Gulf of Mannar",
                "lat": None,
                "lon": None,
                "source_url": "https://www.coralreefwatch.noaa.gov/product/vs/data/gulf_of_mannar.txt",
                "updated_at": now,
            },
        ],
    )


def downgrade() -> None:
    op.drop_table("analysis_results")
    op.drop_index("ix_surveys_region_created_at_desc", table_name="surveys")
    op.drop_index("ix_surveys_created_at_desc", table_name="surveys")
    op.drop_table("surveys")
    op.drop_table("model_versions")
    op.drop_table("uploads")
    op.drop_index("ix_climate_rows_date", table_name="climate_rows")
    op.drop_table("climate_rows")
    op.drop_index("ix_climate_snapshots_region_fetched", table_name="climate_snapshots")
    op.drop_table("climate_snapshots")
    op.drop_table("artifacts")
    op.drop_table("regions")
