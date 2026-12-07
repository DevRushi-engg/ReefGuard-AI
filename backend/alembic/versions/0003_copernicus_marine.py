"""Copernicus Marine Service snapshots, daily rows, and copernicus_raw artifact kind.

Revision ID: 0003_copernicus_marine
Revises: 0002_v03_extensions
Create Date: 2026-12-06 20:50:00+00:00
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0003_copernicus_marine"
down_revision = "0002_v03_extensions"
branch_labels = None
depends_on = None

JSONB_TYPE = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")

V03_ARTIFACTS_KIND_CHECK = (
    "kind IN ('upload_preview', 'survey_crop', 'noaa_raw', 'seg_mask', 'seg_overlay', "
    "'preprocessed_preview', 'sam2_mask', 'sam2_overlay', 'xai_heatmap', 'detection_overlay')"
)
M3_ARTIFACTS_KIND_CHECK = (
    "kind IN ('upload_preview', 'survey_crop', 'noaa_raw', 'seg_mask', 'seg_overlay', "
    "'preprocessed_preview', 'sam2_mask', 'sam2_overlay', 'xai_heatmap', 'detection_overlay', "
    "'copernicus_raw')"
)


def _replace_artifacts_kind_check(condition: str) -> None:
    bind = op.get_bind()
    if bind.dialect.name == "sqlite":
        with op.batch_alter_table("artifacts", schema=None) as batch_op:
            batch_op.drop_constraint("ck_artifacts_kind", type_="check")
            batch_op.create_check_constraint("ck_artifacts_kind", condition)
    else:
        op.drop_constraint("ck_artifacts_kind", "artifacts", type_="check")
        op.create_check_constraint("ck_artifacts_kind", "artifacts", condition)


def upgrade() -> None:
    _replace_artifacts_kind_check(M3_ARTIFACTS_KIND_CHECK)

    op.create_table(
        "copernicus_snapshots",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("region_id", sa.Text(), nullable=False),
        sa.Column("product_id", sa.Text(), nullable=False),
        sa.Column("dataset_ids", JSONB_TYPE, nullable=False),
        sa.Column("bbox", JSONB_TYPE, nullable=False),
        sa.Column("depth_m", sa.Numeric(precision=8, scale=4), nullable=False),
        sa.Column("raw_sha256", sa.CHAR(length=64), nullable=False),
        sa.Column("fetched_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("raw_artifact_id", sa.Uuid(), nullable=True),
        sa.Column("parser_version", sa.Text(), nullable=False),
        sa.Column("latest_observation_date", sa.Date(), nullable=True),
        sa.ForeignKeyConstraint(["raw_artifact_id"], ["artifacts.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["region_id"], ["regions.id"], ondelete="RESTRICT"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_copernicus_snapshots_region_fetched",
        "copernicus_snapshots",
        ["region_id", sa.text("fetched_at DESC")],
        unique=False,
    )

    op.create_table(
        "copernicus_rows",
        sa.Column("snapshot_id", sa.Uuid(), nullable=False),
        sa.Column("date", sa.Date(), nullable=False),
        sa.Column("uo_ms", sa.Numeric(precision=9, scale=5), nullable=True),
        sa.Column("vo_ms", sa.Numeric(precision=9, scale=5), nullable=True),
        sa.Column("current_speed_ms", sa.Numeric(precision=9, scale=5), nullable=True),
        sa.Column("current_dir_deg", sa.Numeric(precision=8, scale=3), nullable=True),
        sa.Column("thetao_c", sa.Numeric(precision=8, scale=4), nullable=True),
        sa.Column("so_psu", sa.Numeric(precision=8, scale=4), nullable=True),
        sa.ForeignKeyConstraint(["snapshot_id"], ["copernicus_snapshots.id"], ondelete="RESTRICT"),
        sa.PrimaryKeyConstraint("snapshot_id", "date"),
    )
    op.create_index("ix_copernicus_rows_date", "copernicus_rows", ["date"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_copernicus_rows_date", table_name="copernicus_rows")
    op.drop_table("copernicus_rows")
    op.drop_index("ix_copernicus_snapshots_region_fetched", table_name="copernicus_snapshots")
    op.drop_table("copernicus_snapshots")
    op.execute(sa.text("DELETE FROM artifacts WHERE kind = 'copernicus_raw'"))
    _replace_artifacts_kind_check(V03_ARTIFACTS_KIND_CHECK)
