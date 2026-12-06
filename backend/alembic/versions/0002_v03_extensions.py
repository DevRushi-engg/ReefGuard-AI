"""Additive v0.3 schema extensions: expanded artifact kinds and optional analysis_results columns.

Revision ID: 0002_v03_extensions
Revises: 0001_initial_schema
Create Date: 2026-12-06 12:40:00+00:00
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0002_v03_extensions"
down_revision = "0001_initial_schema"
branch_labels = None
depends_on = None

JSONB_TYPE = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")

V02_ARTIFACTS_KIND_CHECK = (
    "kind IN ('upload_preview', 'survey_crop', 'noaa_raw', 'seg_mask', 'seg_overlay')"
)
V03_ARTIFACTS_KIND_CHECK = (
    "kind IN ('upload_preview', 'survey_crop', 'noaa_raw', 'seg_mask', 'seg_overlay', "
    "'preprocessed_preview', 'sam2_mask', 'sam2_overlay', 'xai_heatmap', 'detection_overlay')"
)
V03_ANALYSIS_COLUMNS = (
    "preprocessing",
    "detection",
    "taxonomy",
    "xai",
    "environmental_models",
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
    _replace_artifacts_kind_check(V03_ARTIFACTS_KIND_CHECK)
    for col_name in V03_ANALYSIS_COLUMNS:
        op.add_column(
            "analysis_results",
            sa.Column(col_name, JSONB_TYPE, nullable=True),
        )


def downgrade() -> None:
    for col_name in reversed(V03_ANALYSIS_COLUMNS):
        op.drop_column("analysis_results", col_name)
    _replace_artifacts_kind_check(V02_ARTIFACTS_KIND_CHECK)
