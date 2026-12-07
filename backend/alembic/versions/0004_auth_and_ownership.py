"""Authentication tables (users, auth_sessions), ownership columns, and scoped idempotency.

Revision ID: 0004_auth_and_ownership
Revises: 0003_copernicus_marine
Create Date: 2026-12-07 04:30:00+00:00
"""
from __future__ import annotations

import datetime as dt
import os
import re
import uuid

from alembic import op
from argon2 import PasswordHasher, Type
import sqlalchemy as sa

revision = "0004_auth_and_ownership"
down_revision = "0003_copernicus_marine"
branch_labels = None
depends_on = None

PREAUTH_PLACEHOLDER_EMAIL = "preauth-admin@local.invalid"
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_SQLITE_NAMING_CONVENTION = {
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
}


def _find_survey_idempotency_uq_name(bind: sa.Connection) -> str | None:
    insp = sa.inspect(bind)
    for uq in insp.get_unique_constraints("surveys"):
        if list(uq.get("column_names") or []) == ["idempotency_key"]:
            return uq.get("name")
    return None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("email", sa.Text(), nullable=False),
        sa.Column("full_name", sa.Text(), nullable=False),
        sa.Column("password_hash", sa.Text(), nullable=False),
        sa.Column("role", sa.Text(), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("role IN ('researcher', 'administrator')", name="ck_users_role"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("email", name="uq_users_email"),
    )

    op.create_table(
        "auth_sessions",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("jti", sa.Text(), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("jti", name="uq_auth_sessions_jti"),
    )
    op.create_index("ix_auth_sessions_user_id", "auth_sessions", ["user_id"], unique=False)

    op.add_column("artifacts", sa.Column("owner_id", sa.Uuid(), nullable=True))
    op.add_column("uploads", sa.Column("owner_id", sa.Uuid(), nullable=True))
    op.add_column("surveys", sa.Column("owner_id", sa.Uuid(), nullable=True))

    bind = op.get_bind()
    surveys_count = int(bind.execute(sa.text("SELECT COUNT(*) FROM surveys")).scalar() or 0)
    uploads_count = int(bind.execute(sa.text("SELECT COUNT(*) FROM uploads")).scalar() or 0)
    user_artifacts_count = int(
        bind.execute(
            sa.text(
                "SELECT COUNT(*) FROM artifacts "
                "WHERE kind NOT IN ('noaa_raw', 'copernicus_raw')"
            )
        ).scalar()
        or 0
    )

    env_email = (os.environ.get("INITIAL_ADMIN_EMAIL") or "").strip().lower()
    env_password = os.environ.get("INITIAL_ADMIN_PASSWORD") or ""
    has_valid_env_admin = (
        bool(env_email)
        and "\x00" not in env_email
        and bool(_EMAIL_RE.match(env_email))
        and "\x00" not in env_password
        and 8 <= len(env_password) <= 128
    )

    now = dt.datetime.now(dt.timezone.utc)
    users_table = sa.table(
        "users",
        sa.column("id", sa.Uuid()),
        sa.column("email", sa.Text()),
        sa.column("full_name", sa.Text()),
        sa.column("password_hash", sa.Text()),
        sa.column("role", sa.Text()),
        sa.column("is_active", sa.Boolean()),
        sa.column("created_at", sa.DateTime(timezone=True)),
        sa.column("updated_at", sa.DateTime(timezone=True)),
    )

    admin_id: uuid.UUID | None = None
    if has_valid_env_admin:
        hasher = PasswordHasher(type=Type.ID)
        admin_id = uuid.uuid4()
        bind.execute(
            sa.insert(users_table).values(
                id=admin_id,
                email=env_email,
                full_name="Initial Administrator",
                password_hash=hasher.hash(env_password),
                role="administrator",
                is_active=True,
                created_at=now,
                updated_at=now,
            )
        )
    elif (surveys_count + uploads_count + user_artifacts_count) > 0:
        admin_id = uuid.uuid4()
        bind.execute(
            sa.insert(users_table).values(
                id=admin_id,
                email=PREAUTH_PLACEHOLDER_EMAIL,
                full_name="Pre-Auth Migration Admin",
                password_hash="!locked-preauth-migration",
                role="administrator",
                is_active=False,
                created_at=now,
                updated_at=now,
            )
        )

    if admin_id is not None:
        surveys_tbl = sa.table("surveys", sa.column("owner_id", sa.Uuid()))
        uploads_tbl = sa.table("uploads", sa.column("owner_id", sa.Uuid()))
        artifacts_tbl = sa.table(
            "artifacts",
            sa.column("owner_id", sa.Uuid()),
            sa.column("kind", sa.Text()),
        )
        bind.execute(
            sa.update(surveys_tbl)
            .where(surveys_tbl.c.owner_id.is_(None))
            .values(owner_id=admin_id)
        )
        bind.execute(
            sa.update(uploads_tbl)
            .where(uploads_tbl.c.owner_id.is_(None))
            .values(owner_id=admin_id)
        )
        bind.execute(
            sa.update(artifacts_tbl)
            .where(
                artifacts_tbl.c.owner_id.is_(None),
                artifacts_tbl.c.kind.notin_(("noaa_raw", "copernicus_raw")),
            )
            .values(owner_id=admin_id)
        )

    is_sqlite = bind.dialect.name == "sqlite"
    if is_sqlite:
        with op.batch_alter_table("artifacts", schema=None) as batch_op:
            batch_op.create_foreign_key(
                "fk_artifacts_owner_id",
                "users",
                ["owner_id"],
                ["id"],
                ondelete="RESTRICT",
            )
            batch_op.create_check_constraint(
                "ck_artifacts_owner_required",
                "kind IN ('noaa_raw', 'copernicus_raw') OR owner_id IS NOT NULL",
            )
        op.create_index("ix_artifacts_owner_id", "artifacts", ["owner_id"], unique=False)

        with op.batch_alter_table("uploads", schema=None) as batch_op:
            batch_op.alter_column("owner_id", existing_type=sa.Uuid(), nullable=False)
            batch_op.create_foreign_key(
                "fk_uploads_owner_id",
                "users",
                ["owner_id"],
                ["id"],
                ondelete="RESTRICT",
            )
        op.create_index("ix_uploads_owner_id", "uploads", ["owner_id"], unique=False)

        uq_name = _find_survey_idempotency_uq_name(bind)
        with op.batch_alter_table(
            "surveys",
            schema=None,
            naming_convention=_SQLITE_NAMING_CONVENTION,
        ) as batch_op:
            batch_op.alter_column("owner_id", existing_type=sa.Uuid(), nullable=False)
            batch_op.create_foreign_key(
                "fk_surveys_owner_id",
                "users",
                ["owner_id"],
                ["id"],
                ondelete="RESTRICT",
            )
            batch_op.drop_constraint(uq_name or "uq_surveys_idempotency_key", type_="unique")
            batch_op.create_unique_constraint(
                "uq_surveys_owner_idempotency",
                ["owner_id", "idempotency_key"],
            )
        op.create_index(
            "ix_surveys_owner_created_at_desc",
            "surveys",
            ["owner_id", sa.text("created_at DESC")],
            unique=False,
        )
    else:
        op.create_foreign_key(
            "fk_artifacts_owner_id",
            "artifacts",
            "users",
            ["owner_id"],
            ["id"],
            ondelete="RESTRICT",
        )
        op.create_check_constraint(
            "ck_artifacts_owner_required",
            "artifacts",
            "kind IN ('noaa_raw', 'copernicus_raw') OR owner_id IS NOT NULL",
        )
        op.create_index("ix_artifacts_owner_id", "artifacts", ["owner_id"], unique=False)

        op.alter_column("uploads", "owner_id", existing_type=sa.Uuid(), nullable=False)
        op.create_foreign_key(
            "fk_uploads_owner_id",
            "uploads",
            "users",
            ["owner_id"],
            ["id"],
            ondelete="RESTRICT",
        )
        op.create_index("ix_uploads_owner_id", "uploads", ["owner_id"], unique=False)

        uq_name = _find_survey_idempotency_uq_name(bind)
        if uq_name:
            op.drop_constraint(uq_name, "surveys", type_="unique")
        op.alter_column("surveys", "owner_id", existing_type=sa.Uuid(), nullable=False)
        op.create_foreign_key(
            "fk_surveys_owner_id",
            "surveys",
            "users",
            ["owner_id"],
            ["id"],
            ondelete="RESTRICT",
        )
        op.create_unique_constraint(
            "uq_surveys_owner_idempotency",
            "surveys",
            ["owner_id", "idempotency_key"],
        )
        op.create_index(
            "ix_surveys_owner_created_at_desc",
            "surveys",
            ["owner_id", sa.text("created_at DESC")],
            unique=False,
        )


def downgrade() -> None:
    bind = op.get_bind()
    is_sqlite = bind.dialect.name == "sqlite"

    op.drop_index("ix_surveys_owner_created_at_desc", table_name="surveys")
    if is_sqlite:
        with op.batch_alter_table("surveys", schema=None) as batch_op:
            batch_op.drop_constraint("uq_surveys_owner_idempotency", type_="unique")
            batch_op.create_unique_constraint("surveys_idempotency_key_key", ["idempotency_key"])
            batch_op.drop_constraint("fk_surveys_owner_id", type_="foreignkey")
            batch_op.drop_column("owner_id")
    else:
        op.drop_constraint("uq_surveys_owner_idempotency", "surveys", type_="unique")
        op.create_unique_constraint("surveys_idempotency_key_key", "surveys", ["idempotency_key"])
        op.drop_constraint("fk_surveys_owner_id", "surveys", type_="foreignkey")
        op.drop_column("surveys", "owner_id")

    op.drop_index("ix_uploads_owner_id", table_name="uploads")
    if is_sqlite:
        with op.batch_alter_table("uploads", schema=None) as batch_op:
            batch_op.drop_constraint("fk_uploads_owner_id", type_="foreignkey")
            batch_op.drop_column("owner_id")
    else:
        op.drop_constraint("fk_uploads_owner_id", "uploads", type_="foreignkey")
        op.drop_column("uploads", "owner_id")

    op.drop_index("ix_artifacts_owner_id", table_name="artifacts")
    if is_sqlite:
        with op.batch_alter_table("artifacts", schema=None) as batch_op:
            batch_op.drop_constraint("ck_artifacts_owner_required", type_="check")
            batch_op.drop_constraint("fk_artifacts_owner_id", type_="foreignkey")
            batch_op.drop_column("owner_id")
    else:
        op.drop_constraint("ck_artifacts_owner_required", "artifacts", type_="check")
        op.drop_constraint("fk_artifacts_owner_id", "artifacts", type_="foreignkey")
        op.drop_column("artifacts", "owner_id")

    op.drop_index("ix_auth_sessions_user_id", table_name="auth_sessions")
    op.drop_table("auth_sessions")
    op.drop_table("users")
