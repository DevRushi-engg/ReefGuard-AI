"""Administrator-only user management and RBAC role endpoints."""
from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.deps import require_admin
from app.db import get_db
from app.models import User
from app.schemas.auth import AdminRoleUpdateRequest, AdminUserListResponse, UserSummary
from app.services.auth import list_users, update_user_role, user_to_summary

router = APIRouter(
    prefix="/admin",
    tags=["admin"],
    dependencies=[Depends(require_admin)],
)


@router.get("/users", response_model=AdminUserListResponse)
def admin_list_users(
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> AdminUserListResponse:
    users, total = list_users(db, limit=limit, offset=offset)
    return AdminUserListResponse(
        items=[user_to_summary(u) for u in users],
        total=total,
    )


@router.patch("/users/{user_id}/role", response_model=UserSummary)
def admin_update_user_role(
    user_id: uuid.UUID,
    payload: AdminRoleUpdateRequest,
    db: Session = Depends(get_db),
    actor_user: User = Depends(require_admin),
) -> UserSummary:
    updated = update_user_role(
        db,
        target_user_id=user_id,
        new_role=payload.role,
        actor_user=actor_user,
    )
    return user_to_summary(updated)
