"""Pydantic schemas for authentication, session tokens, and admin RBAC."""
from __future__ import annotations

import datetime as dt
from typing import Literal
import uuid

from pydantic import ConfigDict, Field

from app.schemas.common import CamelModel


class UserSummary(CamelModel):
    id: uuid.UUID
    email: str
    full_name: str
    role: Literal["researcher", "administrator"]
    is_active: bool
    created_at: dt.datetime


class RegisterRequest(CamelModel):
    model_config = ConfigDict(**CamelModel.model_config, extra="forbid")

    email: str = Field(min_length=3, max_length=320)
    full_name: str = Field(min_length=1, max_length=200)
    password: str = Field(min_length=8, max_length=128)


class LoginRequest(CamelModel):
    email: str = Field(min_length=3, max_length=320)
    password: str = Field(min_length=1, max_length=128)


class AuthTokenResponse(CamelModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_at: dt.datetime
    user: UserSummary


class LogoutResponse(CamelModel):
    ok: bool = True


class AdminUserListResponse(CamelModel):
    items: list[UserSummary]
    total: int


class AdminRoleUpdateRequest(CamelModel):
    role: Literal["researcher", "administrator"]
