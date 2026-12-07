"""Authentication, Argon2id password hashing, PyJWT session management, and RBAC."""
from __future__ import annotations

from collections import OrderedDict, deque
import datetime as dt
import re
import threading
import uuid

from argon2 import PasswordHasher, Type
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
import jwt
from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.config import Settings
from app.exceptions import AppError
from app.models import Artifact, AuthSession, Survey, Upload, User
from app.schemas.auth import AuthTokenResponse, UserSummary

PREAUTH_PLACEHOLDER_EMAIL = "preauth-admin@local.invalid"
MIN_JWT_SECRET_LEN = 32
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

_PASSWORD_HASHER = PasswordHasher(type=Type.ID)
# Dummy hash computed once at import time so unknown-email logins still pay Argon2id cost.
_DUMMY_ARGON2_HASH = _PASSWORD_HASHER.hash("reefguard-dummy-timing-guard-value")


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _as_utc(value: dt.datetime) -> dt.datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=dt.timezone.utc)
    return value.astimezone(dt.timezone.utc)


def normalize_and_validate_email(email: str) -> str:
    if "\x00" in email:
        raise AppError(
            status_code=422,
            code="INVALID_EMAIL",
            message="Email must not contain NUL bytes.",
            field="email",
        )
    cleaned = email.strip().lower()
    if not cleaned or len(cleaned) > 320 or not _EMAIL_RE.match(cleaned):
        raise AppError(
            status_code=422,
            code="INVALID_EMAIL",
            message="Enter a valid email address.",
            field="email",
        )
    return cleaned


def validate_full_name(full_name: str) -> str:
    if "\x00" in full_name:
        raise AppError(
            status_code=422,
            code="INVALID_FULL_NAME",
            message="Full name must not contain NUL bytes.",
            field="fullName",
        )
    cleaned = full_name.strip()
    if not cleaned or len(cleaned) > 200:
        raise AppError(
            status_code=422,
            code="INVALID_FULL_NAME",
            message="Full name must be between 1 and 200 characters.",
            field="fullName",
        )
    return cleaned


def validate_password(password: str) -> str:
    if "\x00" in password:
        raise AppError(
            status_code=422,
            code="INVALID_PASSWORD",
            message="Password must not contain NUL bytes.",
            field="password",
        )
    if len(password) < 8 or len(password) > 128:
        raise AppError(
            status_code=422,
            code="INVALID_PASSWORD",
            message="Password must be between 8 and 128 characters.",
            field="password",
        )
    return password


def hash_password(password: str) -> str:
    validate_password(password)
    return _PASSWORD_HASHER.hash(password)


def verify_password(password_hash: str, password: str) -> bool:
    if not password_hash or "\x00" in password or not password:
        return False
    try:
        return bool(_PASSWORD_HASHER.verify(password_hash, password))
    except (VerifyMismatchError, InvalidHashError, VerificationError):
        return False


def require_jwt_secret(settings: Settings) -> str:
    raw = settings.jwt_secret.get_secret_value() if settings.jwt_secret is not None else ""
    secret = raw.strip()
    if len(secret) < MIN_JWT_SECRET_LEN:
        raise AppError(
            status_code=503,
            code="AUTH_MISCONFIGURED",
            message=(
                "Authentication is unavailable because JWT_SECRET is missing or shorter "
                f"than {MIN_JWT_SECRET_LEN} characters."
            ),
        )
    return secret


class AuthRateLimiter:
    """Thread-safe bounded sliding-window rate limiter for auth endpoints."""

    def __init__(self, *, max_buckets: int = 10_000) -> None:
        self._lock = threading.Lock()
        self._max_buckets = max_buckets
        self._buckets: OrderedDict[str, deque[float]] = OrderedDict()

    def _prune_and_check(
        self,
        key: str,
        *,
        now_ts: float,
        window_seconds: int,
        max_attempts: int,
    ) -> bool:
        bucket = self._buckets.get(key)
        cutoff = now_ts - float(window_seconds)
        if bucket is None:
            bucket = deque()
            self._buckets[key] = bucket
        else:
            self._buckets.move_to_end(key)
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
        if len(bucket) >= max_attempts:
            return False
        bucket.append(now_ts)
        while len(self._buckets) > self._max_buckets:
            self._buckets.popitem(last=False)
        return True

    def check_and_record(
        self,
        *,
        client_ip: str,
        email: str,
        max_attempts: int,
        window_seconds: int,
        now_ts: float | None = None,
    ) -> None:
        import time

        ts = time.monotonic() if now_ts is None else now_ts
        norm_ip = (client_ip or "unknown").strip().lower()
        norm_email = email.strip().lower()
        ip_email_key = f"ip_email:{norm_ip}:{norm_email}"
        ip_key = f"ip:{norm_ip}"

        with self._lock:
            allowed_pair = self._prune_and_check(
                ip_email_key,
                now_ts=ts,
                window_seconds=window_seconds,
                max_attempts=max_attempts,
            )
            allowed_ip = self._prune_and_check(
                ip_key,
                now_ts=ts,
                window_seconds=window_seconds,
                max_attempts=max_attempts * 3,
            )
            if not allowed_pair or not allowed_ip:
                raise AppError(
                    status_code=429,
                    code="RATE_LIMITED",
                    message=(
                        "Too many authentication attempts. Wait before trying again."
                    ),
                )

    def clear(self) -> None:
        with self._lock:
            self._buckets.clear()


def user_to_summary(user: User) -> UserSummary:
    return UserSummary(
        id=user.id,
        email=user.email,
        full_name=user.full_name,
        role=user.role,  # type: ignore[arg-type]
        is_active=user.is_active,
        created_at=_as_utc(user.created_at),
    )


def _issue_session_and_token(
    db: Session,
    *,
    settings: Settings,
    user: User,
) -> AuthTokenResponse:
    secret = require_jwt_secret(settings)
    now = utcnow()
    expires_at = now + dt.timedelta(minutes=settings.jwt_expiry_minutes)
    jti = str(uuid.uuid4())

    session = AuthSession(
        id=uuid.uuid4(),
        user_id=user.id,
        jti=jti,
        expires_at=expires_at,
        revoked_at=None,
        created_at=now,
    )
    db.add(session)
    db.commit()
    db.refresh(user)

    payload = {
        "sub": str(user.id),
        "role": user.role,
        "jti": jti,
        "iat": int(now.timestamp()),
        "exp": int(expires_at.timestamp()),
    }
    token = jwt.encode(payload, secret, algorithm="HS256")
    return AuthTokenResponse(
        access_token=token,
        token_type="bearer",
        expires_at=expires_at,
        user=user_to_summary(user),
    )


def register_researcher(
    db: Session,
    *,
    settings: Settings,
    email: str,
    full_name: str,
    password: str,
) -> AuthTokenResponse:
    require_jwt_secret(settings)
    norm_email = normalize_and_validate_email(email)
    clean_name = validate_full_name(full_name)
    pw_hash = hash_password(password)

    existing = db.scalar(select(User).where(User.email == norm_email))
    if existing is not None:
        raise AppError(
            status_code=409,
            code="EMAIL_ALREADY_REGISTERED",
            message="An account with this email already exists.",
            field="email",
        )

    now = utcnow()
    user = User(
        id=uuid.uuid4(),
        email=norm_email,
        full_name=clean_name,
        password_hash=pw_hash,
        role="researcher",
        is_active=True,
        created_at=now,
        updated_at=now,
    )
    db.add(user)
    try:
        db.flush()
    except IntegrityError as exc:
        db.rollback()
        raise AppError(
            status_code=409,
            code="EMAIL_ALREADY_REGISTERED",
            message="An account with this email already exists.",
            field="email",
        ) from exc

    return _issue_session_and_token(db, settings=settings, user=user)


def authenticate_user(
    db: Session,
    *,
    settings: Settings,
    email: str,
    password: str,
) -> AuthTokenResponse:
    require_jwt_secret(settings)
    if "\x00" in email or "\x00" in password:
        raise AppError(
            status_code=401,
            code="INVALID_CREDENTIALS",
            message="Invalid email or password.",
        )

    norm_email = email.strip().lower()
    user = db.scalar(select(User).where(User.email == norm_email)) if norm_email else None
    if user is None:
        verify_password(_DUMMY_ARGON2_HASH, password or "x")
        raise AppError(
            status_code=401,
            code="INVALID_CREDENTIALS",
            message="Invalid email or password.",
        )

    if not verify_password(user.password_hash, password):
        raise AppError(
            status_code=401,
            code="INVALID_CREDENTIALS",
            message="Invalid email or password.",
        )

    if not user.is_active:
        raise AppError(
            status_code=403,
            code="ACCOUNT_DISABLED",
            message="This user account is inactive.",
        )

    return _issue_session_and_token(db, settings=settings, user=user)


def verify_bearer_token(
    db: Session,
    *,
    settings: Settings,
    token: str,
) -> tuple[User, AuthSession]:
    secret = require_jwt_secret(settings)
    if not token or "\x00" in token:
        raise AppError(
            status_code=401,
            code="UNAUTHORIZED",
            message="Authentication credentials are missing or invalid.",
        )
    try:
        payload = jwt.decode(
            token,
            secret,
            algorithms=["HS256"],
            options={"require": ["sub", "role", "jti", "iat", "exp"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise AppError(
            status_code=401,
            code="TOKEN_EXPIRED",
            message="Authentication token has expired.",
        ) from exc
    except jwt.InvalidTokenError as exc:
        raise AppError(
            status_code=401,
            code="UNAUTHORIZED",
            message="Invalid authentication token.",
        ) from exc

    try:
        user_id = uuid.UUID(str(payload["sub"]))
    except (ValueError, TypeError) as exc:
        raise AppError(
            status_code=401,
            code="UNAUTHORIZED",
            message="Invalid authentication token subject.",
        ) from exc

    jti = str(payload.get("jti") or "")
    if not jti:
        raise AppError(
            status_code=401,
            code="UNAUTHORIZED",
            message="Invalid authentication token.",
        )

    session = db.scalar(
        select(AuthSession).where(
            AuthSession.jti == jti,
            AuthSession.user_id == user_id,
        )
    )
    now = utcnow()
    if (
        session is None
        or session.revoked_at is not None
        or _as_utc(session.expires_at) <= now
    ):
        raise AppError(
            status_code=401,
            code="UNAUTHORIZED",
            message="Session has expired or been revoked.",
        )

    user = db.get(User, user_id)
    if user is None or not user.is_active:
        raise AppError(
            status_code=401,
            code="UNAUTHORIZED",
            message="User account is inactive or no longer exists.",
        )

    return user, session


def revoke_session(db: Session, *, session: AuthSession) -> None:
    if session.revoked_at is None:
        session.revoked_at = utcnow()
        db.commit()


def list_users(
    db: Session,
    *,
    limit: int = 100,
    offset: int = 0,
) -> tuple[list[User], int]:
    total = int(db.scalar(select(func.count(User.id))) or 0)
    users = list(
        db.scalars(
            select(User)
            .order_by(User.created_at.asc(), User.email.asc())
            .offset(offset)
            .limit(limit)
        ).all()
    )
    return users, total


def update_user_role(
    db: Session,
    *,
    target_user_id: uuid.UUID,
    new_role: str,
    actor_user: User,
) -> User:
    if new_role not in ("researcher", "administrator"):
        raise AppError(
            status_code=422,
            code="INVALID_ROLE",
            message="Role must be 'researcher' or 'administrator'.",
            field="role",
        )

    target = db.get(User, target_user_id)
    if target is None:
        raise AppError(
            status_code=404,
            code="USER_NOT_FOUND",
            message="User account was not found.",
        )

    if target.role == "administrator" and new_role == "researcher":
        active_admins = int(
            db.scalar(
                select(func.count(User.id)).where(
                    User.role == "administrator",
                    User.is_active.is_(True),
                )
            )
            or 0
        )
        if active_admins <= 1 and target.is_active:
            raise AppError(
                status_code=409,
                code="LAST_ADMIN_REQUIRED",
                message="Cannot demote the last active administrator account.",
                field="role",
            )
        if target.id == actor_user.id:
            raise AppError(
                status_code=409,
                code="SELF_DEMOTION_FORBIDDEN",
                message="Administrators cannot demote their own active account.",
                field="role",
            )

    target.role = new_role
    target.updated_at = utcnow()
    db.commit()
    db.refresh(target)
    return target


def ensure_initial_admin(
    db: Session,
    *,
    email: str | None,
    password: str | None,
    full_name: str = "Initial Administrator",
) -> User | None:
    if not email or not email.strip() or not password:
        return None

    norm_email = normalize_and_validate_email(email)
    clean_name = validate_full_name(full_name)
    pw_hash = hash_password(password)
    now = utcnow()

    admin = db.scalar(select(User).where(User.email == norm_email))
    if admin is None:
        admin = User(
            id=uuid.uuid4(),
            email=norm_email,
            full_name=clean_name,
            password_hash=pw_hash,
            role="administrator",
            is_active=True,
            created_at=now,
            updated_at=now,
        )
        db.add(admin)
    else:
        admin.password_hash = pw_hash
        admin.role = "administrator"
        admin.is_active = True
        admin.updated_at = now
    db.flush()

    placeholder = db.scalar(
        select(User).where(User.email == PREAUTH_PLACEHOLDER_EMAIL)
    )
    if placeholder is not None and placeholder.id != admin.id:
        db.execute(
            update(Survey)
            .where(Survey.owner_id == placeholder.id)
            .values(owner_id=admin.id)
        )
        db.execute(
            update(Upload)
            .where(Upload.owner_id == placeholder.id)
            .values(owner_id=admin.id)
        )
        db.execute(
            update(Artifact)
            .where(Artifact.owner_id == placeholder.id)
            .values(owner_id=admin.id)
        )
        db.flush()

        remaining_surveys = int(
            db.scalar(
                select(func.count(Survey.id)).where(Survey.owner_id == placeholder.id)
            )
            or 0
        )
        remaining_uploads = int(
            db.scalar(
                select(func.count(Upload.id)).where(Upload.owner_id == placeholder.id)
            )
            or 0
        )
        remaining_artifacts = int(
            db.scalar(
                select(func.count(Artifact.id)).where(
                    Artifact.owner_id == placeholder.id
                )
            )
            or 0
        )
        if remaining_surveys == 0 and remaining_uploads == 0 and remaining_artifacts == 0:
            db.delete(placeholder)

    db.commit()
    db.refresh(admin)
    return admin
