"""Shared pytest fixtures for isolated ReefGuard AI backend tests."""
from __future__ import annotations

from collections.abc import Iterator
import datetime as dt
from pathlib import Path
import sys
import uuid

from fastapi.testclient import TestClient
from pydantic import SecretStr
import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings, get_settings  # noqa: E402
from app.db import Base, configure_db, get_engine, get_session_factory  # noqa: E402
from app.main import create_app  # noqa: E402
from app.models import User  # noqa: E402
from app.services.auth import hash_password  # noqa: E402

TEST_JWT_SECRET = "reefguard-test-jwt-secret-key-minimum-32-bytes-0123456789"


def create_test_user(
    db: Session,
    *,
    email: str | None = None,
    password: str = "TestPass123!",
    full_name: str = "Test User",
    role: str = "researcher",
    is_active: bool = True,
) -> User:
    norm_email = (email or f"user-{uuid.uuid4().hex[:10]}@example.org").strip().lower()
    now = dt.datetime.now(dt.timezone.utc)
    user = User(
        id=uuid.uuid4(),
        email=norm_email,
        full_name=full_name,
        password_hash=hash_password(password),
        role=role,
        is_active=is_active,
        created_at=now,
        updated_at=now,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def authenticate_client(
    client: TestClient,
    *,
    email: str | None = None,
    password: str = "TestPass123!",
    full_name: str = "Test Researcher",
    role: str = "researcher",
    set_default_headers: bool = True,
) -> dict[str, str]:
    """Register (or create & login for admin) a test user and return Bearer headers."""
    user_email = (email or f"researcher-{uuid.uuid4().hex[:10]}@example.org").strip().lower()
    if role == "researcher":
        resp = client.post(
            "/api/v1/auth/register",
            json={
                "email": user_email,
                "fullName": full_name,
                "password": password,
            },
        )
        if resp.status_code == 409:
            resp = client.post(
                "/api/v1/auth/login",
                json={"email": user_email, "password": password},
            )
            assert resp.status_code == 200, f"Test login failed: {resp.status_code} {resp.text}"
        else:
            assert resp.status_code == 201, f"Test register failed: {resp.status_code} {resp.text}"
        token = resp.json()["accessToken"]
    else:
        with get_session_factory()() as db:
            existing = db.scalar(select(User).where(User.email == user_email))
            if existing is None:
                create_test_user(
                    db,
                    email=user_email,
                    password=password,
                    full_name=full_name,
                    role=role,
                    is_active=True,
                )
            else:
                existing.role = role
                existing.is_active = True
                existing.password_hash = hash_password(password)
                db.commit()
        resp = client.post(
            "/api/v1/auth/login",
            json={"email": user_email, "password": password},
        )
        assert resp.status_code == 200, f"Test login failed: {resp.status_code} {resp.text}"
        token = resp.json()["accessToken"]

    headers = {"Authorization": f"Bearer {token}"}
    if set_default_headers:
        client.headers.update(headers)
    return headers


@pytest.fixture(autouse=True)
def _isolate_host_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Ensure host .env secrets/flags never leak into pytest Settings()."""
    for key in (
        "ENABLE_COPERNICUS",
        "COPERNICUSMARINE_SERVICE_USERNAME",
        "COPERNICUSMARINE_SERVICE_PASSWORD",
        "COPERNICUS_CACHE_TTL_SECONDS",
        "COPERNICUS_DEFAULT_DAYS",
        "JWT_SECRET",
        "JWT_EXPIRY_MINUTES",
        "INITIAL_ADMIN_EMAIL",
        "INITIAL_ADMIN_PASSWORD",
        "AUTH_RATE_LIMIT_MAX_ATTEMPTS",
        "AUTH_RATE_LIMIT_WINDOW_SECONDS",
    ):
        monkeypatch.delenv(key, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture()
def isolated_env(tmp_path: Path) -> Iterator[Settings]:
    data_dir = tmp_path / "artifacts"
    data_dir.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "test_reefguard.sqlite3"
    db_url = f"sqlite+pysqlite:///{db_path}"

    settings = Settings(
        app_env="test",
        database_url=db_url,
        data_dir=data_dir,
        hf_home=REPO_ROOT / "models" / "hf-cache",
        model_device="cpu",
        model_offline=True,
        skip_model_load=True,
        jwt_secret=SecretStr(TEST_JWT_SECRET),
    )
    configure_db(db_url)
    Base.metadata.create_all(bind=get_engine())
    yield settings
    get_engine().dispose()


@pytest.fixture()
def client_no_model(isolated_env: Settings) -> Iterator[TestClient]:
    app = create_app(settings_override=isolated_env, load_model_on_startup=True)
    with TestClient(app) as client:
        authenticate_client(client)
        yield client
