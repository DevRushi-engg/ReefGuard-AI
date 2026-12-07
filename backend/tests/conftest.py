"""Shared pytest fixtures for isolated ReefGuard AI backend tests."""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
import sys

from fastapi.testclient import TestClient
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings, get_settings  # noqa: E402
from app.db import Base, configure_db, get_engine  # noqa: E402
from app.main import create_app  # noqa: E402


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
    )
    configure_db(db_url)
    Base.metadata.create_all(bind=get_engine())
    yield settings
    get_engine().dispose()


@pytest.fixture()
def client_no_model(isolated_env: Settings) -> Iterator[TestClient]:
    app = create_app(settings_override=isolated_env, load_model_on_startup=True)
    with TestClient(app) as client:
        yield client
