"""Tests for SERVE_FRONTEND static SPA serving and API 404 isolation."""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.db import Base, configure_db, get_engine
from app.main import create_app


def test_serve_frontend_spa_and_api_isolation(tmp_path: Path) -> None:
    dist_dir = tmp_path / "dist"
    assets_dir = dist_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    (dist_dir / "index.html").write_text("<html><body>ReefGuard SPA</body></html>", encoding="utf-8")
    (assets_dir / "app.js").write_text("console.log('ok');", encoding="utf-8")

    data_dir = tmp_path / "artifacts"
    data_dir.mkdir(parents=True, exist_ok=True)
    db_url = f"sqlite+pysqlite:///{tmp_path / 'spa.sqlite3'}"

    settings = Settings(
        app_env="test",
        database_url=db_url,
        data_dir=data_dir,
        hf_home=tmp_path / "hf",
        skip_model_load=True,
        serve_frontend=True,
        frontend_dist_dir=dist_dir,
    )
    configure_db(db_url)
    Base.metadata.create_all(bind=get_engine())

    try:
        app = create_app(settings_override=settings, load_model_on_startup=True)
        with TestClient(app) as client:
            r_root = client.get("/")
            assert r_root.status_code == 200
            assert "ReefGuard SPA" in r_root.text

            r_deep = client.get("/history/some-uuid")
            assert r_deep.status_code == 200
            assert "ReefGuard SPA" in r_deep.text

            r_asset = client.get("/assets/app.js")
            assert r_asset.status_code == 200
            assert "console.log('ok')" in r_asset.text

            # API routes must still return JSON ErrorEnvelope 404, never index.html
            r_api_404 = client.get("/api/v1/does-not-exist")
            assert r_api_404.status_code == 404
            err = r_api_404.json()["error"]
            assert err["code"] == "NOT_FOUND"
            assert err["requestId"]

            # Health remains intact
            r_health = client.get("/api/v1/health")
            assert r_health.status_code == 200
            assert r_health.json()["db"]["status"] == "ok"
    finally:
        get_engine().dispose()
