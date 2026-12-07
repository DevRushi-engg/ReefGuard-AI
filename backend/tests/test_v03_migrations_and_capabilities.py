"""Tests for unified v0.3 capability matrix, mounted routers, OpenAPI parity, and DB migrations."""
from __future__ import annotations

import json
from pathlib import Path
import uuid

from fastapi.testclient import TestClient
import psycopg
from pydantic import SecretStr
import pytest

from app.config import Settings
from app.db import Base, configure_db, get_engine, get_session_factory
from app.main import create_app
from app.models import User
from tests.conftest import TEST_JWT_SECRET, authenticate_client, create_test_user

REPO_ROOT = Path(__file__).resolve().parents[2]
HF_CACHE = REPO_ROOT / "models" / "hf-cache"
OPENAPI_PATH = REPO_ROOT / "docs" / "openapi.json"
REAL_TAX_WEIGHTS = (
    REPO_ROOT / "models" / "v03" / "taxonomy" / "efficientnetv2s_coral_morphology.safetensors"
)


def test_openapi_schema_matches_docs_openapi_json() -> None:
    app = create_app(load_model_on_startup=False)
    live_schema = app.openapi()
    saved_schema = json.loads(OPENAPI_PATH.read_text(encoding="utf-8"))
    assert live_schema == saved_schema
    assert "/api/v1/capabilities" in live_schema["paths"]
    assert "/api/v1/regions/{region_id}/copernicus" in live_schema["paths"]
    assert "/api/v1/regions/{region_id}/copernicus/refresh" in live_schema["paths"]
    assert "/api/v1/regions/{region_id}/forecast" in live_schema["paths"]
    assert "/api/v1/research/bleaching-risk/evaluation" in live_schema["paths"]
    assert "/api/v1/research/bleaching-risk/explain" in live_schema["paths"]
    assert "/api/v1/uploads/{upload_id}/preprocess" in live_schema["paths"]
    assert "/api/v1/uploads/{upload_id}/segment-sam2" in live_schema["paths"]
    assert "/api/v1/uploads/{upload_id}/detect" in live_schema["paths"]
    assert "/api/v1/uploads/{upload_id}/classify-taxonomy" in live_schema["paths"]


def test_capabilities_matrix_gate_enforcement_and_graceful_skip_load(tmp_path: Path) -> None:
    # 1. With skip_model_load=True and isolated missing v0.3 dirs, startup never crashes
    #    and heavy models degrade cleanly to 'unavailable' while gated modules stay disabled/blocked.
    db_url = f"sqlite+pysqlite:///{tmp_path / 'caps_skip.sqlite3'}"
    settings_skip = Settings(
        app_env="test",
        database_url=db_url,
        data_dir=tmp_path / "artifacts",
        hf_home=tmp_path / "missing_hf",
        lstm_model_dir=tmp_path / "missing_lstm",
        lstm_artifact_dir=tmp_path / "missing_lstm_art",
        xgboost_model_dir=tmp_path / "missing_xgb",
        xgboost_artifact_dir=tmp_path / "missing_xgb_art",
        taxonomy_weights_path=tmp_path / "missing_tax.safetensors",
        model_offline=True,
        skip_model_load=True,
        jwt_secret=SecretStr(TEST_JWT_SECRET),
    )
    configure_db(db_url)
    Base.metadata.create_all(bind=get_engine())
    try:
        app = create_app(settings_override=settings_skip, load_model_on_startup=True)
        with TestClient(app) as client:
            authenticate_client(client)
            health = client.get("/api/v1/health").json()
            caps = client.get("/api/v1/capabilities").json()["capabilities"]
            assert health["status"] == "degraded"  # vision is unavailable under skip_model_load
            assert health["capabilities"] == caps

            assert caps["underwater_preprocessing"]["status"] == "ready"
            assert caps["sam2_segmentation"]["status"] == "unavailable"
            assert caps["sst_forecast"]["status"] == "unavailable"
            assert caps["bleaching_risk_xgboost"]["status"] == "unavailable"
            assert caps["bleaching_risk_xgboost"]["liveIntegrated"] is False
            assert caps["coral_detection"]["status"] == "disabled"
            assert caps["coral_detection"]["liveIntegrated"] is False
            assert caps["species_taxonomy"]["status"] == "unavailable"
            assert caps["vit_xai"]["status"] == "unavailable"
            assert caps["copernicus_marine"]["status"] == "blocked"
            assert caps["copernicus_marine"]["errorCode"] == "CREDENTIALS_REQUIRED"

            # Mounted gated detector returns 503 DETECTION_UNAVAILABLE
            r_det = client.post(f"/api/v1/uploads/{uuid.uuid4()}/detect", json={})
            assert r_det.status_code == 503
            assert r_det.json()["error"]["code"] == "DETECTION_UNAVAILABLE"
    finally:
        get_engine().dispose()


def test_capabilities_matrix_with_real_v03_artifacts_and_mounted_routes(tmp_path: Path) -> None:
    if not REAL_TAX_WEIGHTS.is_file() or not (REPO_ROOT / "models" / "v03" / "lstm" / "model.safetensors").is_file():
        pytest.skip("Real v0.3 model files not present on disk")

    db_url = f"sqlite+pysqlite:///{tmp_path / 'caps_real.sqlite3'}"
    settings = Settings(
        app_env="test",
        database_url=db_url,
        data_dir=tmp_path / "artifacts",
        hf_home=HF_CACHE,
        model_offline=True,
        skip_model_load=False,
        jwt_secret=SecretStr(TEST_JWT_SECRET),
    )
    configure_db(db_url)
    Base.metadata.create_all(bind=get_engine())
    try:
        app = create_app(settings_override=settings, load_model_on_startup=True)
        with TestClient(app) as client:
            authenticate_client(client)
            health = client.get("/api/v1/health").json()
            caps = client.get("/api/v1/capabilities").json()["capabilities"]
            assert health["status"] == "ok"
            assert health["capabilities"] == caps

            assert caps["bleaching_classifier"]["status"] == "ready"
            assert caps["semantic_segmentation"]["status"] == "ready"
            assert caps["underwater_preprocessing"]["status"] == "ready"
            assert caps["sam2_segmentation"]["status"] == "ready"
            assert caps["sam2_segmentation"]["liveIntegrated"] is True
            assert caps["sst_forecast"]["status"] == "ready"
            assert caps["sst_forecast"]["liveIntegrated"] is True
            assert caps["species_taxonomy"]["status"] == "ready"
            assert caps["species_taxonomy"]["liveIntegrated"] is True
            assert caps["vit_xai"]["status"] == "ready"
            assert caps["vit_xai"]["liveIntegrated"] is True

            assert caps["bleaching_risk_xgboost"]["status"] == "experimental"
            assert caps["bleaching_risk_xgboost"]["liveIntegrated"] is False
            assert caps["coral_detection"]["status"] == "disabled"
            assert caps["coral_detection"]["liveIntegrated"] is False
            assert caps["copernicus_marine"]["status"] == "blocked"
            assert caps["copernicus_marine"]["errorCode"] == "CREDENTIALS_REQUIRED"

            # Mounted research endpoint works directly from create_app()
            r_xgb = client.get("/api/v1/research/bleaching-risk/evaluation")
            assert r_xgb.status_code == 200
            assert r_xgb.json()["liveIntegrationAllowed"] is False
    finally:
        get_engine().dispose()


def test_coral_detection_capability_gate_passed_and_live_integrated(tmp_path: Path) -> None:
    class _MockCoralDetector:
        def __init__(self, *, is_ready: bool, gate_passed: bool) -> None:
            self.status = "ready" if is_ready else "unavailable"
            self.error_code = None if is_ready else "DETECTION_UNAVAILABLE"
            self.is_ready = is_ready
            self.gate_passed = gate_passed
            self.model_id = "yolo11n-coral-test"
            self.revision = "rev-test"
            self.license = "AGPL-3.0"

    db_url = f"sqlite+pysqlite:///{tmp_path / 'caps_det_gate.sqlite3'}"
    settings = Settings(
        app_env="test",
        database_url=db_url,
        data_dir=tmp_path / "artifacts",
        hf_home=tmp_path / "missing_hf",
        enable_coral_detection=True,
        model_offline=True,
        skip_model_load=True,
        jwt_secret=SecretStr(TEST_JWT_SECRET),
    )
    configure_db(db_url)
    Base.metadata.create_all(bind=get_engine())
    try:
        app = create_app(settings_override=settings, load_model_on_startup=False)
        with TestClient(app) as client:
            authenticate_client(client)

            app.state.coral_detector = _MockCoralDetector(is_ready=True, gate_passed=True)
            caps_passed = client.get("/api/v1/capabilities").json()["capabilities"]
            assert caps_passed["coral_detection"]["status"] == "ready"
            assert caps_passed["coral_detection"]["liveIntegrated"] is True
            assert (
                caps_passed["coral_detection"]["category"]
                == "Integrated — Custom Trained & Validated"
            )

            app.state.coral_detector = _MockCoralDetector(is_ready=True, gate_passed=False)
            caps_blocked = client.get("/api/v1/capabilities").json()["capabilities"]
            assert caps_blocked["coral_detection"]["status"] == "ready"
            assert caps_blocked["coral_detection"]["liveIntegrated"] is False
            assert (
                caps_blocked["coral_detection"]["category"]
                == "Experimental / Research-Only (Gated — Not Live Integrated)"
            )
    finally:
        get_engine().dispose()


def test_postgres16_0002_schema_and_existing_v02_surveys_readable() -> None:
    pg_url = "postgresql://reefguard:change-me@127.0.0.1:5432/reefguard"
    try:
        with psycopg.connect(pg_url, connect_timeout=2) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT version_num FROM alembic_version")
                versions = [r[0] for r in cur.fetchall()]
                assert any(
                    v in versions
                    for v in ("0003_copernicus_marine", "0004_auth_and_ownership")
                )
                cur.execute(
                    "SELECT table_name FROM information_schema.tables "
                    "WHERE table_schema = 'public'"
                )
                tables = {r[0] for r in cur.fetchall()}
                assert {"copernicus_snapshots", "copernicus_rows"}.issubset(tables)
                cur.execute(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_name = 'analysis_results'"
                )
                cols = {r[0] for r in cur.fetchall()}
                assert {
                    "preprocessing",
                    "detection",
                    "taxonomy",
                    "xai",
                    "environmental_models",
                }.issubset(cols)
    except psycopg.OperationalError:
        pytest.skip("PostgreSQL 16 not reachable on 127.0.0.1:5432")

    # Verify reading existing surveys via FastAPI app works with NULL v0.3 columns
    sa_url = "postgresql+psycopg://reefguard:change-me@127.0.0.1:5432/reefguard"
    settings = Settings(
        app_env="test",
        database_url=sa_url,
        hf_home=HF_CACHE,
        model_offline=True,
        skip_model_load=True,
        jwt_secret=SecretStr(TEST_JWT_SECRET),
    )
    configure_db(sa_url)
    temp_email = f"pg16-check-{uuid.uuid4().hex[:10]}@example.org"
    try:
        app = create_app(settings_override=settings, load_model_on_startup=False)
        with TestClient(app) as client:
            authenticate_client(
                client,
                email=temp_email,
                password="PgCheckPassword123!",
                role="administrator",
            )
            r = client.get("/api/v1/surveys?limit=5")
            assert r.status_code == 200
            body = r.json()
            assert "items" in body
            for item in body["items"]:
                assert "preprocessing" in item
                assert "xai" in item
                assert "taxonomy" in item
    finally:
        try:
            with get_session_factory()() as db:
                from sqlalchemy import select

                u = db.scalar(select(User).where(User.email == temp_email))
                if u is not None:
                    db.delete(u)
                    db.commit()
        except Exception:
            pass
        get_engine().dispose()
