"""Tests for v0.3 Phase 1: capabilities, OpenCV preprocessing, survey linkage, and 0002 migration."""
from __future__ import annotations

import datetime as dt
import hashlib
from io import BytesIO
from pathlib import Path
import sqlite3
import uuid

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import SecretStr
import pytest

from app.config import Settings, reset_settings_cache
from app.db import Base, configure_db, get_engine, get_session_factory
from app.main import create_app
from app.models import Upload
from app.schemas.preprocessing import PreprocessConfig
from app.services.preprocessing import apply_underwater_preprocessing
from app.services.vision import InferenceOutput
from tests.conftest import TEST_JWT_SECRET, authenticate_client

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
HF_CACHE = REPO_ROOT / "models" / "hf-cache"
D1_HEALTHY = REPO_ROOT / "artifacts" / "samples" / "CORAL" / "FFS-B013_2019_15_1024.PNG"


def _make_underwater_cast_png(width: int = 160, height: int = 120) -> bytes:
    im = Image.new("RGB", (width, height), (18, 130, 175))
    px = im.load()
    assert px is not None
    for y in range(20, min(100, height)):
        for x in range(30, min(130, width)):
            px[x, y] = (70, 155, 160)
    buf = BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def test_capabilities_endpoint_and_health_additive_field(
    client_no_model: TestClient,
) -> None:
    cap_resp = client_no_model.get("/api/v1/capabilities")
    assert cap_resp.status_code == 200
    caps = cap_resp.json()["capabilities"]
    for required_key in (
        "bleaching_classifier",
        "semantic_segmentation",
        "underwater_preprocessing",
        "sam2_segmentation",
        "sst_forecast",
        "bleaching_risk_xgboost",
        "coral_detection",
        "species_taxonomy",
        "vit_xai",
        "copernicus_marine",
    ):
        assert required_key in caps
        assert "disclaimer" in caps[required_key]

    assert caps["underwater_preprocessing"]["status"] == "ready"
    assert caps["sam2_segmentation"]["status"] == "unavailable"
    assert caps["coral_detection"]["status"] == "disabled"
    assert caps["copernicus_marine"]["status"] == "blocked"

    health_resp = client_no_model.get("/api/v1/health")
    assert health_resp.status_code == 200
    health = health_resp.json()
    assert health["status"] == "degraded"  # skip_model_load=True -> vision unavailable
    assert health["capabilities"] == caps


def test_preprocess_clamped_gains_and_modes() -> None:
    # Extreme blue-only image should not overflow or fail with clamped gains [0.5, 2.0]
    im = Image.new("RGB", (96, 96), (0, 10, 240))
    for wb in ("none", "gray_world", "shades_of_gray"):
        for denoise in ("none", "bilateral", "gaussian"):
            cfg = PreprocessConfig(
                white_balance=wb,  # type: ignore[arg-type]
                clahe_enabled=True,
                clahe_clip_limit=2.0,
                clahe_tile_grid_size=8,
                contrast_alpha=1.1,
                denoise_method=denoise,  # type: ignore[arg-type]
                denoise_strength=5,
            )
            out = apply_underwater_preprocessing(im, cfg)
            assert out.size == (96, 96)
            assert out.mode == "RGB"


def test_preprocess_endpoint_validation_preserves_original_and_links_survey(
    isolated_env: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(settings_override=isolated_env, load_model_on_startup=False)
    vision = app.state.vision
    vision._status = "ready"
    vision._error_code = None
    vision._runtime_version = "torch-test;transformers-test"
    vision._model = object()
    vision._processor = object()

    async def _stub_predict(_img: Image.Image) -> InferenceOutput:
        return InferenceOutput(
            raw_label="CORAL",
            display_label="Healthy hard coral",
            scores={"CORAL": 0.92, "CORAL_BL": 0.08},
            review_required=False,
            threshold=0.70,
            model_id=vision.model_id,
            revision=vision.revision,
            device="cpu",
            preprocessing_version="vit-rgb-224-v1",
            runtime_version="torch-test;transformers-test",
            elapsed_ms=10.0,
            warnings=["Softmax scores are model confidence values."],
        )

    monkeypatch.setattr(vision, "predict", _stub_predict)

    with TestClient(app) as client:
        authenticate_client(client)
        # 404 on unknown upload
        r_404 = client.post(f"/api/v1/uploads/{uuid.uuid4()}/preprocess", json={})
        assert r_404.status_code == 404
        assert r_404.json()["error"]["code"] == "UPLOAD_NOT_FOUND"

        raw_png = (
            D1_HEALTHY.read_bytes() if D1_HEALTHY.is_file() else _make_underwater_cast_png()
        )
        up1 = client.post(
            "/api/v1/uploads",
            files={"image": ("coral.png", raw_png, "image/png")},
        )
        assert up1.status_code == 201
        u1 = up1.json()
        orig_bytes = client.get(u1["previewUrl"]).content
        orig_sha = hashlib.sha256(orig_bytes).hexdigest()

        up2 = client.post(
            "/api/v1/uploads",
            files={"image": ("other.png", _make_underwater_cast_png(128, 128), "image/png")},
        )
        assert up2.status_code == 201
        u2_id = up2.json()["uploadId"]

        # Run preprocessing on u1
        prep_resp = client.post(
            f"/api/v1/uploads/{u1['uploadId']}/preprocess",
            json={
                "whiteBalance": "gray_world",
                "claheEnabled": True,
                "claheClipLimit": 2.0,
                "claheTileGridSize": 8,
                "contrastAlpha": 1.05,
                "denoiseMethod": "bilateral",
                "denoiseStrength": 5,
            },
        )
        assert prep_resp.status_code == 200, prep_resp.text
        prep = prep_resp.json()
        assert prep["uploadId"] == u1["uploadId"]
        assert prep["width"] == u1["width"]
        assert prep["height"] == u1["height"]
        assert prep["appliedToClassifier"] is False
        assert prep["previewUrl"].startswith("/api/v1/artifacts/")

        # Enhanced artifact is a lossless PNG of matching size and original upload is untouched
        enh_art = client.get(prep["previewUrl"])
        assert enh_art.status_code == 200
        assert enh_art.headers["x-content-type-options"] == "nosniff"
        enh_im = Image.open(BytesIO(enh_art.content))
        assert enh_im.size == (u1["width"], u1["height"])

        orig_after = client.get(u1["previewUrl"]).content
        assert hashlib.sha256(orig_after).hexdigest() == orig_sha

        # Survey linkage: 404 missing preprocessingId
        r_missing_prep = client.post(
            "/api/v1/surveys",
            headers={"Idempotency-Key": f"missing-prep-{uuid.uuid4()}"},
            json={
                "uploadId": u1["uploadId"],
                "roi": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0},
                "hardCoralConfirmed": True,
                "preprocessingId": str(uuid.uuid4()),
            },
        )
        assert r_missing_prep.status_code == 404
        assert r_missing_prep.json()["error"]["code"] == "PREPROCESSING_NOT_FOUND"

        # Survey linkage: 422 upload mismatch
        r_mismatch = client.post(
            "/api/v1/surveys",
            headers={"Idempotency-Key": f"mismatch-prep-{uuid.uuid4()}"},
            json={
                "uploadId": u2_id,
                "roi": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0},
                "hardCoralConfirmed": True,
                "preprocessingId": prep["preprocessId"],
            },
        )
        assert r_mismatch.status_code == 422
        assert r_mismatch.json()["error"]["code"] == "PREPROCESSING_UPLOAD_MISMATCH"

        # Valid survey with preprocessingId + idempotency conflict check
        idem = f"prep-ok-{uuid.uuid4()}"
        survey_payload = {
            "uploadId": u1["uploadId"],
            "roi": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0},
            "hardCoralConfirmed": True,
            "preprocessingId": prep["preprocessId"],
        }
        r_ok = client.post(
            "/api/v1/surveys",
            headers={"Idempotency-Key": idem},
            json=survey_payload,
        )
        assert r_ok.status_code == 201, r_ok.text
        created = r_ok.json()
        assert created["preprocessing"]["preprocessId"] == prep["preprocessId"]
        assert created["preprocessing"]["appliedToClassifier"] is False

        # Replay returns 200
        r_replay = client.post(
            "/api/v1/surveys",
            headers={"Idempotency-Key": idem},
            json=survey_payload,
        )
        assert r_replay.status_code == 200
        assert r_replay.json()["id"] == created["id"]

        # Different preprocessingId with same Idempotency-Key -> 409 conflict
        r_conflict = client.post(
            "/api/v1/surveys",
            headers={"Idempotency-Key": idem},
            json={**survey_payload, "preprocessingId": None},
        )
        assert r_conflict.status_code == 409
        assert r_conflict.json()["error"]["code"] == "IDEMPOTENCY_CONFLICT"

        # Expired upload -> 422 UPLOAD_EXPIRED
        with get_session_factory()() as db:
            row = db.get(Upload, uuid.UUID(u1["uploadId"]))
            assert row is not None
            row.expires_at = dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=5)
            db.commit()

        r_expired = client.post(f"/api/v1/uploads/{u1['uploadId']}/preprocess", json={})
        assert r_expired.status_code == 422
        assert r_expired.json()["error"]["code"] == "UPLOAD_EXPIRED"


def test_preprocess_disabled_returns_503(tmp_path: Path) -> None:
    db_url = f"sqlite+pysqlite:///{tmp_path / 'disabled_prep.sqlite3'}"
    settings = Settings(
        app_env="test",
        database_url=db_url,
        data_dir=tmp_path / "artifacts",
        hf_home=HF_CACHE,
        model_offline=True,
        skip_model_load=True,
        enable_preprocessing=False,
        jwt_secret=SecretStr(TEST_JWT_SECRET),
    )
    configure_db(db_url)
    Base.metadata.create_all(bind=get_engine())
    try:
        app = create_app(settings_override=settings, load_model_on_startup=True)
        with TestClient(app) as client:
            authenticate_client(client)
            r = client.post(f"/api/v1/uploads/{uuid.uuid4()}/preprocess", json={})
            assert r.status_code == 503
            assert r.json()["error"]["code"] == "PREPROCESSING_UNAVAILABLE"
    finally:
        get_engine().dispose()


def test_alembic_0002_migration_roundtrip_preserves_v02_surveys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "mig_0002.sqlite3"
    db_url = f"sqlite+pysqlite:///{db_path}"
    monkeypatch.setenv("DATABASE_URL", db_url)
    reset_settings_cache()

    cfg = Config(str(BACKEND_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_DIR / "alembic"))
    cfg.set_main_option("sqlalchemy.url", db_url)

    command.upgrade(cfg, "0001_initial_schema")

    data_dir = tmp_path / "artifacts"
    (data_dir / "uploads").mkdir(parents=True)
    (data_dir / "crops").mkdir(parents=True)
    png_bytes = _make_underwater_cast_png(128, 128)
    sha = hashlib.sha256(png_bytes).hexdigest()
    art_up_id = uuid.uuid4()
    art_crop_id = uuid.uuid4()
    up_id = uuid.uuid4()
    survey_id = uuid.uuid4()
    analysis_id = uuid.uuid4()
    (data_dir / "uploads" / f"{up_id}.png").write_bytes(png_bytes)
    (data_dir / "crops" / f"{survey_id}.png").write_bytes(png_bytes)

    now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT INTO artifacts (id, kind, relative_path, content_type, sha256, bytes, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (art_up_id.hex, "upload_preview", f"uploads/{up_id}.png", "image/png", sha, len(png_bytes), now_iso),
        )
        conn.execute(
            "INSERT INTO artifacts (id, kind, relative_path, content_type, sha256, bytes, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (art_crop_id.hex, "survey_crop", f"crops/{survey_id}.png", "image/png", sha, len(png_bytes), now_iso),
        )
        conn.execute(
            "INSERT INTO uploads (id, artifact_id, original_sha256, width, height, created_at, expires_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (up_id.hex, art_up_id.hex, sha, 128, 128, now_iso, now_iso),
        )
        conn.execute(
            "INSERT INTO surveys (id, upload_id, crop_artifact_id, region_id, status, image_origin, roi, pairing_confirmed, created_at, notes, idempotency_key, request_hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (survey_id.hex, up_id.hex, art_crop_id.hex, None, "complete", '{"provenance":"unknown"}', '{"x":0,"y":0,"w":1,"h":1}', 0, now_iso, "legacy", "k-legacy", "h-legacy"),
        )
        conn.execute(
            "INSERT INTO analysis_results (id, survey_id, recommendations, warnings, rule_version) VALUES (?, ?, ?, ?, ?)",
            (analysis_id.hex, survey_id.hex, "[]", "[]", "evidence-v2"),
        )
        conn.commit()

    command.upgrade(cfg, "head")
    command.downgrade(cfg, "-1")
    command.upgrade(cfg, "head")

    configure_db(db_url)
    settings = Settings(
        app_env="test",
        database_url=db_url,
        data_dir=data_dir,
        hf_home=HF_CACHE,
        model_offline=True,
        skip_model_load=True,
        jwt_secret=SecretStr(TEST_JWT_SECRET),
        initial_admin_email="admin@example.org",
        initial_admin_password=SecretStr("AdminPass123!"),
    )
    try:
        app = create_app(settings_override=settings, load_model_on_startup=True)
        with TestClient(app) as client:
            authenticate_client(
                client,
                email="admin@example.org",
                password="AdminPass123!",
                role="administrator",
            )
            r = client.get(f"/api/v1/surveys/{survey_id}")
            assert r.status_code == 200, r.text
            rec = r.json()
            assert rec["id"] == str(survey_id)
            assert rec["preprocessing"] is None
            assert rec["detection"] is None
            assert rec["taxonomy"] is None
            assert rec["xai"] is None
            assert rec["environmentalModels"] is None
    finally:
        get_engine().dispose()
        monkeypatch.delenv("DATABASE_URL", raising=False)
        reset_settings_cache()
