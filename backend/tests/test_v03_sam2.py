"""Tests for v0.3 Phase 1: SAM2.1 Hiera Tiny promptable segmentation & concurrency."""
from __future__ import annotations

import asyncio
import datetime as dt
from io import BytesIO
from pathlib import Path
import time
import uuid

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
from pydantic import SecretStr
import pytest

from app.config import Settings
from app.db import Base, configure_db, get_engine, get_session_factory
from app.main import create_app
from app.models import Upload
from app.services.vision import InferenceOutput
from tests.conftest import TEST_JWT_SECRET, authenticate_client

REPO_ROOT = Path(__file__).resolve().parents[2]
HF_CACHE = REPO_ROOT / "models" / "hf-cache"
CORALSCAPES_IMG = REPO_ROOT / "artifacts" / "samples" / "coralscapes_demo_site23.png"
SAM2_CACHE_DIR = HF_CACHE / "hub" / "models--facebook--sam2.1-hiera-tiny"
SAM2_REVISION = "de431c4043854a71d8101e17995dfe596bf101a5"


def _make_png_bytes(width: int = 160, height: int = 120) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), (20, 120, 140)).save(buf, format="PNG")
    return buf.getvalue()


def test_sam2_disabled_and_missing_cache_fail_closed(tmp_path: Path) -> None:
    # 1. Default disabled flag -> 503 SAM2_UNAVAILABLE
    db_url = f"sqlite+pysqlite:///{tmp_path / 'sam2_disabled.sqlite3'}"
    settings_disabled = Settings(
        app_env="test",
        database_url=db_url,
        data_dir=tmp_path / "artifacts_disabled",
        hf_home=HF_CACHE,
        model_offline=True,
        skip_model_load=True,
        enable_sam2_segmentation=False,
        jwt_secret=SecretStr(TEST_JWT_SECRET),
    )
    configure_db(db_url)
    Base.metadata.create_all(bind=get_engine())
    try:
        app = create_app(settings_override=settings_disabled, load_model_on_startup=True)
        with TestClient(app) as client:
            authenticate_client(client)
            r = client.post(
                f"/api/v1/uploads/{uuid.uuid4()}/segment-sam2",
                json={"points": [{"x": 0.5, "y": 0.5, "label": 1}]},
            )
            assert r.status_code == 503
            assert r.json()["error"]["code"] == "SAM2_UNAVAILABLE"
    finally:
        get_engine().dispose()

    # 2. Enabled + skip_model_load -> 503 SAM2_LOAD_SKIPPED + 422 empty prompt check
    db_url2 = f"sqlite+pysqlite:///{tmp_path / 'sam2_skipped.sqlite3'}"
    settings_skipped = Settings(
        app_env="test",
        database_url=db_url2,
        data_dir=tmp_path / "artifacts_skipped",
        hf_home=HF_CACHE,
        model_offline=True,
        skip_model_load=True,
        enable_sam2_segmentation=True,
        jwt_secret=SecretStr(TEST_JWT_SECRET),
    )
    configure_db(db_url2)
    Base.metadata.create_all(bind=get_engine())
    try:
        app2 = create_app(settings_override=settings_skipped, load_model_on_startup=True)
        with TestClient(app2) as client:
            authenticate_client(client)
            up = client.post(
                "/api/v1/uploads",
                files={"image": ("c.png", _make_png_bytes(), "image/png")},
            )
            assert up.status_code == 201
            upload_id = up.json()["uploadId"]

            # Empty points and no box -> 422
            r_empty = client.post(
                f"/api/v1/uploads/{upload_id}/segment-sam2",
                json={"points": [], "box": None},
            )
            assert r_empty.status_code == 422
            assert r_empty.json()["error"]["code"] == "VALIDATION_ERROR"

            # Valid prompt while model skipped -> 503
            r_503 = client.post(
                f"/api/v1/uploads/{upload_id}/segment-sam2",
                json={"points": [{"x": 0.5, "y": 0.5, "label": 1}]},
            )
            assert r_503.status_code == 503
            assert r_503.json()["error"]["code"] == "SAM2_LOAD_SKIPPED"
    finally:
        get_engine().dispose()


def test_sam2_shared_inference_lane_busy_returns_429(
    isolated_env: Settings,
) -> None:
    app = create_app(settings_override=isolated_env, load_model_on_startup=False)
    vision = app.state.vision

    async def _exercise_busy() -> None:
        held = asyncio.Event()

        async def _holder() -> None:
            def _slow() -> str:
                time.sleep(0.25)
                return "done"

            # Acquire semaphore directly via run_exclusive
            task = asyncio.create_task(vision.run_exclusive(_slow))
            await asyncio.sleep(0.05)
            held.set()
            await task

        t = asyncio.create_task(_holder())
        await held.wait()
        with pytest.raises(Exception) as exc_info:
            await vision.run_exclusive(lambda: "blocked")
        assert getattr(exc_info.value, "status_code", None) == 429
        assert getattr(exc_info.value, "code", None) == "INFERENCE_BUSY"
        await t

    asyncio.run(_exercise_busy())


@pytest.mark.skipif(
    not SAM2_CACHE_DIR.is_dir() or not CORALSCAPES_IMG.is_file(),
    reason="Local cached SAM2.1 weights or Coralscapes demo image not present",
)
def test_sam2_real_cpu_prompt_segmentation_and_survey_linkage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = tmp_path / "artifacts"
    data_dir.mkdir(parents=True, exist_ok=True)
    db_url = f"sqlite+pysqlite:///{tmp_path / 'sam2_real.sqlite3'}"

    settings = Settings(
        app_env="test",
        database_url=db_url,
        data_dir=data_dir,
        hf_home=HF_CACHE,
        model_device="cpu",
        model_offline=True,
        skip_model_load=False,
        enable_segmentation=False,
        enable_sam2_segmentation=True,
        sam2_model_id="facebook/sam2.1-hiera-tiny",
        sam2_model_revision=SAM2_REVISION,
        sam2_max_dim=1024,
        jwt_secret=SecretStr(TEST_JWT_SECRET),
    )
    configure_db(db_url)
    Base.metadata.create_all(bind=get_engine())

    try:
        app = create_app(settings_override=settings, load_model_on_startup=False)
        # Load SAM2 explicitly and stub M1 ViT so test remains fast while exercising real SAM2
        app.state.sam2.load()
        assert app.state.sam2.is_ready, app.state.sam2.error_code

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
                scores={"CORAL": 0.90, "CORAL_BL": 0.10},
                review_required=False,
                threshold=0.70,
                model_id=vision.model_id,
                revision=vision.revision,
                device="cpu",
                preprocessing_version="vit-rgb-224-v1",
                runtime_version="torch-test;transformers-test",
                elapsed_ms=5.0,
                warnings=["Softmax scores are model confidence values."],
            )

        monkeypatch.setattr(vision, "predict", _stub_predict)

        with TestClient(app) as client:
            authenticate_client(client)
            caps = client.get("/api/v1/capabilities").json()["capabilities"]
            assert caps["sam2_segmentation"]["status"] == "ready"
            assert caps["sam2_segmentation"]["liveIntegrated"] is True
            assert caps["sam2_segmentation"]["revision"] == SAM2_REVISION

            up = client.post(
                "/api/v1/uploads",
                files={"image": ("site23.png", CORALSCAPES_IMG.read_bytes(), "image/png")},
            )
            assert up.status_code == 201
            upload_id = up.json()["uploadId"]
            w, h = up.json()["width"], up.json()["height"]
            assert (w, h) == (2048, 1024)

            # Run SAM2 with point + box prompt (tests >1024px rescaling & nearest upsampling)
            sam_resp = client.post(
                f"/api/v1/uploads/{upload_id}/segment-sam2",
                json={
                    "points": [
                        {"x": 0.55, "y": 0.72, "label": 1},
                        {"x": 0.1, "y": 0.1, "label": 0},
                    ],
                    "box": {"x": 0.25, "y": 0.55, "w": 0.55, "h": 0.35},
                },
            )
            assert sam_resp.status_code == 200, sam_resp.text
            sam = sam_resp.json()
            assert sam["uploadId"] == upload_id
            assert sam["width"] == w and sam["height"] == h
            assert sam["hardCoralPixelCount"] > 0
            assert 0.0 < sam["visibleSelectedFraction"] < 1.0
            assert sam["roiCandidate"] is not None

            # Verify binary mask PNG ('L' mode, values only {0, 255}, exact (2048, 1024))
            mask_art = client.get(sam["maskUrl"])
            assert mask_art.status_code == 200
            mask_im = Image.open(BytesIO(mask_art.content))
            assert mask_im.size == (w, h)
            assert mask_im.mode == "L"
            unique_vals = set(np.unique(np.asarray(mask_im)).tolist())
            assert unique_vals.issubset({0, 255}) and 255 in unique_vals

            # Verify RGBA overlay dimensions
            ov_art = client.get(sam["overlayUrl"])
            assert ov_art.status_code == 200
            ov_im = Image.open(BytesIO(ov_art.content))
            assert ov_im.size == (w, h)
            assert ov_im.mode == "RGBA"

            # Mandatory hardCoralConfirmed=true remains enforced even with SAM2 ROI
            cand = sam["roiCandidate"]
            r_unconf = client.post(
                "/api/v1/surveys",
                headers={"Idempotency-Key": f"sam2-unconf-{uuid.uuid4()}"},
                json={
                    "uploadId": upload_id,
                    "roi": cand,
                    "roiMethod": "segmentation_assisted",
                    "hardCoralConfirmed": False,
                    "sam2SegmentationId": sam["segmentationId"],
                },
            )
            assert r_unconf.status_code == 422
            assert r_unconf.json()["error"]["code"] == "HARD_CORAL_CONFIRMATION_REQUIRED"

            # Valid survey linked to sam2SegmentationId
            r_ok = client.post(
                "/api/v1/surveys",
                headers={"Idempotency-Key": f"sam2-ok-{uuid.uuid4()}"},
                json={
                    "uploadId": upload_id,
                    "roi": cand,
                    "roiMethod": "segmentation_assisted",
                    "hardCoralConfirmed": True,
                    "sam2SegmentationId": sam["segmentationId"],
                },
            )
            assert r_ok.status_code == 201, r_ok.text
            survey = r_ok.json()
            assert survey["segmentation"]["segmentationId"] == sam["segmentationId"]
            assert survey["segmentation"]["method"] == "sam2_prompt"

            # Expired upload -> 422 UPLOAD_EXPIRED
            with get_session_factory()() as db:
                row = db.get(Upload, uuid.UUID(upload_id))
                assert row is not None
                row.expires_at = dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=5)
                db.commit()

            r_exp = client.post(
                f"/api/v1/uploads/{upload_id}/segment-sam2",
                json={"points": [{"x": 0.5, "y": 0.5, "label": 1}]},
            )
            assert r_exp.status_code == 422
            assert r_exp.json()["error"]["code"] == "UPLOAD_EXPIRED"
    finally:
        get_engine().dispose()
