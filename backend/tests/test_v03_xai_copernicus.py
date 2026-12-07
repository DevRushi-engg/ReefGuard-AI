"""Tests for Phase 6A (ViT Visual XAI), Phase 6B (Copernicus Feasibility), and Survey Integration."""
from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
import uuid

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
from pydantic import SecretStr
import pytest
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

from app.config import Settings
from app.db import Base, configure_db, get_engine
from app.main import create_app
from app.schemas.climate import ClimateResult, ClimateRow
from app.schemas.surveys import HealthResult, ImageOrigin, RoiBox
from app.services.copernicus import CopernicusService
from app.services.evidence import RULE_VERSION, evaluate_evidence
from tests.conftest import TEST_JWT_SECRET, authenticate_client

REPO_ROOT = Path(__file__).resolve().parents[2]
HF_CACHE = REPO_ROOT / "models" / "hf-cache"
M1_CACHE_DIR = (
    HF_CACHE / "hub" / "models--NMFS-OSI--noaa-esd-coral-bleaching-vit-classifier-v1"
)
REAL_TAX_WEIGHTS = (
    REPO_ROOT / "models" / "v03" / "taxonomy" / "efficientnetv2s_coral_morphology.safetensors"
)
D1_HEALTHY = REPO_ROOT / "artifacts" / "samples" / "CORAL" / "FFS-B013_2019_15_1024.PNG"
D1_BLEACHED = REPO_ROOT / "artifacts" / "samples" / "CORAL_BL" / "FFS-B012_2019_41_703.PNG"


def test_copernicus_service_blocked_and_audit_artifact() -> None:
    s_default = Settings(app_env="test", skip_model_load=True)
    cop = CopernicusService(s_default)
    assert s_default.enable_copernicus is False
    assert cop.status == "blocked"
    assert cop.error_code == "CREDENTIALS_REQUIRED"
    desc = cop.describe_feasibility()
    assert desc["status"] == "blocked"
    assert desc["errorCode"] == "CREDENTIALS_REQUIRED"
    assert "GLOBAL_ANALYSISFORECAST_PHY_001_024" == desc["productId"]

    audit_path = REPO_ROOT / "artifacts" / "v03" / "copernicus" / "copernicus_audit.json"
    if audit_path.is_file():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        assert audit["credentials_required"] is True
        assert audit["credentials_configured_in_env"] is False
        assert audit["feasibility_gate"]["enable_copernicus"] is False
        assert audit["feasibility_gate"]["capability_status"] == "blocked"
        assert audit["feasibility_gate"]["error_code"] == "CREDENTIALS_REQUIRED"


def test_evidence_v2_remains_100_percent_invariant() -> None:
    health = HealthResult(
        status="complete",
        raw_label="CORAL_BL",
        display_label="Bleached hard coral",
        scores={"CORAL": 0.18, "CORAL_BL": 0.82},
        review_required=False,
        threshold=0.70,
        model_id="NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1",
        revision="678da240bd46d5a00d5d0f26cd5e4e129685ca71",
        device="cpu",
        roi=RoiBox(x=0.1, y=0.1, w=0.8, h=0.8),
        roi_method="manual",
        preprocessing_version="vit-rgb-224-v1",
        runtime_version="torch-test",
        elapsed_ms=10.0,
        warnings=[],
    )
    climate = ClimateResult(
        station_id="lakshadweep",
        station_name="Lakshadweep, India",
        source_url="https://www.coralreefwatch.noaa.gov/product/vs/data/lakshadweep.txt",
        observation_date="2026-12-03",
        status="cached",
        delayed=False,
        latest=ClimateRow(
            date="2026-12-03",
            sst_c=30.3,
            anomaly_c=1.9,
            hotspot_c=0.4,
            dhw_c_weeks=0.0,
            alert_code=1,
        ),
        latest_alert_label="Bleaching Watch",
        rows=[],
        warnings=[],
        parser_version="noaa-crw-v1",
    )
    bundle = evaluate_evidence(
        health=health,
        climate=climate,
        environment_region_id="lakshadweep",
        image_origin=ImageOrigin(provenance="unknown"),
        pairing_confirmed=False,
    )
    assert RULE_VERSION == "evidence-v2"
    assert bundle.rule_version == "evidence-v2"
    assert bundle.pairing_status == "unpaired"
    assert [r.rule_id for r in bundle.recommendations] == [
        "visual_bleaching_detected",
        "regional_thermal_stress_alert",
        "unpaired_context_boundary",
    ]


@pytest.mark.skipif(
    not M1_CACHE_DIR.is_dir() or not D1_HEALTHY.is_file() or not D1_BLEACHED.is_file(),
    reason="Cached M1 ViT weights or D1 samples not present",
)
def test_vit_eager_vs_sdpa_parity_and_distinct_class_attribution(tmp_path: Path) -> None:
    db_url = f"sqlite+pysqlite:///{tmp_path / 'xai_parity.sqlite3'}"
    settings = Settings(
        app_env="test",
        database_url=db_url,
        data_dir=tmp_path / "artifacts",
        hf_home=HF_CACHE,
        model_offline=True,
        skip_model_load=False,
        enable_segmentation=False,
        enable_sam2_segmentation=False,
        enable_species_taxonomy=False,
        enable_vit_xai=True,
        jwt_secret=SecretStr(TEST_JWT_SECRET),
    )
    settings.export_hf_env()

    model_id = "NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1"
    rev = "678da240bd46d5a00d5d0f26cd5e4e129685ca71"
    proc = AutoImageProcessor.from_pretrained(
        model_id, revision=rev, local_files_only=True, trust_remote_code=False
    )
    m_sdpa = AutoModelForImageClassification.from_pretrained(
        model_id,
        revision=rev,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        attn_implementation="sdpa",
    ).eval()

    configure_db(db_url)
    Base.metadata.create_all(bind=get_engine())
    try:
        app = create_app(settings_override=settings, load_model_on_startup=True)
        with TestClient(app):
            vision = app.state.vision
            vit_xai = app.state.vit_xai
            assert vision.is_ready
            assert vit_xai.is_ready
            assert getattr(vision._model.config, "_attn_implementation", None) == "eager"

            for sample_path in (D1_HEALTHY, D1_BLEACHED):
                img = Image.open(sample_path).convert("RGB")
                inputs = proc(images=img, return_tensors="pt")
                with torch.inference_mode():
                    out_sdpa = m_sdpa(**inputs, output_attentions=True)
                    assert out_sdpa.attentions is None
                    p_sdpa = out_sdpa.logits.softmax(dim=-1)[0].numpy()

                inf = vision._predict_sync(img)
                p_eager = np.array([inf.scores["CORAL"], inf.scores["CORAL_BL"]], dtype=np.float64)
                assert np.max(np.abs(p_sdpa - p_eager)) <= 1e-5

                xai_coral = vit_xai.compute_attribution_sync(img, target_label="CORAL")
                xai_bl = vit_xai.compute_attribution_sync(img, target_label="CORAL_BL")
                assert xai_coral["grid"].shape == (14, 14)
                assert xai_bl["grid"].shape == (14, 14)

                v0 = xai_coral["grid"].flatten()
                v1 = xai_bl["grid"].flatten()
                cos = float(np.dot(v0, v1) / (np.linalg.norm(v0) * np.linalg.norm(v1) + 1e-12))
                l1 = float(np.mean(np.abs(v0 - v1)))
                assert cos < 0.99
                assert l1 > 0.0
    finally:
        get_engine().dispose()


@pytest.mark.skipif(
    not M1_CACHE_DIR.is_dir() or not REAL_TAX_WEIGHTS.is_file() or not D1_BLEACHED.is_file(),
    reason="Cached M1 ViT weights, taxonomy weights, or D1 sample not present",
)
def test_survey_end_to_end_with_preprocessing_xai_taxonomy_and_pdf(tmp_path: Path) -> None:
    db_url = f"sqlite+pysqlite:///{tmp_path / 'xai_e2e.sqlite3'}"
    settings = Settings(
        app_env="test",
        database_url=db_url,
        data_dir=tmp_path / "artifacts",
        hf_home=HF_CACHE,
        model_offline=True,
        skip_model_load=False,
        enable_segmentation=False,
        enable_sam2_segmentation=False,
        enable_preprocessing=True,
        enable_species_taxonomy=True,
        taxonomy_weights_path=REAL_TAX_WEIGHTS,
        enable_vit_xai=True,
        jwt_secret=SecretStr(TEST_JWT_SECRET),
    )
    configure_db(db_url)
    Base.metadata.create_all(bind=get_engine())
    try:
        app = create_app(settings_override=settings, load_model_on_startup=True)
        with TestClient(app) as client:
            authenticate_client(client)
            up = client.post(
                "/api/v1/uploads",
                files={"image": ("bleached.png", D1_BLEACHED.read_bytes(), "image/png")},
            )
            assert up.status_code == 201
            upload_id = up.json()["uploadId"]

            prep = client.post(
                f"/api/v1/uploads/{upload_id}/preprocess",
                json={"whiteBalance": "gray_world", "claheEnabled": True},
            )
            assert prep.status_code == 200
            preprocess_id = prep.json()["preprocessId"]

            # Missing detectionId -> 404 DETECTION_NOT_FOUND
            r_bad_det = client.post(
                "/api/v1/surveys",
                headers={"Idempotency-Key": f"bad-det-{uuid.uuid4()}"},
                json={
                    "uploadId": upload_id,
                    "roi": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0},
                    "hardCoralConfirmed": True,
                    "detectionId": str(uuid.uuid4()),
                },
            )
            assert r_bad_det.status_code == 404
            assert r_bad_det.json()["error"]["code"] == "DETECTION_NOT_FOUND"

            # Full survey with preprocessing + XAI + morphology taxonomy
            resp = client.post(
                "/api/v1/surveys",
                headers={"Idempotency-Key": f"full-v03-{uuid.uuid4()}"},
                json={
                    "uploadId": upload_id,
                    "roi": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0},
                    "hardCoralConfirmed": True,
                    "preprocessingId": preprocess_id,
                    "enableXai": True,
                    "enableTaxonomy": True,
                },
            )
            assert resp.status_code == 201, resp.text
            rec = resp.json()
            assert rec["ruleVersion"] == "evidence-v2"
            assert rec["health"]["rawLabel"] == "CORAL_BL"
            assert rec["preprocessing"]["preprocessId"] == preprocess_id
            assert rec["preprocessing"]["appliedToClassifier"] is False
            assert rec["xai"]["method"] == "gradient_weighted_attention_rollout"
            assert rec["xai"]["targetClass"] == "CORAL_BL"
            assert rec["xai"]["gridSize"] == [14, 14]
            assert rec["taxonomy"]["level"] == "morphology"
            assert rec["taxonomy"]["predictedClass"] in {
                "branching",
                "massive_meandering",
                "other_coral",
                "table_acropora",
            }

            # Fetch saved XAI heatmap artifact
            hm = client.get(rec["xai"]["heatmapUrl"])
            assert hm.status_code == 200
            assert hm.headers["x-content-type-options"] == "nosniff"
            hm_im = Image.open(BytesIO(hm.content))
            assert hm_im.size == (224, 224)

            # Fetch persisted survey record and PDF report without rerunning inference
            fetched = client.get(f"/api/v1/surveys/{rec['id']}")
            assert fetched.status_code == 200
            assert fetched.json()["xai"]["heatmapUrl"] == rec["xai"]["heatmapUrl"]
            assert fetched.json()["taxonomy"]["predictedClass"] == rec["taxonomy"]["predictedClass"]

            pdf = client.get(f"/api/v1/surveys/{rec['id']}/report.pdf")
            assert pdf.status_code == 200
            assert pdf.headers["content-type"] == "application/pdf"
            assert pdf.content.startswith(b"%PDF-")
            assert len(pdf.content) > 3000
    finally:
        get_engine().dispose()


def test_enable_xai_when_disabled_returns_503(tmp_path: Path) -> None:
    db_url = f"sqlite+pysqlite:///{tmp_path / 'xai_disabled.sqlite3'}"
    settings = Settings(
        app_env="test",
        database_url=db_url,
        data_dir=tmp_path / "artifacts",
        hf_home=HF_CACHE,
        model_offline=True,
        skip_model_load=True,
        enable_vit_xai=False,
        jwt_secret=SecretStr(TEST_JWT_SECRET),
    )
    configure_db(db_url)
    Base.metadata.create_all(bind=get_engine())
    try:
        app = create_app(settings_override=settings, load_model_on_startup=False)
        app.state.vision._status = "ready"
        app.state.vision._model = object()
        app.state.vision._processor = object()
        with TestClient(app) as client:
            authenticate_client(client)
            buf = BytesIO()
            Image.new("RGB", (128, 128), (100, 120, 130)).save(buf, format="PNG")
            up = client.post(
                "/api/v1/uploads",
                files={"image": ("c.png", buf.getvalue(), "image/png")},
            )
            upload_id = up.json()["uploadId"]
            r = client.post(
                "/api/v1/surveys",
                headers={"Idempotency-Key": f"xai-off-{uuid.uuid4()}"},
                json={
                    "uploadId": upload_id,
                    "roi": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0},
                    "hardCoralConfirmed": True,
                    "enableXai": True,
                },
            )
            assert r.status_code == 503
            assert r.json()["error"]["code"] == "VIT_XAI_DISABLED"
    finally:
        get_engine().dispose()
