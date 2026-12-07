"""Milestone M6 / Phase 8 comprehensive end-to-end acceptance & regression suite (R7)."""
from __future__ import annotations

import datetime as dt
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sqlite3
import sys
import uuid

from alembic import command
from alembic.config import Config as AlembicConfig
from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
from PIL import Image
from pydantic import SecretStr
import pytest
import shap
from safetensors.torch import load_file as safetensors_load_file
import torch
import xgboost as xgb

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config import Settings, reset_settings_cache  # noqa: E402
from app.db import Base, configure_db, get_engine  # noqa: E402
from app.main import create_app  # noqa: E402
from app.services.climate import ALLOWLISTED_STATIONS, parse_noaa_station_text  # noqa: E402
from app.services.evidence import RULE_VERSION  # noqa: E402
from app.services.sst_forecast import SstLstmNet as ServiceSstLstmNet  # noqa: E402
from tests.conftest import TEST_JWT_SECRET, authenticate_client  # noqa: E402
from experiments.v03.lstm_sst import (  # noqa: E402
    LOOKBACK_DAYS,
    STATION_IDS,
    build_partition_windows,
    compute_chronological_splits,
    fit_train_scaler,
    rows_to_daily_calendar_df,
)

HF_CACHE = REPO_ROOT / "models" / "hf-cache"
D1_HEALTHY = REPO_ROOT / "artifacts" / "samples" / "CORAL" / "FFS-B013_2019_15_1024.PNG"
D1_BLEACHED = REPO_ROOT / "artifacts" / "samples" / "CORAL_BL" / "FFS-B012_2019_41_703.PNG"
DEMO_SCENE = REPO_ROOT / "artifacts" / "samples" / "coralscapes_demo_site23.png"
LSTM_MODEL_DIR = REPO_ROOT / "models" / "v03" / "lstm"
LSTM_ART_DIR = REPO_ROOT / "artifacts" / "v03" / "lstm"
XGB_MODEL_DIR = REPO_ROOT / "models" / "v03" / "xgboost"
XGB_ART_DIR = REPO_ROOT / "artifacts" / "v03" / "xgboost"
TAX_WEIGHTS = (
    REPO_ROOT / "models" / "v03" / "taxonomy" / "efficientnetv2s_coral_morphology.safetensors"
)
NOAA_RAW_LAKSHADWEEP = (
    REPO_ROOT
    / "artifacts"
    / "noaa"
    / "dbed6d982c1fa42b6e50929743d81c0c279221b740c20df4b4c2bbeaa8375d36.txt"
)


def _has_all_real_v03_models() -> bool:
    return (
        (HF_CACHE / "hub" / "models--NMFS-OSI--noaa-esd-coral-bleaching-vit-classifier-v1").is_dir()
        and (HF_CACHE / "hub" / "models--EPFL-ECEO--segformer-b2-finetuned-coralscapes-1024-1024").is_dir()
        and (HF_CACHE / "hub" / "models--facebook--sam2.1-hiera-tiny").is_dir()
        and (LSTM_MODEL_DIR / "model.safetensors").is_file()
        and (XGB_MODEL_DIR / "model.ubj").is_file()
        and TAX_WEIGHTS.is_file()
        and D1_BLEACHED.is_file()
        and D1_HEALTHY.is_file()
        and DEMO_SCENE.is_file()
    )


def _seed_noaa_region_from_raw(
    client: TestClient,
    db_path: Path,
    raw_path: Path,
    region_id: str,
    *,
    tail_rows: int = 120,
) -> None:
    """Populate SQLite DB directly via SQLAlchemy session with parsed real NOAA raw text."""
    from app.db import get_session_factory
    from app.models import Artifact, ClimateRowRecord, ClimateSnapshot, Region

    raw_bytes = raw_path.read_bytes()
    raw_sha = hashlib.sha256(raw_bytes).hexdigest()
    parsed = parse_noaa_station_text(raw_bytes.decode("utf-8"))
    now = dt.datetime.now(dt.timezone.utc)
    meta = ALLOWLISTED_STATIONS[region_id]

    with get_session_factory()() as db:
        reg = db.get(Region, region_id)
        if reg is None:
            reg = Region(
                id=region_id,
                name=meta["name"],
                lat=parsed.lat,
                lon=parsed.lon,
                source_url=meta["url"],
                updated_at=now,
            )
            db.add(reg)
        else:
            reg.lat = parsed.lat
            reg.lon = parsed.lon
            reg.updated_at = now

        art_id = uuid.uuid4()
        art = Artifact(
            id=art_id,
            kind="noaa_raw",
            relative_path=f"noaa/{region_id}/{art_id}.txt",
            content_type="text/plain",
            sha256=raw_sha,
            bytes=len(raw_bytes),
            created_at=now,
        )
        db.add(art)
        db.flush()

        rows = parsed.rows
        snap = ClimateSnapshot(
            id=uuid.uuid4(),
            region_id=region_id,
            raw_sha256=raw_sha,
            fetched_at=now,
            raw_artifact_id=art.id,
            parser_version="noaa-crw-v1",
            latest_observation_date=parsed.latest_observation_date,
        )
        db.add(snap)
        db.flush()

        # Insert last N rows for fast test seeding
        for r in rows[-tail_rows:]:
            row_date = r["date"] if isinstance(r["date"], dt.date) else dt.date.fromisoformat(r["date"])
            db.add(
                ClimateRowRecord(
                    snapshot_id=snap.id,
                    date=row_date,
                    sst_min_c=r["sst_min_c"],
                    sst_max_c=r["sst_max_c"],
                    sst_c=r["sst_c"],
                    anomaly_c=r["anomaly_c"],
                    hotspot_c=r["hotspot_c"],
                    dhw_c_weeks=r["dhw_c_weeks"],
                    alert_code=r["alert_code"],
                )
            )
        db.commit()


# ---------------------------------------------------------------------------
# 1. Capability isolation, offline degraded modes, and ErrorEnvelope contract
# ---------------------------------------------------------------------------


def test_phase8_capability_isolation_and_error_envelopes(tmp_path: Path) -> None:
    """Verify disabled/blocked v0.3 modules do not crash or degrade core health and emit ErrorEnvelope."""
    db_url = f"sqlite+pysqlite:///{tmp_path / 'p8_iso.sqlite3'}"
    settings = Settings(
        app_env="test",
        database_url=db_url,
        data_dir=tmp_path / "artifacts",
        hf_home=tmp_path / "empty_hf",
        lstm_model_dir=tmp_path / "missing_lstm",
        lstm_artifact_dir=tmp_path / "missing_lstm_art",
        xgboost_model_dir=tmp_path / "missing_xgb",
        xgboost_artifact_dir=tmp_path / "missing_xgb_art",
        taxonomy_weights_path=tmp_path / "missing_tax.safetensors",
        model_offline=True,
        skip_model_load=True,
        enable_preprocessing=True,
        enable_sam2_segmentation=False,
        enable_sst_forecast=False,
        enable_bleaching_risk_model=False,
        enable_coral_detection=False,
        enable_species_taxonomy=False,
        enable_vit_xai=False,
        enable_copernicus=False,
        jwt_secret=SecretStr(TEST_JWT_SECRET),
    )
    configure_db(db_url)
    Base.metadata.create_all(bind=get_engine())
    try:
        app = create_app(settings_override=settings, load_model_on_startup=True)
        with TestClient(app) as client:
            authenticate_client(client)
            health = client.get("/api/v1/health")
            assert health.status_code == 200
            h_body = health.json()
            assert h_body["status"] == "degraded"  # M1 skipped -> degraded, not crashed
            caps = client.get("/api/v1/capabilities").json()["capabilities"]
            assert h_body["capabilities"] == caps
            assert caps["coral_detection"]["status"] == "disabled"
            assert caps["copernicus_marine"]["status"] == "blocked"
            assert caps["copernicus_marine"]["errorCode"] == "CREDENTIALS_REQUIRED"

            # Disabled optional routes return 503 ErrorEnvelope
            fake_id = str(uuid.uuid4())
            for method, path, body, expected_code in [
                ("POST", f"/api/v1/uploads/{fake_id}/segment-sam2", {"points": [{"x": 0.5, "y": 0.5, "label": 1}]}, "SAM2_UNAVAILABLE"),
                ("GET", "/api/v1/regions/lakshadweep/forecast", None, "SST_FORECAST_DISABLED"),
                ("GET", "/api/v1/research/bleaching-risk/evaluation", None, "BLEACHING_RISK_DISABLED"),
                ("POST", f"/api/v1/uploads/{fake_id}/detect", {}, "DETECTION_UNAVAILABLE"),
                ("POST", f"/api/v1/uploads/{fake_id}/classify-taxonomy", {"roi": {"x": 0, "y": 0, "w": 1, "h": 1}, "hardCoralConfirmed": True}, "TAXONOMY_UNAVAILABLE"),
            ]:
                resp = client.request(method, path, json=body)
                assert resp.status_code == 503, f"{path}: {resp.text}"
                err = resp.json()["error"]
                assert err["code"] == expected_code
                assert err["requestId"]

            # 404 & 422 ErrorEnvelopes
            r404 = client.post(f"/api/v1/uploads/{fake_id}/preprocess", json={})
            assert r404.status_code == 404
            assert r404.json()["error"]["code"] == "UPLOAD_NOT_FOUND"

            future_day = (dt.datetime.now(dt.timezone.utc).date() + dt.timedelta(days=10)).isoformat()
            r422 = client.get(f"/api/v1/regions/lakshadweep/climate?as_of={future_day}")
            assert r422.status_code == 422
            assert r422.json()["error"]["code"] == "FUTURE_DATE_NOT_ALLOWED"
    finally:
        get_engine().dispose()


# ---------------------------------------------------------------------------
# 2. Data leakage, chronological splits, calendar reindexing & serialization
# ---------------------------------------------------------------------------


def test_phase8_leakage_splits_and_artifact_invariants() -> None:
    """Verify calendar-day reindexing, >=30d purge gaps, train-only scaling, and recorded audit splits."""
    # LSTM split & calendar reindexing checks
    start = dt.date(2022, 1, 1)
    gap_day = start + dt.timedelta(days=40)
    rows = []
    for i in range(800):
        d = start + dt.timedelta(days=i)
        if d == gap_day:
            continue
        rows.append(
            {
                "date": d,
                "sst_min_c": 27.5,
                "sst_max_c": 29.0,
                "sst_c": 28.2 + 0.5 * np.sin(2 * np.pi * i / 365.25),
                "anomaly_c": 0.2,
            }
        )
    df_daily = rows_to_daily_calendar_df(rows)
    assert pd.Timestamp(gap_day) in df_daily.index
    assert np.isnan(df_daily.loc[pd.Timestamp(gap_day), "sst_c"])

    splits = compute_chronological_splits(df_daily.index.min(), df_daily.index.max(), purge_days=35)
    assert (splits.val_start - splits.train_end).days - 1 >= 30
    assert (splits.test_start - splits.val_end).days - 1 >= 30

    tr_w = build_partition_windows(
        df_daily, station_id="lakshadweep", station_order=STATION_IDS,
        part_start=splits.train_start, part_end=splits.train_end,
    )
    te_w = build_partition_windows(
        df_daily, station_id="lakshadweep", station_order=STATION_IDS,
        part_start=splits.test_start, part_end=splits.test_end,
    )
    for anchor_str, tgt_strs in zip(tr_w.anchor_dates + te_w.anchor_dates, tr_w.target_dates + te_w.target_dates):
        anchor_d = dt.date.fromisoformat(anchor_str)
        assert not (anchor_d - dt.timedelta(days=LOOKBACK_DAYS - 1) <= gap_day <= anchor_d)
        assert gap_day.isoformat() not in tgt_strs

    scaler = fit_train_scaler(tr_w.x_raw)
    assert len(scaler["mean"]) == 4 and all(s > 0 for s in scaler["std"])

    # Verify real trained LSTM safetensors reload & summary invariants if present
    if (LSTM_MODEL_DIR / "model.safetensors").is_file() and (LSTM_ART_DIR / "evaluation_summary.json").is_file():
        cfg = json.loads((LSTM_MODEL_DIR / "config.json").read_text(encoding="utf-8"))
        net = ServiceSstLstmNet(
            input_dim=cfg["input_dim"],
            hidden_size=cfg["hidden_size"],
            num_layers=cfg["num_layers"],
            dropout=cfg["dropout"],
            num_horizons=len(cfg["horizons"]),
            predict_delta=cfg["predict_delta"],
        )
        net.load_state_dict(safetensors_load_file(str(LSTM_MODEL_DIR / "model.safetensors"), device="cpu"))
        net.eval()
        with torch.inference_mode():
            y = net(torch.zeros(1, cfg["lookback_days"], cfg["input_dim"]), torch.tensor([28.5]))
        assert y.shape == (1, len(cfg["horizons"]))
        assert torch.isfinite(y).all()

        lstm_eval = json.loads((LSTM_ART_DIR / "evaluation_summary.json").read_text(encoding="utf-8"))
        assert lstm_eval["splits"]["configured_purge_days"] >= 30
        assert lstm_eval["splits"]["purge_1_days"] >= 30
        assert lstm_eval["splits"]["purge_2_days"] >= 30

    # Verify XGBoost .ubj + SHAP additivity + site-disjoint evaluation
    if (XGB_MODEL_DIR / "model.ubj").is_file() and (XGB_ART_DIR / "eval_metrics.json").is_file():
        xgb_eval = json.loads((XGB_ART_DIR / "eval_metrics.json").read_text(encoding="utf-8"))
        assert xgb_eval["site_grouped_evaluation"]["site_holdout_80_20"]["site_overlap_count"] == 0
        assert xgb_eval["live_integration_gate"]["live_integration_allowed"] is False

        meta = json.loads((XGB_MODEL_DIR / "metadata.json").read_text(encoding="utf-8"))
        samples = json.loads((XGB_MODEL_DIR / "heldout_samples.json").read_text(encoding="utf-8"))
        booster = xgb.Booster()
        booster.load_model(str(XGB_MODEL_DIR / "model.ubj"))
        explainer = shap.TreeExplainer(booster)
        feat_names = meta["feature_names"]
        row_vec = np.array(
            [[np.nan if samples[0]["features"][f] is None else float(samples[0]["features"][f]) for f in feat_names]],
            dtype=np.float32,
        )
        margin = float(booster.predict(xgb.DMatrix(row_vec, feature_names=feat_names, missing=np.nan), output_margin=True)[0])
        sv = np.asarray(explainer.shap_values(row_vec), dtype=np.float64)[0]
        base = float(np.ravel(explainer.expected_value)[0])
        assert abs((base + float(sv.sum())) - margin) < 1e-4

    # Verify Detection & Taxonomy split integrity
    det_eval_path = REPO_ROOT / "artifacts" / "v03" / "detection" / "yolo11_coral_eval.json"
    if det_eval_path.is_file():
        det_eval = json.loads(det_eval_path.read_text(encoding="utf-8"))
        assert det_eval["feasibility_gate"]["enable_coral_detection"] is False
        assert det_eval["feasibility_gate"]["passed"] is False
    tax_eval_path = REPO_ROOT / "artifacts" / "v03" / "taxonomy" / "efficientnet_taxonomy_eval.json"
    if tax_eval_path.is_file():
        tax_eval = json.loads(tax_eval_path.read_text(encoding="utf-8"))
        assert tax_eval["feasibility_gate"]["enable_species_taxonomy"] is True
        assert tax_eval["feasibility_gate"]["passed"] is True
        assert "dive-site-disjoint" in tax_eval["dataset"].lower()


# ---------------------------------------------------------------------------
# 3. Alembic 0002 migration backward compatibility with v0.2.1 surveys
# ---------------------------------------------------------------------------


def test_phase8_alembic_0002_v021_backward_compat_and_pdf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Seed a v0.2.1 survey under 0001_initial_schema, upgrade to 0002_v03_extensions, read & PDF export."""
    db_file = tmp_path / "legacy_upgrade.sqlite3"
    db_url = f"sqlite+pysqlite:///{db_file}"
    monkeypatch.setenv("DATABASE_URL", db_url)
    reset_settings_cache()

    data_dir = tmp_path / "artifacts"
    (data_dir / "uploads").mkdir(parents=True, exist_ok=True)
    (data_dir / "crops").mkdir(parents=True, exist_ok=True)

    alembic_cfg = AlembicConfig(str(BACKEND_DIR / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(BACKEND_DIR / "alembic"))
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)

    # Upgrade only to 0001_initial_schema
    command.upgrade(alembic_cfg, "0001_initial_schema")

    # Insert a v0.2.1 survey record directly into SQLite
    up_art_id = uuid.uuid4()
    crop_art_id = uuid.uuid4()
    upload_id = uuid.uuid4()
    survey_id = uuid.uuid4()
    analysis_id = uuid.uuid4()
    now_iso = dt.datetime.now(dt.timezone.utc).isoformat()

    img_bytes = BytesIO()
    Image.new("RGB", (128, 128), (20, 120, 140)).save(img_bytes, format="PNG")
    raw_png = img_bytes.getvalue()
    sha = hashlib.sha256(raw_png).hexdigest()
    (data_dir / "uploads" / f"{upload_id}.png").write_bytes(raw_png)
    (data_dir / "crops" / f"{survey_id}.png").write_bytes(raw_png)

    conn = sqlite3.connect(db_file)
    try:
        conn.execute(
            "INSERT OR IGNORE INTO regions (id, name, lat, lon, source_url, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
            ("lakshadweep", "Lakshadweep, India", 10.325, 72.875, "https://www.coralreefwatch.noaa.gov/product/vs/data/lakshadweep.txt", now_iso),
        )
        for aid, kind, rel in [
            (up_art_id.hex, "upload_preview", f"uploads/{upload_id}.png"),
            (crop_art_id.hex, "survey_crop", f"crops/{survey_id}.png"),
        ]:
            conn.execute(
                "INSERT INTO artifacts (id, kind, relative_path, content_type, sha256, bytes, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (aid, kind, rel, "image/png", sha, len(raw_png), now_iso),
            )
        conn.execute(
            "INSERT INTO uploads (id, artifact_id, original_sha256, width, height, created_at, expires_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (upload_id.hex, up_art_id.hex, sha, 128, 128, now_iso, now_iso),
        )
        conn.execute(
            "INSERT INTO surveys (id, upload_id, crop_artifact_id, region_id, status, image_origin, roi, pairing_confirmed, created_at, notes, idempotency_key, request_hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                survey_id.hex, upload_id.hex, crop_art_id.hex, "lakshadweep", "partial",
                json.dumps({"provenance": "unknown"}),
                json.dumps({"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}),
                0, now_iso, "Legacy v0.2.1 survey", "legacy-idem-1", "a" * 64,
            ),
        )
        health_json = {
            "status": "complete",
            "rawLabel": "CORAL",
            "displayLabel": "Healthy hard coral",
            "scores": {"CORAL": 0.92, "CORAL_BL": 0.08},
            "reviewRequired": False,
            "threshold": 0.70,
            "modelId": "NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1",
            "revision": "678da240bd46d5a00d5d0f26cd5e4e129685ca71",
            "device": "cpu",
            "roi": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0},
            "roiMethod": "manual",
            "preprocessingVersion": "vit-224-v1",
            "runtimeVersion": "transformers-4.57.6",
            "elapsedMs": 100.0,
            "warnings": [],
        }
        conn.execute(
            "INSERT INTO analysis_results (id, survey_id, health, recommendations, warnings, rule_version, elapsed_ms) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (analysis_id.hex, survey_id.hex, json.dumps(health_json), json.dumps([]), json.dumps([]), "evidence-v2", 100.0),
        )
        conn.commit()
    finally:
        conn.close()

    # Upgrade to 0002_v03_extensions, verify downgrade -> upgrade preserves legacy row
    command.upgrade(alembic_cfg, "head")
    command.downgrade(alembic_cfg, "0001_initial_schema")
    command.upgrade(alembic_cfg, "head")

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
    configure_db(db_url)
    try:
        app = create_app(settings_override=settings, load_model_on_startup=False)
        with TestClient(app) as client:
            authenticate_client(
                client,
                email="admin@example.org",
                password="AdminPass123!",
                role="administrator",
            )
            r_get = client.get(f"/api/v1/surveys/{survey_id}")
            assert r_get.status_code == 200, r_get.text
            rec = r_get.json()
            assert rec["id"] == str(survey_id)
            assert rec["ruleVersion"] == "evidence-v2"
            assert rec["preprocessing"] is None
            assert rec["detection"] is None
            assert rec["taxonomy"] is None
            assert rec["xai"] is None
            assert rec["environmentalModels"] is None

            r_pdf = client.get(f"/api/v1/surveys/{survey_id}/report.pdf")
            assert r_pdf.status_code == 200
            assert r_pdf.content.startswith(b"%PDF-")
    finally:
        get_engine().dispose()
        monkeypatch.delenv("DATABASE_URL", raising=False)
        reset_settings_cache()


# ---------------------------------------------------------------------------
# 4. Full Offline E2E Workflow (All Gate-Passed v0.3 + v0.2.1 Modules Together)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not _has_all_real_v03_models() or not NOAA_RAW_LAKSHADWEEP.is_file(),
    reason="Real cached models, sample images, or cached NOAA raw file not present",
)
def test_phase8_full_offline_e2e_workflow(tmp_path: Path) -> None:
    """Execute complete offline v0.3 workflow: capabilities -> preprocess -> SAM2/SegFormer -> ROI -> ViT+XAI+Taxonomy -> LSTM+XGBoost -> PDF."""
    db_path = tmp_path / "p8_full.sqlite3"
    db_url = f"sqlite+pysqlite:///{db_path}"
    data_dir = tmp_path / "artifacts"

    settings = Settings(
        app_env="test",
        database_url=db_url,
        data_dir=data_dir,
        hf_home=HF_CACHE,
        lstm_model_dir=LSTM_MODEL_DIR,
        lstm_artifact_dir=LSTM_ART_DIR,
        xgboost_model_dir=XGB_MODEL_DIR,
        xgboost_artifact_dir=XGB_ART_DIR,
        taxonomy_weights_path=TAX_WEIGHTS,
        model_offline=True,
        skip_model_load=False,
        enable_segmentation=True,
        enable_preprocessing=True,
        enable_sam2_segmentation=True,
        enable_sst_forecast=True,
        enable_bleaching_risk_model=True,
        enable_coral_detection=False,
        enable_species_taxonomy=True,
        enable_vit_xai=True,
        enable_copernicus=False,
        jwt_secret=SecretStr(TEST_JWT_SECRET),
    )
    configure_db(db_url)
    Base.metadata.create_all(bind=get_engine())
    try:
        app = create_app(settings_override=settings, load_model_on_startup=True)
        with TestClient(app) as client:
            authenticate_client(client)
            _seed_noaa_region_from_raw(client, db_path, NOAA_RAW_LAKSHADWEEP, "lakshadweep", tail_rows=120)
            _seed_noaa_region_from_raw(client, db_path, NOAA_RAW_LAKSHADWEEP, "gulf_of_kutch", tail_rows=30)

            # 1. Health & Capabilities
            h = client.get("/api/v1/health").json()
            assert h["status"] == "ok"
            caps = client.get("/api/v1/capabilities").json()["capabilities"]
            assert caps["bleaching_classifier"]["status"] == "ready"
            assert caps["semantic_segmentation"]["status"] == "ready"
            assert caps["underwater_preprocessing"]["status"] == "ready"
            assert caps["sam2_segmentation"]["status"] == "ready"
            assert caps["sst_forecast"]["status"] == "ready"
            assert caps["species_taxonomy"]["status"] == "ready"
            assert caps["vit_xai"]["status"] == "ready"
            assert caps["bleaching_risk_xgboost"]["status"] == "experimental"
            assert caps["bleaching_risk_xgboost"]["liveIntegrated"] is False
            assert caps["coral_detection"]["status"] == "disabled"
            assert caps["copernicus_marine"]["status"] == "blocked"

            # 2. Upload coral image
            orig_bytes = DEMO_SCENE.read_bytes()
            up = client.post(
                "/api/v1/uploads",
                files={"image": ("coralscapes_demo_site23.png", orig_bytes, "image/png")},
            )
            assert up.status_code == 201
            up_body = up.json()
            upload_id = up_body["uploadId"]
            orig_preview = client.get(up_body["previewUrl"]).content

            # 3. OpenCV Preprocess + Reset/Compare + Original Preservation
            prep_gw = client.post(
                f"/api/v1/uploads/{upload_id}/preprocess",
                json={"whiteBalance": "gray_world", "claheEnabled": True, "claheClipLimit": 2.0, "denoiseMethod": "bilateral"},
            )
            assert prep_gw.status_code == 200
            prep_body = prep_gw.json()
            assert prep_body["appliedToClassifier"] is False
            assert client.get(prep_body["previewUrl"]).status_code == 200

            # Reset config (none/none/1.0)
            prep_reset = client.post(
                f"/api/v1/uploads/{upload_id}/preprocess",
                json={"whiteBalance": "none", "claheEnabled": False, "contrastAlpha": 1.0, "denoiseMethod": "none"},
            )
            assert prep_reset.status_code == 200
            # Original upload preview artifact bytes strictly unmutated
            assert client.get(up_body["previewUrl"]).content == orig_preview

            # 4. SegFormer & SAM2 promptable segmentation
            seg = client.post(f"/api/v1/uploads/{upload_id}/segment")
            assert seg.status_code == 200
            seg_body = seg.json()
            assert seg_body["width"] == up_body["width"]
            assert seg_body["height"] == up_body["height"]

            sam2 = client.post(
                f"/api/v1/uploads/{upload_id}/segment-sam2",
                json={"points": [{"x": 0.5, "y": 0.5, "label": 1}], "box": {"x": 0.25, "y": 0.25, "w": 0.5, "h": 0.5}},
            )
            assert sam2.status_code == 200, sam2.text
            sam2_body = sam2.json()
            sam2_mask = Image.open(BytesIO(client.get(sam2_body["maskUrl"]).content))
            assert sam2_mask.size == (up_body["width"], up_body["height"])

            # 5. Manual hardCoralConfirmed=true gate enforced even with SAM2/SegFormer
            r_unconfirmed = client.post(
                "/api/v1/surveys",
                headers={"Idempotency-Key": f"p8-unconf-{uuid.uuid4()}"},
                json={
                    "uploadId": upload_id,
                    "roi": {"x": 0.25, "y": 0.25, "w": 0.5, "h": 0.5},
                    "roiMethod": "segmentation_assisted",
                    "hardCoralConfirmed": False,
                    "sam2SegmentationId": sam2_body["segmentationId"],
                },
            )
            assert r_unconfirmed.status_code == 422

            # 6. Create full v0.3 survey (preprocessing + SAM2 + XAI + Taxonomy + NOAA context)
            r_survey = client.post(
                "/api/v1/surveys",
                headers={"Idempotency-Key": f"p8-full-{uuid.uuid4()}"},
                json={
                    "uploadId": upload_id,
                    "roi": {"x": 0.25, "y": 0.25, "w": 0.5, "h": 0.5},
                    "roiMethod": "segmentation_assisted",
                    "hardCoralConfirmed": True,
                    "imageOrigin": {"provenance": "unknown"},
                    "environmentRegionId": "lakshadweep",
                    "pairingConfirmed": False,
                    "preprocessingId": prep_body["preprocessId"],
                    "sam2SegmentationId": sam2_body["segmentationId"],
                    "enableXai": True,
                    "enableTaxonomy": True,
                },
            )
            assert r_survey.status_code == 201, r_survey.text
            rec = r_survey.json()
            assert rec["ruleVersion"] == RULE_VERSION == "evidence-v2"
            assert rec["pairingStatus"] == "unpaired"
            assert "reefHealthScore" not in rec
            assert "unifiedScore" not in rec
            assert rec["preprocessing"]["appliedToClassifier"] is False
            assert rec["segmentation"]["modelId"] == "facebook/sam2.1-hiera-tiny"
            assert rec["xai"]["gridSize"] == [14, 14]
            assert rec["taxonomy"]["level"] == "morphology"
            assert rec["environmentalModels"] is None  # XGBoost never blended into live survey

            # 7. Real LSTM forecast on seeded NOAA region (>=60d ready) and unseeded region (<60d insufficient_history)
            fc = client.get("/api/v1/regions/lakshadweep/forecast")
            assert fc.status_code == 200, fc.text
            fc_body = fc.json()
            assert fc_body["status"] == "ready"
            assert [f["horizonDays"] for f in fc_body["forecasts"]] == [7, 14, 30]
            assert all(15.0 <= f["predictedSstC"] <= 40.0 for f in fc_body["forecasts"])

            fc_short = client.get("/api/v1/regions/gulf_of_kutch/forecast")
            assert fc_short.status_code == 200, fc_short.text
            fc_short_body = fc_short.json()
            assert fc_short_body["status"] == "insufficient_history"
            assert fc_short_body["validConsecutiveDays"] == 30
            assert fc_short_body["forecasts"] == []

            fc_unavail = client.get("/api/v1/regions/gulf_of_mannar/forecast")
            assert fc_unavail.status_code == 200, fc_unavail.text
            assert fc_unavail.json()["status"] == "unavailable"

            # 8. Real XGBoost + TreeExplainer SHAP research module
            xgb_eval = client.get("/api/v1/research/bleaching-risk/evaluation").json()
            assert xgb_eval["liveIntegrationAllowed"] is False
            sample_id = xgb_eval["heldoutSamples"][0]["sampleId"]
            xgb_exp = client.post(
                "/api/v1/research/bleaching-risk/explain",
                json={"sampleId": sample_id},
            )
            assert xgb_exp.status_code == 200
            assert xgb_exp.json()["additivityError"] < 1e-4

            # 9. PDF report renders cleanly without rerunning inference
            pdf = client.get(f"/api/v1/surveys/{rec['id']}/report.pdf")
            assert pdf.status_code == 200
            assert pdf.content.startswith(b"%PDF-")
            assert len(pdf.content) > 4000
    finally:
        get_engine().dispose()
