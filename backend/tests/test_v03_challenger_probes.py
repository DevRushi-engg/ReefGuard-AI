"""Gate 2 adversarial, boundary, differential, and compatibility probes for ReefGuard AI v0.3."""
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
from alembic.config import Config
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
from pydantic import SecretStr
import pytest
import shap
import xgboost as xgb

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.api.forecast import _get_forecast_service  # noqa: E402
from app.config import Settings, reset_settings_cache  # noqa: E402
from app.db import Base, configure_db, get_engine, get_session_factory  # noqa: E402
from app.exceptions import AppError  # noqa: E402
from app.main import create_app  # noqa: E402
from app.models import Artifact, ClimateRowRecord, ClimateSnapshot, Upload  # noqa: E402
from app.schemas.bleaching_risk import BleachingRiskExplainRequest  # noqa: E402
from app.services.bleaching_risk import BleachingRiskService  # noqa: E402
from app.services.coral_detection import CoralDetectorService  # noqa: E402
from app.services.evidence import RULE_VERSION  # noqa: E402
from app.services.storage import resolve_artifact_path  # noqa: E402
from app.services.vision import InferenceOutput  # noqa: E402
from tests.conftest import TEST_JWT_SECRET, authenticate_client  # noqa: E402
from experiments.v03.lstm_sst import (  # noqa: E402
    HORIZONS,
    LOOKBACK_DAYS,
    SCALED_FEATURES,
    STATION_IDS,
    build_partition_windows,
    rows_to_daily_calendar_df,
)

HF_CACHE = REPO_ROOT / "models" / "hf-cache"
D1_HEALTHY = REPO_ROOT / "artifacts" / "samples" / "CORAL" / "FFS-B013_2019_15_1024.PNG"
D1_BLEACHED = REPO_ROOT / "artifacts" / "samples" / "CORAL_BL" / "FFS-B012_2019_41_703.PNG"
SAM2_CACHE_DIR = HF_CACHE / "hub" / "models--facebook--sam2.1-hiera-tiny"
SAM2_REVISION = "de431c4043854a71d8101e17995dfe596bf101a5"
M1_CACHE_DIR = (
    HF_CACHE / "hub" / "models--NMFS-OSI--noaa-esd-coral-bleaching-vit-classifier-v1"
)
REAL_TAX_WEIGHTS = (
    REPO_ROOT / "models" / "v03" / "taxonomy" / "efficientnetv2s_coral_morphology.safetensors"
)
REAL_LSTM_DIR = REPO_ROOT / "models" / "v03" / "lstm"
REAL_LSTM_ART_DIR = REPO_ROOT / "artifacts" / "v03" / "lstm"
REAL_XGB_DIR = REPO_ROOT / "models" / "v03" / "xgboost"
REAL_XGB_ART_DIR = REPO_ROOT / "artifacts" / "v03" / "xgboost"


def _make_png_bytes(width: int = 160, height: int = 120, color: tuple[int, int, int] = (20, 120, 140)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. Preprocessing & SAM2 Boundary, Cross-Upload Mismatch & SHA-256 Probes
# ---------------------------------------------------------------------------


def test_preprocessing_and_sam2_boundary_cross_upload_and_sha_invariance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not SAM2_CACHE_DIR.is_dir() or not D1_HEALTHY.is_file():
        pytest.skip("Cached SAM2.1 weights or D1 healthy sample not present")

    db_url = f"sqlite+pysqlite:///{tmp_path / 'probe_p1.sqlite3'}"
    data_dir = tmp_path / "artifacts"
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
        enable_preprocessing=True,
        enable_species_taxonomy=False,
        enable_vit_xai=False,
        jwt_secret=SecretStr(TEST_JWT_SECRET),
    )
    configure_db(db_url)
    Base.metadata.create_all(bind=get_engine())
    try:
        app = create_app(settings_override=settings, load_model_on_startup=False)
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
                scores={"CORAL": 0.91, "CORAL_BL": 0.09},
                review_required=False,
                threshold=0.70,
                model_id=vision.model_id,
                revision=vision.revision,
                device="cpu",
                preprocessing_version="vit-rgb-224-v1",
                runtime_version="torch-test;transformers-test",
                elapsed_ms=5.0,
                warnings=[],
            )

        monkeypatch.setattr(vision, "predict", _stub_predict)

        with TestClient(app) as client:
            authenticate_client(client)
            raw_bytes = D1_HEALTHY.read_bytes()
            expected_raw_sha = hashlib.sha256(raw_bytes).hexdigest()

            up1 = client.post("/api/v1/uploads", files={"image": ("c1.png", raw_bytes, "image/png")}).json()
            up2 = client.post("/api/v1/uploads", files={"image": ("c2.png", _make_png_bytes(140, 140), "image/png")}).json()
            u1_id, u2_id = up1["uploadId"], up2["uploadId"]

            art1_bytes_before = client.get(up1["previewUrl"]).content
            art1_sha_before = hashlib.sha256(art1_bytes_before).hexdigest()
            with get_session_factory()() as db:
                row1 = db.get(Upload, uuid.UUID(u1_id))
                assert row1 is not None and row1.artifact is not None
                disk_path1 = resolve_artifact_path(data_dir, row1.artifact.relative_path)
                disk_sha_before = hashlib.sha256(disk_path1.read_bytes()).hexdigest()
                assert row1.original_sha256 == expected_raw_sha

            # Invalid extreme / NaN / inf / out-of-range coordinates on /segment-sam2
            invalid_sam2_payloads = [
                b'{"points":[{"x":NaN,"y":0.5,"label":1}]}',
                b'{"points":[{"x":Infinity,"y":0.5,"label":1}]}',
                b'{"points":[{"x":-Infinity,"y":0.5,"label":1}]}',
                b'{"points":[{"x":-0.0001,"y":0.5,"label":1}]}',
                b'{"points":[{"x":1.0001,"y":0.5,"label":1}]}',
                b'{"points":[{"x":0.5,"y":-1e-6,"label":1}]}',
                b'{"points":[{"x":0.5,"y":1.00001,"label":0}]}',
                b'{"points":[{"x":0.5,"y":0.5,"label":2}]}',
                b'{"box":{"x":1.0,"y":0.0,"w":0.1,"h":0.1}}',
                b'{"box":{"x":0.7,"y":0.0,"w":0.4,"h":0.4}}',
                b'{"box":{"x":0.1,"y":0.1,"w":0.0,"h":0.5}}',
                json.dumps({"points": [{"x": 0.5, "y": 0.5, "label": 1}] * 17}).encode(),
            ]
            for raw in invalid_sam2_payloads:
                r_bad = client.post(
                    f"/api/v1/uploads/{u1_id}/segment-sam2",
                    content=raw,
                    headers={"Content-Type": "application/json"},
                )
                assert r_bad.status_code == 422, (raw, r_bad.text)
                assert r_bad.json()["error"]["code"] == "VALIDATION_ERROR"

            # Valid exact [0, 1] boundary coordinates and sub-pixel box
            r_bpts = client.post(
                f"/api/v1/uploads/{u1_id}/segment-sam2",
                json={"points": [{"x": 0.0, "y": 0.0, "label": 1}, {"x": 1.0, "y": 1.0, "label": 0}]},
            )
            assert r_bpts.status_code == 200, r_bpts.text

            r_bbox = client.post(
                f"/api/v1/uploads/{u1_id}/segment-sam2",
                json={"box": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}},
            )
            assert r_bbox.status_code == 200, r_bbox.text
            sam_id = r_bbox.json()["segmentationId"]

            r_subpx = client.post(
                f"/api/v1/uploads/{u1_id}/segment-sam2",
                json={"box": {"x": 0.999999, "y": 0.999999, "w": 1e-6, "h": 1e-6}},
            )
            assert r_subpx.status_code == 200, r_subpx.text

            # Invalid PreprocessConfig bounds
            for bad_prep in (
                b'{"claheClipLimit":NaN}',
                b'{"contrastAlpha":Infinity}',
                b'{"claheClipLimit":0.4}',
                b'{"claheClipLimit":4.1}',
                b'{"claheTileGridSize":3}',
                b'{"contrastAlpha":1.5}',
                b'{"denoiseStrength":16}',
            ):
                rp = client.post(
                    f"/api/v1/uploads/{u1_id}/preprocess",
                    content=bad_prep,
                    headers={"Content-Type": "application/json"},
                )
                assert rp.status_code == 422

            # Run preprocessing twice with distinct settings; original upload & disk PNG must remain byte-for-byte unchanged
            p1 = client.post(
                f"/api/v1/uploads/{u1_id}/preprocess",
                json={"whiteBalance": "shades_of_gray", "claheClipLimit": 4.0, "contrastAlpha": 1.4, "denoiseMethod": "gaussian", "denoiseStrength": 15},
            )
            assert p1.status_code == 200, p1.text
            prep_id = p1.json()["preprocessId"]

            art1_sha_after = hashlib.sha256(client.get(up1["previewUrl"]).content).hexdigest()
            assert art1_sha_after == art1_sha_before
            assert hashlib.sha256(disk_path1.read_bytes()).hexdigest() == disk_sha_before
            with get_session_factory()() as db:
                row1_after = db.get(Upload, uuid.UUID(u1_id))
                assert row1_after is not None
                assert row1_after.original_sha256 == expected_raw_sha

            # Cross-upload mismatch on POST /surveys for both preprocessingId and sam2SegmentationId
            r_prep_mm = client.post(
                "/api/v1/surveys",
                headers={"Idempotency-Key": f"prep-mm-{uuid.uuid4()}"},
                json={
                    "uploadId": u2_id,
                    "roi": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0},
                    "hardCoralConfirmed": True,
                    "preprocessingId": prep_id,
                },
            )
            assert r_prep_mm.status_code == 422
            assert r_prep_mm.json()["error"]["code"] == "PREPROCESSING_UPLOAD_MISMATCH"

            r_sam_mm = client.post(
                "/api/v1/surveys",
                headers={"Idempotency-Key": f"sam-mm-{uuid.uuid4()}"},
                json={
                    "uploadId": u2_id,
                    "roi": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0},
                    "hardCoralConfirmed": True,
                    "sam2SegmentationId": sam_id,
                },
            )
            assert r_sam_mm.status_code == 422
            assert r_sam_mm.json()["error"]["code"] == "SEGMENTATION_UPLOAD_MISMATCH"

            # Expired upload rejected on POST /surveys even with valid prep/sam2 IDs
            with get_session_factory()() as db:
                row1_exp = db.get(Upload, uuid.UUID(u1_id))
                assert row1_exp is not None
                row1_exp.expires_at = dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=1)
                db.commit()

            r_exp_survey = client.post(
                "/api/v1/surveys",
                headers={"Idempotency-Key": f"exp-surv-{uuid.uuid4()}"},
                json={
                    "uploadId": u1_id,
                    "roi": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0},
                    "hardCoralConfirmed": True,
                    "preprocessingId": prep_id,
                    "sam2SegmentationId": sam_id,
                },
            )
            assert r_exp_survey.status_code == 422
            assert r_exp_survey.json()["error"]["code"] == "UPLOAD_EXPIRED"
    finally:
        get_engine().dispose()


# ---------------------------------------------------------------------------
# 2. LSTM Leakage & Calendar-Gap (gap=5 days, <60 days, future as_of) Probes
# ---------------------------------------------------------------------------


def test_lstm_calendar_gap_5_days_differential_and_endpoint_rejection(
    isolated_env: Settings,
) -> None:
    # A. Experiment pipeline differential check: 5-day gap never shifts indices or interpolates
    start = dt.date(2025, 1, 1)
    full_rows = []
    for i in range(150):
        d = start + dt.timedelta(days=i)
        val = 28.0 + 0.02 * i
        full_rows.append(
            {"date": d, "sst_c": val, "anomaly_c": 0.25, "sst_min_c": val - 0.5, "sst_max_c": val + 0.5}
        )
    gap_dates = {start + dt.timedelta(days=k) for k in range(70, 75)}  # 5-day missing gap
    gapped_rows = [r for r in full_rows if r["date"] not in gap_dates]

    df_full = rows_to_daily_calendar_df(full_rows)
    df_gap = rows_to_daily_calendar_df(gapped_rows)
    assert len(df_gap) == len(df_full) == 150
    for gd in gap_dates:
        assert np.isnan(df_gap.loc[np.datetime64(gd), "sst_c"])

    pw_full = build_partition_windows(
        df_full,
        station_id="lakshadweep",
        station_order=STATION_IDS,
        part_start=df_full.index.min(),
        part_end=df_full.index.max(),
    )
    pw_gap = build_partition_windows(
        df_gap,
        station_id="lakshadweep",
        station_order=STATION_IDS,
        part_start=df_gap.index.min(),
        part_end=df_gap.index.max(),
    )
    assert 0 < len(pw_gap.anchor_dates) < len(pw_full.anchor_dates)
    full_by_anchor = {a: idx for idx, a in enumerate(pw_full.anchor_dates)}
    for i, anchor in enumerate(pw_gap.anchor_dates):
        anchor_d = dt.date.fromisoformat(anchor)
        lb_start = anchor_d - dt.timedelta(days=LOOKBACK_DAYS - 1)
        for gd in gap_dates:
            assert not (lb_start <= gd <= anchor_d)
            assert gd.isoformat() not in pw_gap.target_dates[i]
        j = full_by_anchor[anchor]
        assert np.allclose(pw_gap.x_raw[i], pw_full.x_raw[j])
        assert np.allclose(pw_gap.y_target[i], pw_full.y_target[j])
        assert pw_gap.last_sst[i] == pw_full.last_sst[j]

    # B. Live endpoint checks with real trained bundle (5-day gap, 59 days < 60, future as_of)
    if not (REAL_LSTM_DIR / "model.safetensors").is_file():
        pytest.skip("Real trained LSTM bundle not present")

    _get_forecast_service.cache_clear()
    settings = isolated_env.model_copy(
        update={
            "enable_sst_forecast": True,
            "lstm_model_dir": REAL_LSTM_DIR,
            "lstm_artifact_dir": REAL_LSTM_ART_DIR,
        }
    )

    with get_session_factory()() as db:
        now = dt.datetime.now(dt.timezone.utc)
        for idx, (rid, span_days, skip_set) in enumerate(
            [
                ("lakshadweep", 85, {dt.date(2026, 1, 1) + dt.timedelta(days=k) for k in range(60, 65)}),  # 5-day gap leaving 20 tail days
                ("gulf_of_kutch", 59, set()),  # <60 days continuous
            ]
        ):
            art = Artifact(
                id=uuid.uuid4(),
                kind="noaa_raw",
                relative_path=f"noaa/{rid}/probe-{idx}.txt",
                content_type="text/plain",
                sha256="c" * 64,
                bytes=64,
                created_at=now,
            )
            db.add(art)
            db.flush()
            snap = ClimateSnapshot(
                id=uuid.uuid4(),
                region_id=rid,
                raw_sha256="d" * 64,
                fetched_at=now,
                raw_artifact_id=art.id,
                parser_version="noaa-crw-v1",
                latest_observation_date=dt.date(2026, 1, 1) + dt.timedelta(days=span_days - 1),
            )
            db.add(snap)
            db.flush()
            for day_i in range(span_days):
                d = dt.date(2026, 1, 1) + dt.timedelta(days=day_i)
                if d in skip_set:
                    continue
                db.add(
                    ClimateRowRecord(
                        snapshot_id=snap.id,
                        date=d,
                        sst_min_c=27.8,
                        sst_max_c=28.8,
                        sst_c=28.3,
                        anomaly_c=0.1,
                        hotspot_c=0.0,
                        dhw_c_weeks=0.0,
                        alert_code=0,
                    )
                )
        db.commit()

    app = create_app(settings_override=settings, load_model_on_startup=False)
    with TestClient(app) as client:
        authenticate_client(client)
        # Gap=5 days -> insufficient_history with validConsecutiveDays == 20 (no shift/extrapolation)
        r_gap = client.get("/api/v1/regions/lakshadweep/forecast")
        assert r_gap.status_code == 200
        d_gap = r_gap.json()
        assert d_gap["status"] == "insufficient_history"
        assert d_gap["validConsecutiveDays"] == 20
        assert d_gap["forecasts"] == []

        # 59 days (<60) -> insufficient_history with validConsecutiveDays == 59
        r_59 = client.get("/api/v1/regions/gulf_of_kutch/forecast")
        assert r_59.status_code == 200
        d_59 = r_59.json()
        assert d_59["status"] == "insufficient_history"
        assert d_59["validConsecutiveDays"] == 59
        assert d_59["forecasts"] == []

        # Future as_of -> 422 FUTURE_DATE_NOT_ALLOWED
        fut = (dt.datetime.now(dt.timezone.utc).date() + dt.timedelta(days=1)).isoformat()
        r_fut = client.get(f"/api/v1/regions/lakshadweep/forecast?as_of={fut}")
        assert r_fut.status_code == 422
        assert r_fut.json()["error"]["code"] == "FUTURE_DATE_NOT_ALLOWED"


# ---------------------------------------------------------------------------
# 3. XGBoost + SHAP Boundary Differential & Detector Security Probes
# ---------------------------------------------------------------------------


def test_xgboost_shap_boundary_differential_and_invalid_shapes(tmp_path: Path) -> None:
    if not (REAL_XGB_DIR / "model.ubj").is_file():
        pytest.skip("Trained XGBoost .ubj model not present")

    db_url = f"sqlite+pysqlite:///{tmp_path / 'xgb_probe.sqlite3'}"
    settings = Settings(
        app_env="test",
        database_url=db_url,
        data_dir=tmp_path / "artifacts",
        hf_home=HF_CACHE,
        model_offline=True,
        skip_model_load=True,
        enable_bleaching_risk_model=True,
        xgboost_model_dir=REAL_XGB_DIR,
        xgboost_artifact_dir=REAL_XGB_ART_DIR,
        jwt_secret=SecretStr(TEST_JWT_SECRET),
    )
    configure_db(db_url)
    Base.metadata.create_all(bind=get_engine())
    try:
        svc = BleachingRiskService(settings)
        meta = json.loads((REAL_XGB_DIR / "metadata.json").read_text(encoding="utf-8"))
        feature_names: list[str] = meta["feature_names"]

        # Differential check against raw xgb.Booster(.ubj) + shap.TreeExplainer
        booster = xgb.Booster()
        booster.load_model(str(REAL_XGB_DIR / "model.ubj"))
        explainer = shap.TreeExplainer(booster)

        boundary_cases = [
            {},  # all missing / NaN
            {
                "Date_Month": 1.0,
                "Depth_m": 0.0,
                "Latitude_Degrees": -90.0,
                "Longitude_Degrees": -180.0,
                "Temperature_Kelvin": 270.0,
                "ClimSST": 270.0,
                "SSTA": -5.0,
                "SSTA_DHW": 0.0,
                "TSA": -5.0,
                "TSA_DHW": 0.0,
                "Turbidity": 0.0,
            },
            {
                "Date_Month": 12.0,
                "Depth_m": 150.0,
                "Latitude_Degrees": 90.0,
                "Longitude_Degrees": 180.0,
                "Temperature_Kelvin": 310.0,
                "ClimSST": 305.0,
                "SSTA": 5.0,
                "SSTA_DHW": 30.0,
                "TSA": 5.0,
                "TSA_DHW": 30.0,
                "Turbidity": 5.0,
            },
        ]
        for feats in boundary_cases:
            resp = svc.explain(BleachingRiskExplainRequest(features=feats))
            vec = np.array(
                [[np.nan if feats.get(f) is None else float(feats[f]) for f in feature_names]],
                dtype=np.float32,
            )
            dmat = xgb.DMatrix(vec, feature_names=feature_names, missing=np.nan)
            raw_margin = float(booster.predict(dmat, output_margin=True)[0])
            raw_shap = np.asarray(explainer.shap_values(vec), dtype=np.float64)[0]
            raw_base = float(np.ravel(explainer.expected_value)[0])
            assert resp.additivity_error < 1e-4
            assert abs(resp.raw_margin - raw_margin) < 1e-5
            assert abs((raw_base + float(np.sum(raw_shap))) - raw_margin) < 1e-4

        app = create_app(settings_override=settings, load_model_on_startup=False)
        with TestClient(app) as client:
            authenticate_client(client)
            for raw in (
                b"{}",
                b'{"features":{"Depth_m":NaN}}',
                b'{"features":{"Depth_m":Infinity}}',
                b'{"features":[1,2,3]}',
                b'{"features":{"Depth_m":"bad"}}',
                b'{"features":{"Date_Month":0}}',
                b'{"features":{"Date_Month":13}}',
                b'{"features":{"Depth_m":-0.01}}',
                b'{"features":{"Depth_m":150.01}}',
                b'{"features":{"UnknownCol":1.0}}',
            ):
                r = client.post(
                    "/api/v1/research/bleaching-risk/explain",
                    content=raw,
                    headers={"Content-Type": "application/json"},
                )
                assert r.status_code == 422, (raw, r.text)
    finally:
        get_engine().dispose()


def test_detector_rejects_pt_even_with_sidecar_and_coco_json(
    tmp_path: Path,
    isolated_env: Settings,
) -> None:
    app = create_app(settings_override=isolated_env, load_model_on_startup=False)

    # .pt file with a valid-looking .json sidecar must STILL fail closed as DETECTION_UNSAFE_FORMAT
    pt_file = tmp_path / "sneaky.pt"
    pt_file.write_bytes(b"pickle-bytes")
    pt_file.with_suffix(".json").write_text(
        json.dumps({"classes": ["hard_coral"], "sha256": hashlib.sha256(b"pickle-bytes").hexdigest()})
    )
    det_pt = CoralDetectorService(
        isolated_env.model_copy(
            update={
                "skip_model_load": False,
                "enable_coral_detection": True,
                "detector_weights_path": pt_file,
            }
        ),
        app.state.vision,
    )
    det_pt.load()
    assert det_pt.is_ready is False
    assert det_pt.status == "failed"
    assert det_pt.error_code == "DETECTION_UNSAFE_FORMAT"


def test_detector_rejects_80_class_coco_onnx_graph_without_sidecar(
    tmp_path: Path,
    isolated_env: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(settings_override=isolated_env, load_model_on_startup=False)
    fake_onnx = tmp_path / "coco80_no_sidecar.onnx"
    fake_onnx.write_bytes(b"onnx-80-class-coco")

    class _FakeIO:
        def __init__(self, name: str, shape: list[int]) -> None:
            self.name = name
            self.shape = shape

    class _FakeCoco80Session:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def get_inputs(self):
            return [_FakeIO("images", [1, 3, 640, 640])]

        def get_outputs(self):
            return [_FakeIO("output0", [1, 84, 8400])]

        def run(self, _out, _feed):
            arr = np.zeros((1, 84, 1), dtype=np.float32)
            arr[0, 0:4, 0] = [320.0, 320.0, 200.0, 200.0]
            arr[0, 4 + 0, 0] = 0.95  # COCO class 0 (person)
            return [arr]

    monkeypatch.setattr("onnxruntime.InferenceSession", _FakeCoco80Session)
    det = CoralDetectorService(
        isolated_env.model_copy(
            update={
                "skip_model_load": False,
                "enable_coral_detection": True,
                "detector_weights_path": fake_onnx,
            }
        ),
        app.state.vision,
    )
    det.load()
    assert det.is_ready is False
    assert det.error_code == "DETECTION_GENERIC_COCO_PROHIBITED"


# ---------------------------------------------------------------------------
# 4. Taxonomy Confirmation / Low-Confidence & ViT XAI Probes
# ---------------------------------------------------------------------------


def test_taxonomy_refuses_unconfirmed_and_flags_low_confidence_and_vit_xai_distinct_and_fail_closed(
    tmp_path: Path,
) -> None:
    if not M1_CACHE_DIR.is_dir() or not REAL_TAX_WEIGHTS.is_file() or not D1_HEALTHY.is_file() or not D1_BLEACHED.is_file():
        pytest.skip("Cached M1 ViT weights, taxonomy weights, or D1 samples not present")

    # A. Disabled ViT XAI & Taxonomy fail closed
    db_off = f"sqlite+pysqlite:///{tmp_path / 'off.sqlite3'}"
    s_off = Settings(
        app_env="test",
        database_url=db_off,
        data_dir=tmp_path / "art_off",
        hf_home=HF_CACHE,
        model_offline=True,
        skip_model_load=True,
        enable_vit_xai=False,
        enable_species_taxonomy=False,
        jwt_secret=SecretStr(TEST_JWT_SECRET),
    )
    configure_db(db_off)
    Base.metadata.create_all(bind=get_engine())
    try:
        app_off = create_app(settings_override=s_off, load_model_on_startup=True)
        assert app_off.state.vit_xai.is_ready is False
        assert app_off.state.vit_xai.status == "disabled"
        assert app_off.state.vit_xai.error_code == "VIT_XAI_DISABLED"
        with pytest.raises(AppError) as exc_xai:
            app_off.state.vit_xai.compute_attribution_sync(
                Image.new("RGB", (224, 224), (10, 20, 30)),
                target_label="CORAL",
            )
        assert exc_xai.value.status_code == 503
        assert exc_xai.value.code == "VIT_XAI_DISABLED"

        with TestClient(app_off) as c_off:
            authenticate_client(c_off)
            up = c_off.post("/api/v1/uploads", files={"image": ("c.png", _make_png_bytes(160, 160), "image/png")}).json()
            r_tax_503 = c_off.post(
                f"/api/v1/uploads/{up['uploadId']}/classify-taxonomy",
                json={"roi": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}, "hardCoralConfirmed": True},
            )
            assert r_tax_503.status_code == 503
            assert r_tax_503.json()["error"]["code"] == "TAXONOMY_UNAVAILABLE"
    finally:
        get_engine().dispose()

    # B. Live Taxonomy + ViT XAI checks
    db_on = f"sqlite+pysqlite:///{tmp_path / 'on.sqlite3'}"
    s_on = Settings(
        app_env="test",
        database_url=db_on,
        data_dir=tmp_path / "art_on",
        hf_home=HF_CACHE,
        model_offline=True,
        skip_model_load=False,
        enable_segmentation=False,
        enable_sam2_segmentation=False,
        enable_species_taxonomy=True,
        taxonomy_weights_path=REAL_TAX_WEIGHTS,
        enable_vit_xai=True,
        jwt_secret=SecretStr(TEST_JWT_SECRET),
    )
    configure_db(db_on)
    Base.metadata.create_all(bind=get_engine())
    try:
        app_on = create_app(settings_override=s_on, load_model_on_startup=True)
        with TestClient(app_on) as client:
            authenticate_client(client)
            # Uniform noise seed=0 produces < 0.55 confidence -> reviewRequired=True / "Unresolved / low confidence"
            noise_arr = np.random.default_rng(0).integers(0, 256, (224, 224, 3), dtype=np.uint8)
            noise_buf = BytesIO()
            Image.fromarray(noise_arr, mode="RGB").save(noise_buf, format="PNG")
            up_noise = client.post(
                "/api/v1/uploads",
                files={"image": ("noise.png", noise_buf.getvalue(), "image/png")},
            ).json()

            # Unconfirmed image refused both on /classify-taxonomy and POST /surveys
            r_unconf_tax = client.post(
                f"/api/v1/uploads/{up_noise['uploadId']}/classify-taxonomy",
                json={"roi": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}, "hardCoralConfirmed": False},
            )
            assert r_unconf_tax.status_code == 422
            assert r_unconf_tax.json()["error"]["code"] == "HARD_CORAL_CONFIRMATION_REQUIRED"

            r_unconf_surv = client.post(
                "/api/v1/surveys",
                headers={"Idempotency-Key": f"unconf-tax-{uuid.uuid4()}"},
                json={
                    "uploadId": up_noise["uploadId"],
                    "roi": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0},
                    "hardCoralConfirmed": False,
                    "enableTaxonomy": True,
                },
            )
            assert r_unconf_surv.status_code == 422
            assert r_unconf_surv.json()["error"]["code"] == "HARD_CORAL_CONFIRMATION_REQUIRED"

            r_low_conf = client.post(
                f"/api/v1/uploads/{up_noise['uploadId']}/classify-taxonomy",
                json={"roi": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}, "hardCoralConfirmed": True},
            )
            assert r_low_conf.status_code == 200, r_low_conf.text
            body_low = r_low_conf.json()
            assert body_low["reviewRequired"] is True
            assert body_low["displayLabel"] == "Unresolved / low confidence"
            assert body_low["confidence"] < body_low["threshold"]

            # ViT XAI: CORAL vs CORAL_BL maps are distinct and leave M1 predictions/grads untouched
            vision = app_on.state.vision
            xai = app_on.state.vit_xai
            for sample_path in (D1_HEALTHY, D1_BLEACHED):
                img = Image.open(sample_path).convert("RGB")
                before = vision._predict_sync(img)
                attr_c = xai.compute_attribution_sync(img, target_label="CORAL")
                attr_b = xai.compute_attribution_sync(img, target_label="CORAL_BL")
                after = vision._predict_sync(img)
                assert before.scores == after.scores
                assert not vision._model.training
                for p in vision._model.parameters():
                    assert p.grad is None

                v0 = attr_c["grid"].flatten()
                v1 = attr_b["grid"].flatten()
                cos = float(np.dot(v0, v1) / (np.linalg.norm(v0) * np.linalg.norm(v1) + 1e-12))
                assert cos < 0.99
                assert float(np.mean(np.abs(v0 - v1))) > 0.0
    finally:
        get_engine().dispose()


# ---------------------------------------------------------------------------
# 5. Alembic 0002 + Full v0.2.1 Survey + PDF + evidence-v2 Invariance Probe
# ---------------------------------------------------------------------------


def test_alembic_0002_full_v021_survey_get_and_pdf_preserve_evidence_v2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "v021_compat.sqlite3"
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
    (data_dir / "noaa").mkdir(parents=True)
    png = _make_png_bytes(128, 128)
    sha = hashlib.sha256(png).hexdigest()
    up_art_id = uuid.uuid4()
    crop_art_id = uuid.uuid4()
    noaa_art_id = uuid.uuid4()
    up_id = uuid.uuid4()
    snap_id = uuid.uuid4()
    mv_id = uuid.uuid4()
    survey_id = uuid.uuid4()
    analysis_id = uuid.uuid4()
    (data_dir / "uploads" / f"{up_id}.png").write_bytes(png)
    (data_dir / "crops" / f"{survey_id}.png").write_bytes(png)
    (data_dir / "noaa" / "raw.txt").write_bytes(b"noaa")
    now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
    obs_str = dt.date(2026, 12, 1).isoformat()

    health_json = json.dumps(
        {
            "status": "complete",
            "rawLabel": "CORAL",
            "displayLabel": "Healthy hard coral",
            "scores": {"CORAL": 0.91, "CORAL_BL": 0.09},
            "reviewRequired": False,
            "threshold": 0.70,
            "modelId": "NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1",
            "revision": "678da240bd46d5a00d5d0f26cd5e4e129685ca71",
            "device": "cpu",
            "roi": {"x": 0.1, "y": 0.1, "w": 0.8, "h": 0.8},
            "roiMethod": "manual",
            "preprocessingVersion": "vit-rgb-224-v1",
            "runtimeVersion": "torch-2.15.0+cpu",
            "elapsedMs": 42.0,
            "errorCode": None,
            "warnings": [],
        }
    )
    climate_ev_json = json.dumps(
        {
            "pairingStatus": "unpaired",
            "temporalContext": "unpaired",
            "geographicalMatch": "unverified",
            "stationId": "lakshadweep",
            "stationName": "Lakshadweep, India",
            "status": "cached",
        }
    )
    recs_json = json.dumps(
        [{"ruleId": "visual_healthy_patch", "text": "Healthy patch", "evidence": ["CORAL"]}]
    )

    with sqlite3.connect(db_path) as conn:
        for aid, kind, rel in (
            (up_art_id, "upload_preview", f"uploads/{up_id}.png"),
            (crop_art_id, "survey_crop", f"crops/{survey_id}.png"),
            (noaa_art_id, "noaa_raw", "noaa/raw.txt"),
        ):
            conn.execute(
                "INSERT INTO artifacts (id, kind, relative_path, content_type, sha256, bytes, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (aid.hex, kind, rel, "image/png", sha, len(png), now_iso),
            )
        conn.execute(
            "INSERT INTO uploads (id, artifact_id, original_sha256, width, height, created_at, expires_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (up_id.hex, up_art_id.hex, sha, 128, 128, now_iso, now_iso),
        )
        conn.execute(
            "INSERT INTO climate_snapshots (id, region_id, raw_sha256, fetched_at, raw_artifact_id, parser_version, latest_observation_date) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (snap_id.hex, "lakshadweep", sha, now_iso, noaa_art_id.hex, "noaa-crw-v1", obs_str),
        )
        conn.execute(
            "INSERT INTO climate_rows (snapshot_id, date, sst_min_c, sst_max_c, sst_c, anomaly_c, hotspot_c, dhw_c_weeks, alert_code) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (snap_id.hex, obs_str, 28.0, 29.0, 28.5, 0.2, 0.0, 0.0, 0),
        )
        conn.execute(
            "INSERT INTO model_versions (id, model_id, revision, artifact_sha256, runtime_version, label_mapping, license, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                mv_id.hex,
                "NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1",
                "678da240bd46d5a00d5d0f26cd5e4e129685ca71",
                sha,
                "torch-2.15",
                '{"0":"CORAL","1":"CORAL_BL"}',
                "agpl-3.0",
                now_iso,
            ),
        )
        conn.execute(
            "INSERT INTO surveys (id, upload_id, crop_artifact_id, region_id, status, image_origin, roi, pairing_confirmed, created_at, notes, idempotency_key, request_hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                survey_id.hex,
                up_id.hex,
                crop_art_id.hex,
                "lakshadweep",
                "complete",
                '{"provenance":"unknown"}',
                '{"x":0.1,"y":0.1,"w":0.8,"h":0.8}',
                0,
                now_iso,
                "v0.2.1 full row",
                "k-v021-full",
                sha,
            ),
        )
        conn.execute(
            "INSERT INTO analysis_results (id, survey_id, model_version_id, health, climate_snapshot_id, climate_as_of, climate_evidence, segmentation, recommendations, warnings, rule_version, elapsed_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                analysis_id.hex,
                survey_id.hex,
                mv_id.hex,
                health_json,
                snap_id.hex,
                obs_str,
                climate_ev_json,
                None,
                recs_json,
                "[]",
                "evidence-v2",
                42.0,
            ),
        )
        conn.commit()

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
            assert rec["ruleVersion"] == RULE_VERSION == "evidence-v2"
            assert rec["preprocessing"] is None
            assert rec["detection"] is None
            assert rec["taxonomy"] is None
            assert rec["xai"] is None
            assert rec["environmentalModels"] is None

            r_list = client.get("/api/v1/surveys")
            assert r_list.status_code == 200
            assert r_list.json()["items"][0]["ruleVersion"] == "evidence-v2"

            r_pdf = client.get(f"/api/v1/surveys/{survey_id}/report.pdf")
            assert r_pdf.status_code == 200, r_pdf.text
            assert r_pdf.headers["content-type"] == "application/pdf"
            assert r_pdf.content.startswith(b"%PDF-")
            assert len(r_pdf.content) > 2000
    finally:
        get_engine().dispose()
        monkeypatch.delenv("DATABASE_URL", raising=False)
        reset_settings_cache()
