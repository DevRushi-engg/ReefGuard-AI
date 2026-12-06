"""Tests for v0.3 Phases 4 & 5: Coral Detection (YOLO11/ONNX) & Taxonomy (EfficientNetV2-S)."""
from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
from io import BytesIO
import json
from pathlib import Path
import time
import uuid

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest
from safetensors.torch import save_file
import torch
import torch.nn as nn
from torchvision.models import efficientnet_v2_s

from app.api.detection import router as detection_router
from app.api.taxonomy import router as taxonomy_router
from app.config import Settings
from app.db import Base, configure_db, get_engine, get_session_factory
from app.main import create_app
from app.models import Upload
from app.services.coral_detection import (
    CoralDetectorService,
    load_saved_detection_metadata,
)
from app.services.taxonomy import TaxonomyService

REPO_ROOT = Path(__file__).resolve().parents[2]
HF_CACHE = REPO_ROOT / "models" / "hf-cache"
CORALSCAPES_IMG = REPO_ROOT / "artifacts" / "samples" / "coralscapes_demo_site23.png"
REAL_YOLO_ONNX = REPO_ROOT / "models" / "v03" / "detection" / "yolo11n_coral_grouped.onnx"
REAL_TAX_WEIGHTS = (
    REPO_ROOT / "models" / "v03" / "taxonomy" / "efficientnetv2s_coral_morphology.safetensors"
)


def _make_png_bytes(width: int = 240, height: int = 180) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), (30, 115, 130)).save(buf, format="PNG")
    return buf.getvalue()


def _mount_m4_app(settings: Settings):
    app = create_app(settings_override=settings, load_model_on_startup=True)
    app.include_router(detection_router, prefix="/api/v1")
    app.include_router(taxonomy_router, prefix="/api/v1")
    detector = CoralDetectorService(settings, app.state.vision)
    detector.load()
    taxonomy = TaxonomyService(settings, app.state.vision)
    taxonomy.load()
    app.state.coral_detector = detector
    app.state.taxonomy = taxonomy
    return app


def _build_dummy_taxonomy_weights(target_dir: Path, *, threshold: float = 0.55) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(7)
    classes = ["branching", "massive_meandering", "other_coral", "table_acropora"]
    model = efficientnet_v2_s(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2, inplace=True),
        nn.Linear(in_features, len(classes)),
    )
    weights_path = target_dir / "test_taxonomy.safetensors"
    save_file(model.state_dict(), str(weights_path))
    sha = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    meta = {
        "modelId": "test-efficientnetv2s-morphology",
        "revision": sha[:12],
        "license": "Apache-2.0",
        "level": "morphology",
        "classes": classes,
        "displayLabels": {c: c.replace("_", " ").title() for c in classes},
        "threshold": threshold,
        "inputSize": 224,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "weightsSha256": sha,
    }
    weights_path.with_suffix(".json").write_text(json.dumps(meta))
    return weights_path


def test_disabled_detection_and_taxonomy_return_503(tmp_path: Path) -> None:
    db_url = f"sqlite+pysqlite:///{tmp_path / 'm4_disabled.sqlite3'}"
    settings = Settings(
        app_env="test",
        database_url=db_url,
        data_dir=tmp_path / "artifacts",
        hf_home=HF_CACHE,
        model_offline=True,
        skip_model_load=True,
        enable_coral_detection=False,
        enable_species_taxonomy=False,
    )
    configure_db(db_url)
    Base.metadata.create_all(bind=get_engine())
    try:
        app = _mount_m4_app(settings)
        with TestClient(app) as client:
            r_det = client.post(f"/api/v1/uploads/{uuid.uuid4()}/detect", json={})
            assert r_det.status_code == 503
            assert r_det.json()["error"]["code"] == "DETECTION_UNAVAILABLE"

            r_tax = client.post(
                f"/api/v1/uploads/{uuid.uuid4()}/classify-taxonomy",
                json={
                    "roi": {"x": 0.1, "y": 0.1, "w": 0.5, "h": 0.5},
                    "hardCoralConfirmed": True,
                },
            )
            assert r_tax.status_code == 503
            assert r_tax.json()["error"]["code"] == "TAXONOMY_UNAVAILABLE"
    finally:
        get_engine().dispose()


def test_detector_rejects_pt_pickle_and_generic_coco(tmp_path: Path, isolated_env: Settings) -> None:
    app = create_app(settings_override=isolated_env, load_model_on_startup=False)

    # 1. Reject .pt file in runtime backend
    pt_file = tmp_path / "unsafe.pt"
    pt_file.write_bytes(b"not-an-onnx")
    s_pt = isolated_env.model_copy(
        update={
            "skip_model_load": False,
            "enable_coral_detection": True,
            "detector_weights_path": pt_file,
        }
    )
    det_pt = CoralDetectorService(s_pt, app.state.vision)
    det_pt.load()
    assert det_pt.status == "failed"
    assert det_pt.error_code == "DETECTION_UNSAFE_FORMAT"

    # 2. Reject 80-class generic COCO metadata
    fake_onnx = tmp_path / "coco.onnx"
    fake_onnx.write_bytes(b"fake-onnx")
    coco_meta = {"classes": [f"cls_{i}" for i in range(80)]}
    coco_meta["classes"][0] = "person"
    fake_onnx.with_suffix(".json").write_text(json.dumps(coco_meta))
    s_coco = isolated_env.model_copy(
        update={
            "skip_model_load": False,
            "enable_coral_detection": True,
            "detector_weights_path": fake_onnx,
        }
    )
    det_coco = CoralDetectorService(s_coco, app.state.vision)
    det_coco.load()
    assert det_coco.status == "failed"
    assert det_coco.error_code == "DETECTION_GENERIC_COCO_PROHIBITED"


def test_detector_onnx_output_shape_rejects_unmarked_and_spoofed_coco_and_mismatch(
    tmp_path: Path, isolated_env: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = create_app(settings_override=isolated_env, load_model_on_startup=False)

    class _FakeIO:
        def __init__(self, name: str, shape):
            self.name = name
            self.shape = shape

    def _make_fake_session_cls(out_shape):
        class _FakeSession:
            def __init__(self, *_a, **_kw):
                pass

            def get_inputs(self):
                return [_FakeIO("images", [1, 3, 640, 640])]

            def get_outputs(self):
                return [_FakeIO("output0", out_shape)]

        return _FakeSession

    # 1. 80-class COCO graph WITHOUT .json sidecar -> DETECTION_GENERIC_COCO_PROHIBITED
    no_sidecar_onnx = tmp_path / "coco_no_meta.onnx"
    no_sidecar_onnx.write_bytes(b"fake-onnx")
    monkeypatch.setattr("onnxruntime.InferenceSession", _make_fake_session_cls([1, 84, 8400]))
    s1 = isolated_env.model_copy(
        update={
            "skip_model_load": False,
            "enable_coral_detection": True,
            "detector_weights_path": no_sidecar_onnx,
        }
    )
    d1 = CoralDetectorService(s1, app.state.vision)
    d1.load()
    assert not d1.is_ready
    assert d1.status == "failed"
    assert d1.error_code == "DETECTION_GENERIC_COCO_PROHIBITED"

    # 2. 80-class COCO graph WITH spoofed 1-class sidecar -> DETECTION_GENERIC_COCO_PROHIBITED
    spoof_onnx = tmp_path / "coco_spoofed.onnx"
    spoof_onnx.write_bytes(b"fake-onnx")
    spoof_onnx.with_suffix(".json").write_text(json.dumps({"classes": ["hard_coral"]}))
    s2 = s1.model_copy(update={"detector_weights_path": spoof_onnx})
    d2 = CoralDetectorService(s2, app.state.vision)
    d2.load()
    assert not d2.is_ready
    assert d2.status == "failed"
    assert d2.error_code == "DETECTION_GENERIC_COCO_PROHIBITED"

    # 3. Channel mismatch ([1, 7, 8400] vs default 1-class) -> DETECTION_SCHEMA_MISMATCH
    mismatch_onnx = tmp_path / "mismatch.onnx"
    mismatch_onnx.write_bytes(b"fake-onnx")
    monkeypatch.setattr("onnxruntime.InferenceSession", _make_fake_session_cls([1, 7, 8400]))
    s3 = s1.model_copy(update={"detector_weights_path": mismatch_onnx})
    d3 = CoralDetectorService(s3, app.state.vision)
    d3.load()
    assert not d3.is_ready
    assert d3.status == "failed"
    assert d3.error_code == "DETECTION_SCHEMA_MISMATCH"

    # 4. Invalid rank ([1, 5]) -> DETECTION_SCHEMA_MISMATCH
    monkeypatch.setattr("onnxruntime.InferenceSession", _make_fake_session_cls([1, 5]))
    d4 = CoralDetectorService(s3, app.state.vision)
    d4.load()
    assert not d4.is_ready
    assert d4.status == "failed"
    assert d4.error_code == "DETECTION_SCHEMA_MISMATCH"


def test_enabled_but_unready_services_surface_specific_503_error_code(tmp_path: Path) -> None:
    db_url = f"sqlite+pysqlite:///{tmp_path / 'm4_unready.sqlite3'}"
    settings = Settings(
        app_env="test",
        database_url=db_url,
        data_dir=tmp_path / "artifacts",
        hf_home=HF_CACHE,
        model_offline=True,
        skip_model_load=True,
        enable_coral_detection=True,
        enable_species_taxonomy=True,
    )
    configure_db(db_url)
    Base.metadata.create_all(bind=get_engine())
    try:
        app = _mount_m4_app(settings)
        with TestClient(app) as client:
            up = client.post(
                "/api/v1/uploads",
                files={"image": ("c.png", _make_png_bytes(), "image/png")},
            )
            upload_id = up.json()["uploadId"]

            r_det = client.post(f"/api/v1/uploads/{upload_id}/detect", json={})
            assert r_det.status_code == 503
            assert r_det.json()["error"]["code"] == "DETECTION_LOAD_SKIPPED"

            r_tax = client.post(
                f"/api/v1/uploads/{upload_id}/classify-taxonomy",
                json={
                    "roi": {"x": 0.1, "y": 0.1, "w": 0.5, "h": 0.5},
                    "hardCoralConfirmed": True,
                },
            )
            assert r_tax.status_code == 503
            assert r_tax.json()["error"]["code"] == "TAXONOMY_LOAD_SKIPPED"
    finally:
        get_engine().dispose()


def test_taxonomy_confirmation_guard_thresholding_and_expiry(tmp_path: Path) -> None:
    weights_path = _build_dummy_taxonomy_weights(tmp_path / "tax_model", threshold=0.99)
    db_url = f"sqlite+pysqlite:///{tmp_path / 'm4_tax.sqlite3'}"
    settings = Settings(
        app_env="test",
        database_url=db_url,
        data_dir=tmp_path / "artifacts",
        hf_home=HF_CACHE,
        model_offline=True,
        skip_model_load=False,
        enable_species_taxonomy=True,
        taxonomy_weights_path=weights_path,
    )
    # Only skip vision/segformer heavy HF loads while keeping taxonomy real
    configure_db(db_url)
    Base.metadata.create_all(bind=get_engine())
    try:
        app = create_app(settings_override=settings, load_model_on_startup=False)
        app.include_router(taxonomy_router, prefix="/api/v1")
        tax = TaxonomyService(settings, app.state.vision)
        tax.load()
        assert tax.is_ready, tax.error_code
        app.state.taxonomy = tax

        with TestClient(app) as client:
            up = client.post(
                "/api/v1/uploads",
                files={"image": ("reef.png", _make_png_bytes(240, 200), "image/png")},
            )
            assert up.status_code == 201
            upload_id = up.json()["uploadId"]

            # 1. Unconfirmed hard coral ROI -> 422 HARD_CORAL_CONFIRMATION_REQUIRED
            r_unconf = client.post(
                f"/api/v1/uploads/{upload_id}/classify-taxonomy",
                json={
                    "roi": {"x": 0.1, "y": 0.1, "w": 0.5, "h": 0.5},
                    "hardCoralConfirmed": False,
                },
            )
            assert r_unconf.status_code == 422
            assert r_unconf.json()["error"]["code"] == "HARD_CORAL_CONFIRMATION_REQUIRED"

            # 2. Confirmed ROI with threshold=0.99 triggers reviewRequired=True and "Unresolved / low confidence"
            r_low = client.post(
                f"/api/v1/uploads/{upload_id}/classify-taxonomy",
                json={
                    "roi": {"x": 0.1, "y": 0.1, "w": 0.5, "h": 0.5},
                    "hardCoralConfirmed": True,
                },
            )
            assert r_low.status_code == 200, r_low.text
            body = r_low.json()
            assert body["level"] == "morphology"
            assert body["reviewRequired"] is True
            assert body["displayLabel"] == "Unresolved / low confidence"
            assert abs(sum(body["scores"].values()) - 1.0) < 1e-3

            # 3. Expired upload -> 422 UPLOAD_EXPIRED
            with get_session_factory()() as db:
                row = db.get(Upload, uuid.UUID(upload_id))
                assert row is not None
                row.expires_at = dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=5)
                db.commit()
            r_exp = client.post(
                f"/api/v1/uploads/{upload_id}/classify-taxonomy",
                json={
                    "roi": {"x": 0.1, "y": 0.1, "w": 0.5, "h": 0.5},
                    "hardCoralConfirmed": True,
                },
            )
            assert r_exp.status_code == 422
            assert r_exp.json()["error"]["code"] == "UPLOAD_EXPIRED"
    finally:
        get_engine().dispose()


def test_detection_with_mock_onnx_session_and_shared_lane(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_onnx = tmp_path / "coral_det.onnx"
    fake_onnx.write_bytes(b"placeholder-onnx")
    sha = hashlib.sha256(fake_onnx.read_bytes()).hexdigest()
    fake_onnx.with_suffix(".json").write_text(
        json.dumps(
            {
                "modelId": "yolo11n-coral-test",
                "revision": "rev1",
                "classes": ["hard_coral"],
                "imgsz": 640,
                "sha256": sha,
            }
        )
    )
    db_url = f"sqlite+pysqlite:///{tmp_path / 'm4_det.sqlite3'}"
    settings = Settings(
        app_env="test",
        database_url=db_url,
        data_dir=tmp_path / "artifacts",
        hf_home=HF_CACHE,
        model_offline=True,
        skip_model_load=False,
        enable_coral_detection=True,
        detector_weights_path=fake_onnx,
    )
    configure_db(db_url)
    Base.metadata.create_all(bind=get_engine())
    try:
        app = create_app(settings_override=settings, load_model_on_startup=False)
        app.include_router(detection_router, prefix="/api/v1")

        class _FakeInput:
            name = "images"

        class _FakeOutput:
            shape = [1, 5, 2]

        class _FakeSession:
            def __init__(self, *_args, **_kwargs):
                pass

            def get_inputs(self):
                return [_FakeInput()]

            def get_outputs(self):
                return [_FakeOutput()]

            def run(self, _out, _feed):
                # (1, 5, 2) -> two candidate boxes
                arr = np.zeros((1, 5, 2), dtype=np.float32)
                arr[0, :, 0] = [320.0, 320.0, 200.0, 180.0, 0.88]
                arr[0, :, 1] = [100.0, 100.0, 80.0, 80.0, 0.42]
                return [arr]

        monkeypatch.setattr("onnxruntime.InferenceSession", _FakeSession)
        det = CoralDetectorService(settings, app.state.vision)
        det.load()
        assert det.is_ready, det.error_code
        app.state.coral_detector = det

        with TestClient(app) as client:
            up = client.post(
                "/api/v1/uploads",
                files={"image": ("c.png", _make_png_bytes(320, 240), "image/png")},
            )
            upload_id = up.json()["uploadId"]
            r = client.post(
                f"/api/v1/uploads/{upload_id}/detect",
                json={"confidenceThreshold": 0.50},
            )
            assert r.status_code == 200, r.text
            data = r.json()
            assert len(data["boxes"]) == 1
            assert data["boxes"][0]["label"] == "hard_coral"
            assert data["boxes"][0]["confidence"] == pytest.approx(0.88, abs=1e-3)
            ov = client.get(data["overlayUrl"])
            assert ov.status_code == 200
            im = Image.open(BytesIO(ov.content))
            assert im.size == (320, 240)
            assert im.mode == "RGBA"

            saved = load_saved_detection_metadata(
                settings.data_dir,
                uuid.UUID(data["detectionId"]),
                uuid.UUID(upload_id),
            )
            assert saved["modelId"] == "yolo11n-coral-test"

        # Verify shared inference lane returns 429 when busy (fresh app instance so executor isn't shut down)
        app_busy = create_app(settings_override=settings, load_model_on_startup=False)

        async def _busy_check() -> None:
            held = asyncio.Event()

            async def _hold() -> None:
                task = asyncio.create_task(app_busy.state.vision.run_exclusive(lambda: time.sleep(0.25)))
                await asyncio.sleep(0.05)
                held.set()
                await task

            t = asyncio.create_task(_hold())
            await held.wait()
            with pytest.raises(Exception) as exc_info:
                await app_busy.state.vision.run_exclusive(lambda: "blocked")
            assert getattr(exc_info.value, "status_code", None) == 429
            await t

        asyncio.run(_busy_check())
    finally:
        get_engine().dispose()


@pytest.mark.skipif(
    not REAL_YOLO_ONNX.is_file() or not CORALSCAPES_IMG.is_file(),
    reason="Exported YOLO11n ONNX weights or demo scene not present",
)
def test_real_exported_yolo_onnx_inference_smoke(tmp_path: Path) -> None:
    db_url = f"sqlite+pysqlite:///{tmp_path / 'm4_real_yolo.sqlite3'}"
    settings = Settings(
        app_env="test",
        database_url=db_url,
        data_dir=tmp_path / "artifacts",
        hf_home=HF_CACHE,
        model_offline=True,
        skip_model_load=False,
        enable_coral_detection=True,
        detector_weights_path=REAL_YOLO_ONNX,
    )
    configure_db(db_url)
    Base.metadata.create_all(bind=get_engine())
    try:
        app = create_app(settings_override=settings, load_model_on_startup=False)
        app.include_router(detection_router, prefix="/api/v1")
        det = CoralDetectorService(settings, app.state.vision)
        det.load()
        assert det.is_ready, det.error_code
        app.state.coral_detector = det

        with TestClient(app) as client:
            up = client.post(
                "/api/v1/uploads",
                files={"image": ("site23.png", CORALSCAPES_IMG.read_bytes(), "image/png")},
            )
            upload_id = up.json()["uploadId"]
            resp = client.post(
                f"/api/v1/uploads/{upload_id}/detect",
                json={"confidenceThreshold": 0.25},
            )
            assert resp.status_code == 200, resp.text
            body = resp.json()
            assert body["modelId"] == "yolo11n-coral-lwptl-grouped"
            assert isinstance(body["boxes"], list)
            assert len(body["boxes"]) >= 1
            for b in body["boxes"]:
                assert 0.0 <= b["x"] < 1.0 and 0.0 <= b["y"] < 1.0
                assert b["w"] > 0.0 and b["h"] > 0.0
                assert b["label"] == "hard_coral"
    finally:
        get_engine().dispose()


@pytest.mark.skipif(
    not REAL_TAX_WEIGHTS.is_file() or not CORALSCAPES_IMG.is_file(),
    reason="Trained morphology safetensors weights or demo scene not present",
)
def test_real_trained_taxonomy_inference_on_demo_scene(tmp_path: Path) -> None:
    db_url = f"sqlite+pysqlite:///{tmp_path / 'm4_real_tax.sqlite3'}"
    settings = Settings(
        app_env="test",
        database_url=db_url,
        data_dir=tmp_path / "artifacts",
        hf_home=HF_CACHE,
        model_offline=True,
        skip_model_load=False,
        enable_species_taxonomy=True,
        taxonomy_weights_path=REAL_TAX_WEIGHTS,
    )
    configure_db(db_url)
    Base.metadata.create_all(bind=get_engine())
    try:
        app = create_app(settings_override=settings, load_model_on_startup=False)
        app.include_router(taxonomy_router, prefix="/api/v1")
        tax = TaxonomyService(settings, app.state.vision)
        tax.load()
        assert tax.is_ready, tax.error_code
        app.state.taxonomy = tax

        with TestClient(app) as client:
            up = client.post(
                "/api/v1/uploads",
                files={"image": ("site23.png", CORALSCAPES_IMG.read_bytes(), "image/png")},
            )
            upload_id = up.json()["uploadId"]
            resp = client.post(
                f"/api/v1/uploads/{upload_id}/classify-taxonomy",
                json={
                    "roi": {"x": 0.25, "y": 0.55, "w": 0.40, "h": 0.35},
                    "hardCoralConfirmed": True,
                },
            )
            assert resp.status_code == 200, resp.text
            body = resp.json()
            assert body["status"] == "complete"
            assert body["level"] == "morphology"
            assert body["predictedClass"] in {
                "branching",
                "massive_meandering",
                "other_coral",
                "table_acropora",
            }
    finally:
        get_engine().dispose()


def test_audit_artifacts_leakage_and_split_integrity_if_present() -> None:
    det_audit = REPO_ROOT / "artifacts" / "v03" / "detection" / "coral_detection_audit.json"
    if det_audit.is_file():
        d = json.loads(det_audit.read_text())
        assert d["candidates"]["coralvision_ai_datasets"]["verdict"] == "REJECTED_FOR_TRAINING"
        assert d["candidates"]["nmfs_osi_icra_detector"]["single_species_specialist"] is True

    yolo_eval = REPO_ROOT / "artifacts" / "v03" / "detection" / "yolo11_coral_eval.json"
    if yolo_eval.is_file():
        ye = json.loads(yolo_eval.read_text())
        # Sequence clusters must be disjoint across train/val/test
        by_split = {}
        for c in ye["split_protocol"]["clusters"]:
            by_split.setdefault(c["split"], set()).add(c["cluster_id"])
        assert not (by_split["train"] & by_split["val"])
        assert not (by_split["train"] & by_split["test"])
        assert not (by_split["val"] & by_split["test"])

    tax_eval = REPO_ROOT / "artifacts" / "v03" / "taxonomy" / "efficientnet_taxonomy_eval.json"
    if tax_eval.is_file():
        te = json.loads(tax_eval.read_text())
        assert te["dataset"].startswith("EPFL-ECEO/coralscapes")
        assert te["level"] == "morphology"
