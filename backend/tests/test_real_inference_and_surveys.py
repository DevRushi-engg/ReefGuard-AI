"""Integration tests with real cached M1 ViT model, real D1 coral patches, idempotency, and snapshot pinning."""
from __future__ import annotations

import datetime as dt
from pathlib import Path
import uuid

from fastapi.testclient import TestClient
from pydantic import SecretStr
import pytest

from app.config import Settings
from app.db import Base, configure_db, get_engine, get_session_factory
from app.main import create_app
from app.models import Region
from app.services.climate import ingest_noaa_raw_bytes
from tests.conftest import TEST_JWT_SECRET, authenticate_client

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLES_DIR = REPO_ROOT / "artifacts" / "samples"
HEALTHY_DIR = SAMPLES_DIR / "CORAL"
BLEACHED_DIR = SAMPLES_DIR / "CORAL_BL"
HF_VIT_DIR = (
    REPO_ROOT
    / "models"
    / "hf-cache"
    / "hub"
    / "models--NMFS-OSI--noaa-esd-coral-bleaching-vit-classifier-v1"
)


def _pick_sample(directory: Path) -> Path | None:
    if not directory.is_dir():
        return None
    files = sorted(p for p in directory.iterdir() if p.is_file())
    return files[0] if files else None


@pytest.mark.skipif(
    not HF_VIT_DIR.is_dir() or _pick_sample(HEALTHY_DIR) is None or _pick_sample(BLEACHED_DIR) is None,
    reason="Local cached M1 weights or D1 sample patches not present",
)
def test_real_m1_survey_flow_idempotency_and_pinned_climate(tmp_path: Path) -> None:
    data_dir = tmp_path / "artifacts"
    data_dir.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "m1_integration.sqlite3"
    db_url = f"sqlite+pysqlite:///{db_path}"

    settings = Settings(
        app_env="test",
        database_url=db_url,
        data_dir=data_dir,
        hf_home=REPO_ROOT / "models" / "hf-cache",
        model_device="cpu",
        health_model_id="NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1",
        health_model_revision="678da240bd46d5a00d5d0f26cd5e4e129685ca71",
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
            assert health["status"] == "ok"
            assert health["model"]["status"] == "ready"

            healthy_sample = _pick_sample(HEALTHY_DIR)
            bleached_sample = _pick_sample(BLEACHED_DIR)
            assert healthy_sample is not None and bleached_sample is not None

            # 1. Partial survey when NOAA cache is unavailable
            up1 = client.post(
                "/api/v1/uploads",
                files={"image": (healthy_sample.name, healthy_sample.read_bytes(), "image/png")},
            )
            assert up1.status_code == 201
            up1_id = up1.json()["uploadId"]

            payload1 = {
                "uploadId": up1_id,
                "roi": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0},
                "roiMethod": "manual",
                "hardCoralConfirmed": True,
                "imageOrigin": {"provenance": "unknown"},
                "environmentRegionId": "lakshadweep",
                "pairingConfirmed": False,
                "notes": "Partial climate test",
            }
            idem_1 = f"test-{uuid.uuid4()}"
            s1 = client.post(
                "/api/v1/surveys",
                headers={"Idempotency-Key": idem_1},
                json=payload1,
            )
            assert s1.status_code == 201, s1.text
            s1_body = s1.json()
            assert s1_body["status"] == "partial"
            assert s1_body["pairingStatus"] == "climate_unavailable"
            assert s1_body["health"]["status"] == "complete"
            assert s1_body["health"]["rawLabel"] in ("CORAL", "CORAL_BL")
            scores = s1_body["health"]["scores"]
            assert abs(sum(scores.values()) - 1.0) < 1e-4

            # Idempotency replay returns 200 with exact same survey ID
            s1_replay = client.post(
                "/api/v1/surveys",
                headers={"Idempotency-Key": idem_1},
                json=payload1,
            )
            assert s1_replay.status_code == 200
            assert s1_replay.json()["id"] == s1_body["id"]

            # Idempotency conflict with same key + different body -> 409
            s1_conflict = client.post(
                "/api/v1/surveys",
                headers={"Idempotency-Key": idem_1},
                json={**payload1, "notes": "mutated"},
            )
            assert s1_conflict.status_code == 409
            assert s1_conflict.json()["error"]["code"] == "IDEMPOTENCY_CONFLICT"

            # 2. Seed NOAA snapshot, run second survey, then ingest newer snapshot and verify survey 2 stays pinned
            today = dt.datetime.now(dt.timezone.utc).date()
            d_old = today - dt.timedelta(days=2)
            snap_old_bytes = (
                "Name:\nLakshadweep, India\n"
                "Polygon Middle Longitude:\n72.8750\n"
                "Polygon Middle Latitude:\n10.3250\n"
                "YYYY MM DD SST_MIN SST_MAX SST@90th_HS SSTA@90th_HS 90th_HS>0 DHW_from_90th_HS>1 BAA_7day_max\n"
                f"{d_old.year} {d_old.month:02d} {d_old.day:02d} 29.0 30.0 29.5 1.1 0.4 1.0 1\n"
            ).encode("utf-8")

            with get_session_factory()() as db:
                region = db.get(Region, "lakshadweep")
                assert region is not None
                ingest_noaa_raw_bytes(
                    db, region=region, raw_bytes=snap_old_bytes, settings=settings
                )

            up2 = client.post(
                "/api/v1/uploads",
                files={"image": (bleached_sample.name, bleached_sample.read_bytes(), "image/png")},
            )
            assert up2.status_code == 201
            s2 = client.post(
                "/api/v1/surveys",
                headers={"Idempotency-Key": f"test-{uuid.uuid4()}"},
                json={
                    "uploadId": up2.json()["uploadId"],
                    "roi": {"x": 0.05, "y": 0.05, "w": 0.9, "h": 0.9},
                    "roiMethod": "manual",
                    "hardCoralConfirmed": True,
                    "imageOrigin": {"provenance": "unknown"},
                    "environmentRegionId": "lakshadweep",
                    "pairingConfirmed": True,  # must stay unpaired because provenance=unknown
                    "notes": "Pinned snapshot test",
                },
            )
            assert s2.status_code == 201, s2.text
            s2_body = s2.json()
            assert s2_body["status"] == "complete"
            assert s2_body["pairingStatus"] == "unpaired"
            assert s2_body["climate"]["observationDate"] == d_old.isoformat()

            # Ingest newer snapshot; survey 1 (partial) & survey 2 (old snapshot) must NOT change!
            d_new = today - dt.timedelta(days=1)
            snap_new_bytes = (
                "Name:\nLakshadweep, India\n"
                "Polygon Middle Longitude:\n72.8750\n"
                "Polygon Middle Latitude:\n10.3250\n"
                "YYYY MM DD SST_MIN SST_MAX SST@90th_HS SSTA@90th_HS 90th_HS>0 DHW_from_90th_HS>1 BAA_7day_max\n"
                f"{d_old.year} {d_old.month:02d} {d_old.day:02d} 29.0 30.0 29.5 1.1 0.4 1.0 1\n"
                f"{d_new.year} {d_new.month:02d} {d_new.day:02d} 31.0 32.0 31.5 2.4 1.8 8.5 4\n"
            ).encode("utf-8")
            with get_session_factory()() as db:
                region = db.get(Region, "lakshadweep")
                assert region is not None
                ingest_noaa_raw_bytes(
                    db, region=region, raw_bytes=snap_new_bytes, settings=settings
                )

            s1_get = client.get(f"/api/v1/surveys/{s1_body['id']}").json()
            assert s1_get["status"] == "partial"
            assert s1_get["climate"]["status"] == "unavailable"

            s2_get = client.get(f"/api/v1/surveys/{s2_body['id']}").json()
            assert s2_get["climate"]["observationDate"] == d_old.isoformat()
            assert s2_get["climate"]["latest"]["alert_code"] == 1

            # Verify crop artifact is readable
            crop_resp = client.get(s2_get["image"]["cropUrl"])
            assert crop_resp.status_code == 200
            assert crop_resp.headers["x-content-type-options"] == "nosniff"

            # Verify paginated survey listing
            lst = client.get("/api/v1/surveys?limit=10&offset=0").json()
            assert lst["total"] == 2
            assert [item["id"] for item in lst["items"]] == [s2_body["id"], s1_body["id"]]
    finally:
        get_engine().dispose()
