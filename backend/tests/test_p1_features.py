"""Tests for Phase 4B P1 modules: S11 (SegFormer), S12 (PDF export), and S13 (NOAA 4-month outlook)."""
from __future__ import annotations

import datetime as dt
from io import BytesIO
from pathlib import Path
import urllib.request
import uuid

from fastapi.testclient import TestClient
from PIL import Image
from pydantic import SecretStr
import pytest

from app.config import Settings
from app.db import Base, configure_db, get_engine, get_session_factory
from app.main import create_app
from app.models import Region
from app.services.climate import ingest_noaa_raw_bytes
from app.services.outlook import OUTLOOK_IMAGE_URL, OUTLOOK_PAGE_URL
from tests.conftest import TEST_JWT_SECRET, authenticate_client

REPO_ROOT = Path(__file__).resolve().parents[2]
HF_CACHE = REPO_ROOT / "models" / "hf-cache"
CORALSCAPES_IMG = REPO_ROOT / "artifacts" / "samples" / "coralscapes_demo_site23.png"
M3_CACHE_DIR = (
    HF_CACHE / "hub" / "models--EPFL-ECEO--segformer-b2-finetuned-coralscapes-1024-1024"
)
M1_CACHE_DIR = (
    HF_CACHE / "hub" / "models--NMFS-OSI--noaa-esd-coral-bleaching-vit-classifier-v1"
)


class _FakeOutlookResponse:
    def __init__(self, url: str, body: bytes, last_modified: str | None = None) -> None:
        self._url = url
        self._body = body
        self.headers = {}
        if last_modified:
            self.headers["Last-Modified"] = last_modified

    def geturl(self) -> str:
        return self._url

    def read(self, n: int = -1) -> bytes:
        return self._body if n < 0 else self._body[:n]

    def __enter__(self) -> _FakeOutlookResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


@pytest.mark.skipif(
    not M3_CACHE_DIR.is_dir() or not M1_CACHE_DIR.is_dir() or not CORALSCAPES_IMG.is_file(),
    reason="Local cached M1/M3 weights or Coralscapes demo image not present",
)
def test_s11_segmentation_and_s12_pdf_export_end_to_end(tmp_path: Path) -> None:
    data_dir = tmp_path / "artifacts"
    data_dir.mkdir(parents=True, exist_ok=True)
    db_url = f"sqlite+pysqlite:///{tmp_path / 'p1_s11_s12.sqlite3'}"

    settings = Settings(
        app_env="test",
        database_url=db_url,
        data_dir=data_dir,
        hf_home=HF_CACHE,
        model_device="cpu",
        model_offline=True,
        skip_model_load=False,
        enable_segmentation=True,
        segmentation_max_dim=1024,
        enable_report_export=True,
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
            assert health["segmentation"]["status"] == "ready"
            assert health["segmentation"]["allowlistVersion"] == "coralscapes-hard-coral-v1"

            # Upload real 2048x1024 Coralscapes scene
            up = client.post(
                "/api/v1/uploads",
                files={"image": ("site23.png", CORALSCAPES_IMG.read_bytes(), "image/png")},
            )
            assert up.status_code == 201, up.text
            upload_body = up.json()
            upload_id = upload_body["uploadId"]
            w, h = upload_body["width"], upload_body["height"]
            assert (w, h) == (2048, 1024)

            # S11: Run M3 SegFormer segmentation
            seg_resp = client.post(f"/api/v1/uploads/{upload_id}/segment")
            assert seg_resp.status_code == 200, seg_resp.text
            seg = seg_resp.json()
            assert seg["uploadId"] == upload_id
            assert seg["width"] == w and seg["height"] == h
            assert seg["allowlistVersion"] == "coralscapes-hard-coral-v1"
            assert 0.0 < seg["visibleHardCoralFraction"] < 1.0
            assert seg["hardCoralPixelCount"] > 0
            assert len(seg["roiCandidates"]) >= 1

            # Verify lossless indexed mask PNG & translucent RGBA overlay dimensions
            mask_art = client.get(seg["maskUrl"])
            assert mask_art.status_code == 200
            assert mask_art.headers["x-content-type-options"] == "nosniff"
            mask_img = Image.open(BytesIO(mask_art.content))
            assert mask_img.size == (w, h)
            assert mask_img.mode == "P"

            ov_art = client.get(seg["overlayUrl"])
            assert ov_art.status_code == 200
            ov_img = Image.open(BytesIO(ov_art.content))
            assert ov_img.size == (w, h)
            assert ov_img.mode == "RGBA"

            # Seed NOAA snapshot so PDF report includes full environmental section
            today = dt.datetime.now(dt.timezone.utc).date()
            d_obs = today - dt.timedelta(days=1)
            noaa_bytes = (
                "Name:\nLakshadweep, India\n"
                "Polygon Middle Longitude:\n72.8750\n"
                "Polygon Middle Latitude:\n10.3250\n"
                "YYYY MM DD SST_MIN SST_MAX SST@90th_HS SSTA@90th_HS 90th_HS>0 DHW_from_90th_HS>1 BAA_7day_max\n"
                f"{d_obs.year} {d_obs.month:02d} {d_obs.day:02d} 29.8 30.6 30.35 1.96 0.43 0.0 1\n"
            ).encode("utf-8")
            with get_session_factory()() as db:
                region = db.get(Region, "lakshadweep")
                assert region is not None
                ingest_noaa_raw_bytes(db, region=region, raw_bytes=noaa_bytes, settings=settings)

            # Create survey using segmentation candidate ROI + linked segmentationId
            cand = seg["roiCandidates"][0]
            survey_resp = client.post(
                "/api/v1/surveys",
                headers={"Idempotency-Key": f"p1-s11-{uuid.uuid4()}"},
                json={
                    "uploadId": upload_id,
                    "roi": {"x": cand["x"], "y": cand["y"], "w": cand["w"], "h": cand["h"]},
                    "roiMethod": "segmentation_assisted",
                    "hardCoralConfirmed": True,
                    "segmentationId": seg["segmentationId"],
                    "imageOrigin": {"provenance": "unknown"},
                    "environmentRegionId": "lakshadweep",
                    "pairingConfirmed": False,
                    "notes": "Test <script>alert(1)</script> & XML escape check",
                },
            )
            assert survey_resp.status_code == 201, survey_resp.text
            survey = survey_resp.json()
            assert survey["segmentation"] is not None
            assert survey["segmentation"]["segmentationId"] == seg["segmentationId"]
            assert survey["health"]["roiMethod"] == "segmentation_assisted"

            # S12: Export PDF report without rerunning inference
            pdf_resp = client.get(f"/api/v1/surveys/{survey['id']}/report.pdf")
            assert pdf_resp.status_code == 200
            assert pdf_resp.headers["content-type"] == "application/pdf"
            assert pdf_resp.headers["x-content-type-options"] == "nosniff"
            assert f"reefguard-survey-{survey['id']}.pdf" in pdf_resp.headers["content-disposition"]
            assert pdf_resp.content.startswith(b"%PDF-")
            assert len(pdf_resp.content) > 2000

            # Unknown survey ID -> 404 ErrorEnvelope
            pdf_missing = client.get(f"/api/v1/surveys/{uuid.uuid4()}/report.pdf")
            assert pdf_missing.status_code == 404
            assert pdf_missing.json()["error"]["code"] == "SURVEY_NOT_FOUND"
    finally:
        get_engine().dispose()


def test_s13_outlook_offline_cache_refresh_and_fail_closed(
    client_no_model: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Strictly cache-read-only uncached GET -> unavailable
    r0 = client_no_model.get("/api/v1/outlook")
    assert r0.status_code == 200
    b0 = r0.json()
    assert b0["status"] == "unavailable"
    assert b0["issuedAt"] is None
    assert b0["rawSha256"] is None
    assert "not a local ReefGuard LSTM" in b0["disclaimer"]

    # 2. Failed refresh with no prior cache -> stays unavailable (never fabricated)
    def _fail_open(self, req, *args, **kwargs):
        raise RuntimeError("Simulated offline outlook network")

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", _fail_open)
    r_fail = client_no_model.post("/api/v1/outlook/refresh")
    assert r_fail.status_code == 200
    assert r_fail.json()["status"] == "unavailable"

    # 3. Successful refresh using tagged test HTTP fixtures
    fake_html = (
        b"<html><title>NOAA Coral Reef Watch Coral Bleaching Heat Stress Outlook</title>"
        b"<body>Experimental Outlook for December 2026 - March 2027</body></html>"
    )
    fake_gif = b"GIF89aFAKEOUTLOOKBYTES"

    def _ok_open(self, req, *args, **kwargs):
        url = req.full_url
        if url == OUTLOOK_PAGE_URL:
            return _FakeOutlookResponse(url, fake_html)
        if url == OUTLOOK_IMAGE_URL:
            return _FakeOutlookResponse(url, fake_gif, last_modified="Tue, 01 Dec 2026 15:04:10 GMT")
        raise AssertionError(f"Unexpected URL requested: {url}")

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", _ok_open)
    r_live = client_no_model.post("/api/v1/outlook/refresh")
    assert r_live.status_code == 200
    b_live = r_live.json()
    assert b_live["status"] == "live"
    assert b_live["issuedAt"] == "2026-12-01T15:04:10+00:00"
    assert b_live["validPeriod"] == "December 2026 - March 2027"
    assert len(b_live["rawSha256"]) == 64

    # 4. Subsequent GET returns cached metadata without network calls
    monkeypatch.setattr(urllib.request.OpenerDirector, "open", _fail_open)
    r_cached = client_no_model.get("/api/v1/outlook")
    assert r_cached.status_code == 200
    assert r_cached.json()["status"] == "cached"
    assert r_cached.json()["rawSha256"] == b_live["rawSha256"]

    # 5. Subsequent failed refresh retains cached metadata
    r_fail_cached = client_no_model.post("/api/v1/outlook/refresh")
    assert r_fail_cached.status_code == 200
    assert r_fail_cached.json()["status"] == "cached"
    assert r_fail_cached.json()["rawSha256"] == b_live["rawSha256"]
