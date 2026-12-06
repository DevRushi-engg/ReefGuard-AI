"""API tests for health, upload validation, ROI checks, P1 stubs, and error envelopes."""
from __future__ import annotations

from io import BytesIO
import datetime as dt
import struct
import uuid

from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.db import get_session_factory
from app.models import Upload


def _make_png_bytes(width: int = 128, height: int = 96, color=(20, 140, 130)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def _make_exif_rotated_jpeg(width: int = 120, height: int = 80, orientation: int = 6) -> bytes:
    """Create a JPEG with EXIF Orientation=6 (90° CW -> oriented dimensions 80x120) and GPS tag."""
    im = Image.new("RGB", (width, height), (200, 100, 60))
    exif = Image.Exif()
    exif[274] = orientation  # Orientation
    exif[271] = "TestCamera"  # Make
    buf = BytesIO()
    im.save(buf, format="JPEG", exif=exif.tobytes())
    return buf.getvalue()


def _make_apng_bytes() -> bytes:
    buf = BytesIO()
    frames = [
        Image.new("RGB", (96, 96), (255, 0, 0)),
        Image.new("RGB", (96, 96), (0, 255, 0)),
    ]
    frames[0].save(buf, format="PNG", save_all=True, append_images=[frames[1]], duration=100)
    return buf.getvalue()


def test_health_degraded_without_model_keeps_routes_alive(client_no_model: TestClient) -> None:
    resp = client_no_model.get("/api/v1/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "degraded"
    assert data["db"]["status"] == "ok"
    assert data["model"]["status"] == "unavailable"
    assert data["model"]["errorCode"] == "MODEL_LOAD_SKIPPED"
    assert data["noaaCache"]["regionsCached"] == 0
    assert "X-Request-ID" in resp.headers


def test_regions_seeded_with_unavailable_status(client_no_model: TestClient) -> None:
    resp = client_no_model.get("/api/v1/regions")
    assert resp.status_code == 200
    regions = resp.json()["regions"]
    ids = [r["id"] for r in regions]
    assert ids == ["gulf_of_kutch", "gulf_of_mannar", "lakshadweep"]
    assert all(r["status"] == "unavailable" for r in regions)


def test_valid_jpeg_exif_orientation_and_strip(
    client_no_model: TestClient, isolated_env: Settings
) -> None:
    jpeg_bytes = _make_exif_rotated_jpeg(120, 80, orientation=6)
    resp = client_no_model.post(
        "/api/v1/uploads",
        files={"image": ("../../etc/passwd.jpg", jpeg_bytes, "image/jpeg")},
    )
    assert resp.status_code == 201, resp.text
    body = resp.json()
    # Oriented dimensions should be transposed from 120x80 -> 80x120
    assert body["width"] == 80
    assert body["height"] == 120
    assert body["contentType"] == "image/png"
    assert body["previewUrl"].startswith("/api/v1/artifacts/")

    art_resp = client_no_model.get(body["previewUrl"])
    assert art_resp.status_code == 200
    assert art_resp.headers["x-content-type-options"] == "nosniff"
    saved = Image.open(BytesIO(art_resp.content))
    assert saved.size == (80, 120)
    assert len(saved.getexif()) == 0
    assert "exif" not in saved.info


def test_invalid_uploads_rejected_with_error_envelope(client_no_model: TestClient) -> None:
    # 1. Fake .jpg text file -> 415
    r1 = client_no_model.post(
        "/api/v1/uploads",
        files={"image": ("fake.jpg", b"not an image at all", "image/jpeg")},
    )
    assert r1.status_code == 415
    err1 = r1.json()["error"]
    assert err1["code"] == "UNSUPPORTED_IMAGE_FORMAT"
    assert err1["requestId"]

    # 2. Corrupt PNG -> 400 or 415
    valid_png = _make_png_bytes(96, 96)
    truncated_png = valid_png[: len(valid_png) // 2]
    r2 = client_no_model.post(
        "/api/v1/uploads",
        files={"image": ("corrupt.png", truncated_png, "image/png")},
    )
    assert r2.status_code in (400, 415)
    assert r2.json()["error"]["requestId"]

    # 3. Animated multi-frame PNG -> 415
    apng = _make_apng_bytes()
    r3 = client_no_model.post(
        "/api/v1/uploads",
        files={"image": ("anim.png", apng, "image/png")},
    )
    assert r3.status_code == 415
    assert r3.json()["error"]["code"] == "UNSUPPORTED_IMAGE_FORMAT"

    # 4. Oversized > 10 MiB -> 413
    too_big = b"0" * (10 * 1024 * 1024 + 128)
    r4 = client_no_model.post(
        "/api/v1/uploads",
        files={"image": ("big.png", too_big, "image/png")},
    )
    assert r4.status_code == 413
    assert r4.json()["error"]["code"] == "UPLOAD_TOO_LARGE"

    # 5. Too small < 64x64 -> 422
    tiny_png = _make_png_bytes(48, 80)
    r5 = client_no_model.post(
        "/api/v1/uploads",
        files={"image": ("tiny.png", tiny_png, "image/png")},
    )
    assert r5.status_code == 422
    assert r5.json()["error"]["code"] == "IMAGE_TOO_SMALL"


def test_survey_preconditions_and_p1_disabled_or_missing(
    client_no_model: TestClient,
) -> None:
    png_bytes = _make_png_bytes(128, 128)
    up = client_no_model.post(
        "/api/v1/uploads",
        files={"image": ("coral.png", png_bytes, "image/png")},
    )
    assert up.status_code == 201
    upload_id = up.json()["uploadId"]

    # Segmentation unavailable when skip_model_load=True -> 503
    seg = client_no_model.post(f"/api/v1/uploads/{upload_id}/segment")
    assert seg.status_code == 503
    assert seg.json()["error"]["code"] == "SEGMENTATION_LOAD_SKIPPED"

    # Unknown survey PDF export -> 404 when S12 enabled
    pdf = client_no_model.get(f"/api/v1/surveys/{uuid.uuid4()}/report.pdf")
    assert pdf.status_code == 404
    assert pdf.json()["error"]["code"] == "SURVEY_NOT_FOUND"

    base_payload = {
        "uploadId": upload_id,
        "roi": {"x": 0.0, "y": 0.0, "w": 0.6, "h": 0.6},
        "roiMethod": "manual",
        "hardCoralConfirmed": True,
        "imageOrigin": {"provenance": "unknown"},
        "environmentRegionId": "lakshadweep",
        "pairingConfirmed": False,
        "notes": "",
    }

    # Missing Idempotency-Key -> 400
    r_no_key = client_no_model.post("/api/v1/surveys", json=base_payload)
    assert r_no_key.status_code == 400
    assert r_no_key.json()["error"]["code"] == "IDEMPOTENCY_KEY_REQUIRED"

    # Unconfirmed hard coral -> 422
    r_unconfirmed = client_no_model.post(
        "/api/v1/surveys",
        headers={"Idempotency-Key": "k-unconfirmed"},
        json={**base_payload, "hardCoralConfirmed": False},
    )
    assert r_unconfirmed.status_code == 422
    assert r_unconfirmed.json()["error"]["code"] == "HARD_CORAL_CONFIRMATION_REQUIRED"

    # ROI < 64x64 pixels -> 422
    r_small_roi = client_no_model.post(
        "/api/v1/surveys",
        headers={"Idempotency-Key": "k-small-roi"},
        json={**base_payload, "roi": {"x": 0.1, "y": 0.1, "w": 0.2, "h": 0.2}},
    )
    assert r_small_roi.status_code == 422
    assert r_small_roi.json()["error"]["code"] == "ROI_TOO_SMALL"

    # Out-of-bounds ROI -> 422
    r_oob_roi = client_no_model.post(
        "/api/v1/surveys",
        headers={"Idempotency-Key": "k-oob-roi"},
        json={**base_payload, "roi": {"x": 0.6, "y": 0.1, "w": 0.5, "h": 0.5}},
    )
    assert r_oob_roi.status_code == 422
    assert r_oob_roi.json()["error"]["code"] == "VALIDATION_ERROR"

    # Model unavailable -> 503 (never saves fabricated scores)
    r_no_model = client_no_model.post(
        "/api/v1/surveys",
        headers={"Idempotency-Key": "k-model-down"},
        json=base_payload,
    )
    assert r_no_model.status_code == 503
    assert r_no_model.json()["error"]["code"] == "MODEL_LOAD_SKIPPED"

    # Expired upload -> 422 UPLOAD_EXPIRED
    with get_session_factory()() as db:
        row = db.get(Upload, uuid.UUID(upload_id))
        assert row is not None
        row.expires_at = dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=5)
        db.commit()

    r_expired = client_no_model.post(
        "/api/v1/surveys",
        headers={"Idempotency-Key": "k-expired"},
        json=base_payload,
    )
    assert r_expired.status_code == 422
    assert r_expired.json()["error"]["code"] == "UPLOAD_EXPIRED"
